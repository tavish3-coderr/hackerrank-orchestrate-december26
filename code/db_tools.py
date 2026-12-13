"""Read-only access to the dataset, cutoff-safe metric calculation and plan validation.

All SQLite tables are loaded into memory once (a few thousand rows), which makes the
store safe to share between worker threads.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"

TABLES = ["ads", "case_scopes", "ad_limits", "delivery_report", "outcome_reports",
          "secondary_reports", "ab_tests", "video_segment_metrics"]
FILES = {t: t for t in TABLES}
FILES["delivery_report"] = "delivery_report"

# ASSUMPTION (verify with code/probe.py): unit of ad_limits.remaining_capacity.
# "outcomes" | "usd" | "ignore"
CAPACITY_UNIT = os.getenv("ORCH_CAPACITY_UNIT", "outcomes")

# Later review stages win when two reports share the same reported_on date.
STAGE_RANK = ("preliminary", "provisional", "snapshot", "initial", "interim",
              "review", "final", "signed", "confirmed")


def day(value) -> str:
    """ISO date prefix, so '2026-01-02T10:00:00Z' and '2026-01-02' compare correctly."""
    return str(value or "")[:10]


def visible(value, as_of) -> bool:
    return not value or day(value) <= day(as_of)


def num(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def money(value):
    """Round to cents; whole values become ints (55, not 55.0)."""
    value = round(float(value) + 0.0, 2)
    return int(value) if value == int(value) else value


def read_csv(path: Path) -> list[dict]:
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _stage_rank(stage) -> int:
    text = str(stage or "").lower()
    return max((i for i, key in enumerate(STAGE_RANK) if key in text), default=-1)


class DatasetStore:
    def __init__(self, dataset_dir: Path | str = ROOT / "dataset",
                 media_cache: Path | str = CODE / "media_cache.json"):
        self.dir = Path(dataset_dir)
        self.t = {name: self._load(name) for name in TABLES}
        cache_path = Path(media_cache)
        self.media = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

        self.ads = {r["ad_id"]: r for r in self.t["ads"]}
        self.scopes = {r["scope_id"]: r for r in self.t["case_scopes"]}
        self.case_scopes = self._group("case_scopes", "case_id")
        self.deliveries = self._group("delivery_report", "scope_id")
        self.delivery = {r["delivery_id"]: r for r in self.t["delivery_report"]}
        self.limits = self._group("ad_limits", "scope_id")
        self.outcomes = defaultdict(list)
        for r in self.t["outcome_reports"]:
            self.outcomes[(r["delivery_id"], r["event"])].append(r)
        self.secondary = defaultdict(list)
        for r in self.t["secondary_reports"]:
            self.secondary[(r["delivery_id"], r["metric"])].append(r)
        self.briefs = self._load_briefs()
        self.conventions = self._load_conventions()

    # ------------------------------------------------------------------ loading
    def _load(self, table: str) -> list[dict]:
        matches = sorted(self.dir.rglob(f"{FILES[table]}.sqlite"))
        if not matches:
            raise FileNotFoundError(f"{table}.sqlite not found under {self.dir}")
        con = sqlite3.connect(matches[0].resolve().as_uri() + "?mode=ro", uri=True)
        try:
            con.row_factory = sqlite3.Row
            return [dict(r) for r in con.execute(f'SELECT * FROM "{table}"')]
        finally:
            con.close()

    def _group(self, table, key):
        out = defaultdict(list)
        for row in self.t[table]:
            out[row[key]].append(row)
        return out

    def _load_briefs(self) -> dict:
        briefs = {}
        for path in sorted((self.dir / "campaign_briefs").glob("*.md")):
            text = path.read_text(encoding="utf-8")
            found = re.search(r"campaign_\d+", path.stem) or re.search(r"campaign_\d+", text)
            if found:
                briefs[found.group(0)] = {"source_id": path.name, "text": text}
        return briefs

    def _load_conventions(self) -> dict:
        """Learn metric names/units from the provided worked samples (never case answers)."""
        conv = {"primary": {}, "secondary_unit": {}}
        req_path, out_path = self.dir / "sample_marketing_requests.csv", self.dir / "sample_output.csv"
        if not (req_path.exists() and out_path.exists()):
            return conv
        requests = {r["case_id"]: r for r in read_csv(req_path)}
        for row in read_csv(out_path):
            request = requests.get(row["case_id"])
            if not request:
                continue
            for metric in json.loads(row.get("decision_metrics_json") or "[]"):
                primary, secondary = metric.get("primary") or {}, metric.get("secondary") or {}
                if primary.get("name"):
                    conv["primary"].setdefault(request["objective"], (primary["name"], primary.get("unit")))
                if secondary.get("name"):
                    conv["secondary_unit"].setdefault(secondary["name"], secondary.get("unit"))
        return conv

    # ------------------------------------------------------------------ tools
    def get_client_brief(self, campaign_id: str) -> dict:
        return self.briefs.get(campaign_id, {"source_id": None, "text": "No brief found."})

    def get_case_scopes_and_limits(self, case_id: str, as_of: str) -> list[dict]:
        out = []
        for scope in self.case_scopes.get(case_id, []):
            visible_limits = [l for l in self.limits.get(scope["scope_id"], [])
                              if visible(l["reported_on"], as_of)]
            current, upcoming = {}, []
            for lim in sorted(visible_limits, key=lambda l: (day(l["effective_on"]), day(l["reported_on"]), str(l["limit_id"]))):
                if visible(lim["effective_on"], as_of):
                    current[lim["ad_id"]] = lim
                else:
                    upcoming.append(lim)
            out.append({**scope, "ad_limits": list(current.values()), "upcoming_ad_limits": upcoming})
        return out

    def _report(self, reports: list[dict], as_of: str, value_key: str):
        """Latest visible report -> (status, report, expected_on)."""
        seen = [r for r in reports if visible(r["reported_on"], as_of)]
        if not seen:
            if reports:
                return "pending", None, min(day(r["reported_on"]) for r in reports)
            return "unavailable", None, None
        latest = max(seen, key=lambda r: (day(r["reported_on"]), _stage_rank(r.get("stage")), str(r["report_id"])))
        unsettled = not visible(latest.get("settles_on"), as_of)
        if latest.get(value_key) is None:
            return ("pending", latest, day(latest.get("settles_on"))) if unsettled else ("unavailable", latest, None)
        if unsettled:
            return "partial_window", latest, day(latest.get("settles_on"))
        return "confirmed", latest, None

    @staticmethod
    def _worst(statuses) -> str:
        for status in ("pending", "unavailable", "partial_window"):
            if status in statuses:
                return status
        return "confirmed"

    def _measure(self, rows: list[dict], request: dict, override=None) -> dict:
        """Pool one or more deliveries of the same (scope, ad) as of the case cutoff."""
        as_of, event = request["as_of"], request["success_event"]
        metric = (request.get("secondary_metric") or "").strip()
        spend = sum(num(r["spend_usd"], 0) for r in rows)
        per_delivery, o_status, s_status, expected_o, expected_s = [], [], [], [], []
        count = numerator = denominator = 0.0
        for d in rows:
            status, rep, expected = self._report(self.outcomes.get((d["delivery_id"], event), []), as_of, "count")
            o_status.append(status)
            expected_o += [expected] if expected else []
            if rep and rep.get("count") is not None:
                count += num(rep["count"], 0)
            item = {"delivery_id": d["delivery_id"], "date": day(d["delivery_date"]), "spend_usd": d["spend_usd"],
                    "impressions": d["impressions"], "clicks": d["clicks"],
                    "outcome": {"status": status, **({k: rep.get(k) for k in
                                ("report_id", "stage", "count", "reported_on", "settles_on", "measurement_definition")} if rep else {})}}
            if metric:
                status, rep, expected = self._report(self.secondary.get((d["delivery_id"], metric), []), as_of, "numerator")
                if status == "confirmed" and not num(rep.get("denominator")):
                    status = "unavailable"
                s_status.append(status)
                expected_s += [expected] if expected else []
                if rep and rep.get("numerator") is not None:
                    numerator += num(rep["numerator"], 0)
                    denominator += num(rep.get("denominator"), 0)
                item["secondary"] = {"status": status, **({k: rep.get(k) for k in
                                     ("report_id", "numerator", "denominator", "window_days", "reported_on", "settles_on")} if rep else {})}
            per_delivery.append(item)

        objective = request["objective"]
        unit_value = num(request.get("outcome_value_usd"), 0) - num(request.get("incentive_cost_usd"), 0)
        unit_value = unit_value if override is None else override
        status = self._worst(o_status)
        outcomes = None if status in ("pending", "unavailable") else money(count)
        value = None
        if outcomes is not None:
            if objective == "cost_per_outcome":
                value = round(spend / outcomes, 2) if outcomes else None
            elif objective == "net_value":
                value = round(outcomes * unit_value - spend, 2)
            else:
                value = outcomes
        default = {"cost_per_outcome": ("cost_per_outcome", "USD"), "net_value": ("net_value", "USD"),
                   "max_confirmed_outcomes": ("confirmed_outcomes", "outcomes")}[objective]
        name, unit = self.conventions["primary"].get(objective, default)
        primary = {"name": name, "value": value, "unit": unit, "status": status}
        if status == "pending" and expected_o:
            primary["expected_on"] = max(expected_o)

        secondary = None
        if metric:
            s = self._worst(s_status)
            s_value = None
            if s in ("confirmed", "partial_window") and denominator:
                s_value = round(100.0 * numerator / denominator, 2)
            limit, op = num(request.get("secondary_limit_pct")), request.get("secondary_operator")
            meets = None
            if s == "confirmed" and s_value is not None and limit is not None:
                raw = 100.0 * numerator / denominator
                meets = raw <= limit + 1e-9 if op == "<=" else raw >= limit - 1e-9
            secondary = {"name": metric, "value": s_value,
                         "unit": self.conventions["secondary_unit"].get(metric) or "percent",
                         "status": s, "operator": op,
                         "limit": money(limit) if limit is not None else None, "meets_limit": meets}
            if s == "pending" and expected_s:
                secondary["expected_on"] = max(expected_s)
        return {"spend_usd": money(spend), "qualifying_outcomes": outcomes, "primary": primary,
                "secondary": secondary, "deliveries": per_delivery}

    def query_performance(self, request: dict, overrides: dict | None = None) -> list[dict]:
        """One row per (scope, ad) in the case, with fundability and spend ceiling."""
        overrides = overrides or {}
        as_of, out = request["as_of"], []
        for scope in self.get_case_scopes_and_limits(request["case_id"], as_of):
            sid = scope["scope_id"]
            by_ad = defaultdict(list)
            for d in self.deliveries.get(sid, []):
                if visible(d["delivery_date"], as_of):
                    by_ad[d["ad_id"]].append(d)
            limits = {l["ad_id"]: l for l in scope["ad_limits"]}
            for ad_id in sorted(set(by_ad) | set(limits)):
                ad = self.ads.get(ad_id, {})
                row = {"scope_id": sid, "ad_variant_id": ad_id, "ad_source": ad.get("ad_source"),
                       "pooled_deliveries": len(by_ad.get(ad_id, []))}
                if by_ad.get(ad_id):
                    row.update(self._measure(by_ad[ad_id], request, overrides.get(ad_id)))
                else:
                    row.update({"spend_usd": 0, "qualifying_outcomes": None, "secondary": None,
                                "primary": {"value": None, "status": "unavailable"}, "deliveries": []})
                row["block_reasons"] = self._blocks(row, scope, ad, request)
                row["fundable"] = not row["block_reasons"]
                row["max_fundable_usd"] = self._ceiling(row, scope, limits.get(ad_id), request) if row["fundable"] else 0
                out.append(row)
        return out

    def _blocks(self, row, scope, ad, request) -> list[str]:
        reasons = []
        if not int(scope.get("eligible") or 0):
            reasons.append("scope not eligible")
        if ad.get("ad_source") != "campaign" or ad.get("campaign_id") != request["campaign_id"]:
            reasons.append("peer or other-campaign ad")
        primary, secondary = row["primary"], row["secondary"]
        if primary["status"] != "confirmed" or primary["value"] is None:
            reasons.append(f"primary metric {primary['status']} or undefined")
        elif request["objective"] == "net_value" and primary["value"] <= 0:
            reasons.append("net value not positive")
        elif request["objective"] != "net_value" and not row["qualifying_outcomes"]:
            reasons.append("zero qualifying outcomes")
        if (request.get("secondary_metric") or "").strip():
            if not secondary or secondary["status"] != "confirmed":
                reasons.append("secondary metric not confirmed")
            elif secondary["meets_limit"] is False:
                reasons.append("secondary limit failed")
        return reasons

    def _ceiling(self, row, scope, limit, request):
        caps = [num(request["budget_usd"], 0)]
        if scope.get("max_spend_usd") is not None:
            caps.append(num(scope["max_spend_usd"], 0))
        if limit:
            if limit.get("max_spend_usd") is not None:
                caps.append(num(limit["max_spend_usd"], 0))
            capacity = num(limit.get("remaining_capacity"))
            if capacity is not None:
                if CAPACITY_UNIT == "usd":
                    caps.append(capacity)
                elif CAPACITY_UNIT == "outcomes" and row["qualifying_outcomes"]:
                    caps.append(capacity * row["spend_usd"] / row["qualifying_outcomes"])
                elif capacity <= 0:
                    caps.append(0)
        return money(max(0.0, int(min(caps) * 100 + 1e-6) / 100))

    def get_ab_tests_and_video_segments(self, request: dict) -> dict:
        as_of = request["as_of"]
        ids = {d["delivery_id"] for s in self.case_scopes.get(request["case_id"], [])
               for d in self.deliveries.get(s["scope_id"], []) if visible(d["delivery_date"], as_of)}
        tests = defaultdict(list)
        for row in self.t["ab_tests"]:
            if row["delivery_id"] in ids and visible(row["reported_on"], as_of):
                d = self.delivery[row["delivery_id"]]
                m = self._measure([d], request)
                m.pop("deliveries")
                tests[row["comparison_id"]].append({**row, "ad_id": d["ad_id"], "scope_id": d["scope_id"], "results": m})
        latest = {}
        for r in sorted(self.t["video_segment_metrics"], key=lambda r: day(r["reported_on"])):
            if r["delivery_id"] in ids and visible(r["reported_on"], as_of):
                latest[(r["delivery_id"], r["segment_start_ms"], r["segment_end_ms"])] = r
        segments = []
        for r in latest.values():
            d = self.delivery[r["delivery_id"]]
            start = num(r["playbacks_at_start"])
            retention = round(num(r["playbacks_at_end"], 0) / start, 3) if start else None
            segments.append({**r, "ad_id": d["ad_id"], "scope_id": d["scope_id"], "retention": retention})
        return {"ab_tests": [{"comparison_id": k, "arms": v} for k, v in sorted(tests.items())],
                "video_segments": segments}

    def media_for(self, media_path: str):
        key = str(media_path or "").replace("\\", "/")
        return self.media.get(key) or self.media.get(key.removeprefix("dataset/")) or self.media.get("dataset/" + key)

    def get_campaign_creatives(self, campaign_id: str, case_id: str, with_media: bool = True) -> list[dict]:
        delivered = {d["ad_id"] for s in self.case_scopes.get(case_id, [])
                     for d in self.deliveries.get(s["scope_id"], [])}
        out = []
        for ad in self.t["ads"]:
            if ad["campaign_id"] == campaign_id or ad["ad_id"] in delivered:
                fundable = ad["ad_source"] == "campaign" and ad["campaign_id"] == campaign_id
                out.append({**ad, "can_receive_budget": fundable,
                            "media": self.media_for(ad["media_path"]) if with_media else None})
        return out

    # ------------------------------------------------------------------ validation
    def validate_budget_plan(self, request: dict, allocations: list[dict],
                             unallocated: float, overrides: dict | None = None) -> list[str]:
        """allocations: [{ad_variant_id, scope_id, allocation_usd}]. Returns violations."""
        perf = {(r["scope_id"], r["ad_variant_id"]): r for r in self.query_performance(request, overrides)}
        errors, scope_total, seen = [], defaultdict(float), set()
        budget = num(request["budget_usd"], 0)
        total = sum(a["allocation_usd"] for a in allocations)
        if abs(total + unallocated - budget) > 0.005:
            errors.append(f"budget mismatch: allocations {total} + unallocated {unallocated} != {budget}")
        if total > budget + 0.005 or unallocated < -0.005:
            errors.append("allocations exceed budget")
        for a in allocations:
            key, amount = (a["scope_id"], a["ad_variant_id"]), a["allocation_usd"]
            label = f"{key[1]}@{key[0]}"
            if key in seen:
                errors.append(f"{label}: duplicate allocation")
            seen.add(key)
            scope_total[key[0]] += amount
            if amount < 0:
                errors.append(f"{label}: negative allocation")
            row = perf.get(key)
            if row is None:
                errors.append(f"{label}: placement not in this case or has no visible data")
            elif amount > 0 and not row["fundable"]:
                errors.append(f"{label}: not fundable ({'; '.join(row['block_reasons'])})")
            elif amount > row["max_fundable_usd"] + 0.005:
                errors.append(f"{label}: {amount} exceeds placement ceiling {row['max_fundable_usd']}")
        for sid, amount in scope_total.items():
            cap = num(self.scopes.get(sid, {}).get("max_spend_usd"))
            if cap is not None and amount > cap + 0.005:
                errors.append(f"{sid}: total {amount} exceeds scope max_spend_usd {cap}")
        return errors

    def known_ids(self) -> dict:
        """Every citable ID -> the date it becomes visible ('' = always)."""
        ids = {}
        columns = [("outcome_reports", "report_id", "reported_on"), ("secondary_reports", "report_id", "reported_on"),
                   ("video_segment_metrics", "segment_report_id", "reported_on"), ("ab_tests", "comparison_id", "reported_on"),
                   ("ab_tests", "arm_id", "reported_on"), ("ad_limits", "limit_id", "reported_on"),
                   ("delivery_report", "delivery_id", "delivery_date"), ("case_scopes", "scope_id", None),
                   ("case_scopes", "case_id", None), ("ads", "ad_id", None), ("ads", "campaign_id", None),
                   ("ads", "media_path", None)]
        for table, key, date_key in columns:
            for row in self.t[table]:
                value, when = str(row[key]), day(row[date_key]) if date_key else ""
                ids[value] = min(ids.get(value, when), when)
        for campaign, brief in self.briefs.items():
            ids[brief["source_id"]] = ids[campaign] = ""
        return ids
