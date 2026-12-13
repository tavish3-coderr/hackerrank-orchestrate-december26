"""Run the agent over a request file.  Usage (repo root):  python code/main.py"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from agent import MarketingCampaignAgent, ModelPool, UsageTracker
from db_tools import CODE, ROOT, DatasetStore, read_csv
from media_inspector import inspect_missing

HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]

# USD per 1M tokens (input, output incl. thinking), standard paid tier, checked 13 Dec 2026.
# The 3.8/3.6 Flash rates are introductory and are announced to double on 1 Jan 2027.
PRICES = {"gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75), "gemini-3.6-flash": (0.75, 3.75),
          "gemini-3.5-flash-lite": (0.30, 2.50), "gemini-3.1-flash-lite": (0.25, 1.50)}


def write_output(path: Path, requests: list, rows: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[r["case_id"]] for r in requests if r["case_id"] in rows)


def usage_report(path: Path, media_usage: Path, agent_usage: dict, cases: int) -> None:
    lines = ["# Model usage and cost report", "",
             f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. Cases with traces: {cases}.", "",
             "| Stage | Model | Calls | Failed calls | Input tokens | Output tokens | Est. USD |",
             "|---|---|---|---|---|---|---|"]
    media = json.loads(media_usage.read_text(encoding="utf-8")) if media_usage.exists() else {"by_model": {}}
    totals = {}
    for stage, data in (("media inspection", media), ("agent", agent_usage)):
        total = totals[stage] = [0, 0, 0, 0.0]
        for model, s in sorted(data["by_model"].items()):
            price = PRICES.get(model)
            cost = (s["input_tokens"] * price[0] + s["output_tokens"] * price[1]) / 1e6 if price else 0.0
            shown = f"{cost:.4f}" if price else "unpriced"
            lines.append(f"| {stage} | {model} | {s['calls']} | {s.get('errors', 0)} | {s['input_tokens']:,} "
                         f"| {s['output_tokens']:,} | {shown} |")
            for i, value in enumerate((s["calls"], s["input_tokens"], s["output_tokens"], cost)):
                total[i] += value
    everything = [sum(t[i] for t in totals.values()) for i in range(4)]
    n = max(cases, 1)
    lines += ["", "## Totals", "", "| Stage | Calls | Input | Output | USD |", "|---|---|---|---|---|"]
    for name, t in list(totals.items()) + [("all", everything)]:
        lines.append(f"| {name} | {t[0]} | {t[1]:,} | {t[2]:,} | {t[3]:.4f} |")
    a = totals["agent"]
    lines += ["", "## Per request", "",
              f"- Agent: {a[0]/n:.2f} calls, {a[1]/n:,.0f} input and {a[2]/n:,.0f} output tokens, ${a[3]/n:.5f}",
              f"- Including one-off media inspection (amortised): ${everything[3]/n:.5f}", "",
              "Prices are list-price estimates (PRICES in code/main.py); free-tier usage may be billed at zero.",
              "Agent totals are cumulative for this traces directory, including retries and re-runs."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(ROOT / "dataset" / "marketing_requests.csv"))
    ap.add_argument("--output")
    ap.add_argument("--traces-dir")
    ap.add_argument("--usage-report")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--cases", help="comma-separated case_ids")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-media", action="store_true")
    ap.add_argument("--no-validator", action="store_true")
    args = ap.parse_args()

    # Ablation runs get their own files so they can never overwrite the real submission.
    suffix = ("_nomedia" if args.no_media else "") + ("_novalidator" if args.no_validator else "")
    output = Path(args.output or ROOT / f"output{suffix}.csv")
    traces = Path(args.traces_dir or CODE / f"traces{suffix}")
    report = Path(args.usage_report or CODE / "evaluation" / f"usage_report{suffix}.md")

    requests = read_csv(Path(args.input))
    if args.cases:
        wanted = set(args.cases.split(","))
        requests = [r for r in requests if r["case_id"] in wanted]
    if args.limit:
        requests = requests[: args.limit]
    if not requests:
        print("No matching requests.")
        return 1

    store = DatasetStore()
    tracker = UsageTracker(traces / "_agent_usage.json")
    pool = ModelPool(tracker)
    if not args.no_media:
        added = inspect_missing(store, pool, CODE / "media_cache.json", CODE / "media_usage.json")
        print(f"Media cache: {len(store.media)} entries ({added} newly inspected)")
    agent = MarketingCampaignAgent(store, pool, traces, not args.no_media, not args.no_validator)

    rows, todo = {}, []
    for request in requests:
        path = traces / f"{request['case_id']}.json"
        if not args.no_resume and path.exists():
            try:
                trace = json.loads(path.read_text(encoding="utf-8"))
                if trace.get("status") == "ok" and trace.get("fingerprint") == agent.fingerprint(request):
                    rows[request["case_id"]] = trace["row"]
                    continue
            except (ValueError, KeyError):
                pass
        todo.append(request)
    print(f"{len(rows)} resumed from traces, {len(todo)} to run with {args.workers} workers")

    failures = {}
    executor = ThreadPoolExecutor(max_workers=max(1, args.workers))
    futures = {executor.submit(agent.run, r): r["case_id"] for r in todo}
    try:
        for i, future in enumerate(as_completed(futures), 1):
            case_id = futures[future]
            try:
                rows[case_id] = future.result()
                print(f"[{i}/{len(todo)}] {case_id} ok", flush=True)
            except Exception as error:
                failures[case_id] = str(error)
                print(f"[{i}/{len(todo)}] {case_id} FAILED: {error}", flush=True)
            if i % 10 == 0:
                write_output(output, requests, rows)
    except KeyboardInterrupt:
        print("Interrupted; finishing in-flight cases. Re-run the same command to resume.")
        executor.shutdown(wait=True, cancel_futures=True)
        return 130
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        write_output(output, requests, rows)
        cases = len([p for p in traces.glob("*.json") if not p.name.startswith("_")])
        usage_report(report, CODE / "media_usage.json", tracker.data, cases)

    print(f"Wrote {len(rows)}/{len(requests)} rows to {output}; usage report: {report}")
    if failures:
        print(f"{len(failures)} cases failed (no placeholder rows written). Re-run to retry them.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
