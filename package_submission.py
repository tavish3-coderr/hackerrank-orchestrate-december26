"""Validate output.csv and build code.zip (and optionally chat_transcript.zip)."""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
SKIP_DIRS = {".venv", "venv", "__pycache__", "dataset", ".git"}
MAX_BYTES = 50 * 1024 * 1024


def fail(message: str):
    sys.exit(f"ERROR: {message}")


def validate_output(path: Path, requests: Path) -> None:
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
        fail("output.csv must be UTF-8 without BOM and use LF line endings")
    csv.field_size_limit(2**31 - 1)
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    if reader.fieldnames != HEADER:
        fail(f"bad header: {reader.fieldnames}")
    rows = list(reader)
    with open(requests, encoding="utf-8-sig", newline="") as handle:
        expected = [r["case_id"] for r in csv.DictReader(handle)]
    ids = [r["case_id"] for r in rows]
    if len(ids) != 500 or len(set(ids)) != 500 or set(ids) != set(expected):
        fail(f"need 500 unique case_ids matching the requests; got {len(ids)} rows, {len(set(ids))} unique, "
             f"{len(set(expected) - set(ids))} missing")
    for row in rows:
        for column in HEADER:
            if column.endswith("_json"):
                cell = row[column]
                if "\n" in cell or not isinstance(json.loads(cell), list):
                    fail(f"{row['case_id']} {column}: not a single-line JSON array")
        float(row["unallocated_budget_usd"])
    print(f"output.csv OK: {len(rows)} rows")


def secret_values() -> list[bytes]:
    env = ROOT / ".env"
    values = []
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                value = line.split("=", 1)[1].strip().strip("\"'")
                if len(value) >= 16:
                    values.append(value.encode())
    return values


def check_secrets(name: str, data: bytes, secrets: list[bytes]) -> None:
    if any(s in data for s in secrets) or re.search(rb"AIza[0-9A-Za-z_\-]{35}", data):
        fail(f"possible API key in {name}; remove it before packaging")


def wanted(rel: Path) -> bool:
    if any(p in SKIP_DIRS or p.startswith("traces_") for p in rel.parts[:-1]):
        return False
    name = rel.name.lower()
    return not (name.startswith((".env", "sample_", "usage_sample", "usage_no", "usage_report_no", "_eval", "~"))
                or name.endswith((".pyc", ".tmp", ".zip", ".bak", ".log", ".swp")))


def build(target: Path, entries: list[tuple[Path, str]], secrets) -> None:
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path, name in entries:
            data = path.read_bytes()
            if path.suffix != ".zip":
                check_secrets(name, data, secrets)
            archive.writestr(name, data)
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            fail(f"{target.name} is corrupt")
    size = target.stat().st_size
    if size >= MAX_BYTES:
        fail(f"{target.name} is {size/1e6:.1f} MB (limit 50 MB)")
    print(f"{target.name}: {len(entries)} files, {size/1e6:.2f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-transcript", action="store_true")
    ap.add_argument("--log", help="chat log (default: ./log.txt, then ~/hackerrank_orchestrate/log.txt)")
    ap.add_argument("--agent-trace-source", default=str(CODE / "traces"), help="folder or file for agent-trace.zip")
    args = ap.parse_args()

    validate_output(ROOT / "output.csv", ROOT / "dataset" / "marketing_requests.csv")
    for required in ("README.md", "requirements.txt", "main.py", "media_cache.json",
                     "evaluation/main.py", "evaluation/evaluation.md", "evaluation/usage_report.md"):
        if not (CODE / required).exists():
            fail(f"missing code/{required}")
    if not any((CODE / "traces").glob("*.json")):
        fail("code/traces is empty")

    secrets = secret_values()
    files = sorted(p for p in CODE.rglob("*") if p.is_file() and wanted(p.relative_to(CODE)))
    target = ROOT / "code.zip"
    build(target, [(p, p.relative_to(ROOT).as_posix()) for p in files], secrets)

    if args.build_transcript:
        candidates = [Path(args.log)] if args.log else [ROOT / "log.txt", Path.home() / "hackerrank_orchestrate" / "log.txt"]
        log = next((c for c in candidates if c.is_file()), None)
        if not log:
            fail("log.txt not found; pass --log PATH")
        source = Path(args.agent_trace_source)
        traces = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.is_file())
        if not traces:
            fail(f"no files in {source}")
        base = source.parent if source.is_file() else source
        build(ROOT / "agent-trace.zip", [(p, p.relative_to(base).as_posix()) for p in traces], secrets)
        build(ROOT / "chat_transcript.zip", [(log, "log.txt"), (ROOT / "agent-trace.zip", "agent-trace.zip")], secrets)


if __name__ == "__main__":
    main()
