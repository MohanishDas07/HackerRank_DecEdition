"""Entry point for running the HackerRank Orchestrate December 2026 Evaluator."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from evaluation.checks import (
    CaseEvalResult,
    compare_against_held_out,
    evaluate_single_case,
    render_evaluation_report,
)
from orchestrate.config import RuntimeConfig
from orchestrate.db import EvidenceStore
from orchestrate.llm import CachedLLMClient, UsageTracker


def run_evaluation(args: argparse.Namespace) -> int:
    """Audit generated output.csv and scored agent traces against raw dataset rules."""
    cfg = RuntimeConfig.from_env(
        dataset_dir=args.dataset_dir,
        requests_csv=args.requests_csv,
        output_path=args.output,
        cache_dir=args.cache_dir,
        provider=args.provider,
        judge_model=args.judge_model,
    )
    traces_dir = Path(args.traces_dir).resolve() if args.traces_dir else cfg.traces_dir
    eval_out = Path(args.eval_out).resolve() if args.eval_out else cfg.evaluation_md

    if not cfg.output_csv.is_file():
        print(f"ERROR: Generated output CSV not found at {cfg.output_csv}", file=sys.stderr)
        return 1

    with open(cfg.output_csv, "r", encoding="utf-8", newline="") as fh:
        output_rows = {row["case_id"]: row for row in csv.DictReader(fh)}

    tracker = UsageTracker()
    judge_client: CachedLLMClient | None = None
    if not args.skip_judge and cfg.provider not in {"unconfigured", "mock"}:
        judge_client = CachedLLMClient(
            provider=cfg.provider,
            cache_dir=cfg.cache_dir,
            temperature=0.0,
            max_tokens=1500,
            usage_tracker=tracker,
        )

    with EvidenceStore(cfg.dataset_dir) as store:
        requests = store.load_requests(cfg.requests_csv)
        if args.case_ids:
            wanted = {c.strip() for c in args.case_ids.split(",") if c.strip()}
            requests = [r for r in requests if r["case_id"] in wanted]
        if args.limit is not None and args.limit > 0:
            requests = requests[: args.limit]

        def _eval_one(req: dict) -> CaseEvalResult:
            cid = req["case_id"]
            t_path = traces_dir / f"{cid}.json"
            trace_data = json.loads(t_path.read_text(encoding="utf-8")) if t_path.is_file() else None
            return evaluate_single_case(
                request_row=req,
                output_row=output_rows.get(cid),
                trace_data=trace_data,
                store=store,
                judge_client=judge_client,
                judge_model=cfg.judge_model,
                require_trace=not args.allow_missing_traces,
            )

        results_map: dict[str, CaseEvalResult] = {}
        if args.workers <= 1:
            for req in requests:
                res = _eval_one(req)
                results_map[res.case_id] = res
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(_eval_one, req): req["case_id"] for req in requests}
                for fut in as_completed(futures):
                    res = fut.result()
                    results_map[res.case_id] = res

    ordered_results = [results_map[r["case_id"]] for r in requests]
    held_out_summary = None
    if args.compare_expected:
        held_out_summary = compare_against_held_out(Path(args.compare_expected).resolve(), output_rows)

    report_md = render_evaluation_report(ordered_results, held_out_summary=held_out_summary)
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(report_md, encoding="utf-8", newline="\n")

    passed_cnt = sum(1 for r in ordered_results if r.passed)
    print(f"Evaluated {len(ordered_results)} cases: {passed_cnt} PASS, {len(ordered_results) - passed_cnt} FAIL -> {eval_out}")
    if args.strict_exit and passed_cnt != len(ordered_results):
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HackerRank Orchestrate December 2026 Evaluator")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Path to dataset directory.")
    parser.add_argument("--requests-csv", type=str, default=None, help="Path to requests CSV.")
    parser.add_argument("--output", type=str, default=None, help="Path to generated output.csv.")
    parser.add_argument("--traces-dir", type=str, default=None, help="Directory holding per-case trace JSON files.")
    parser.add_argument("--eval-out", type=str, default=None, help="Path to write evaluation.md.")
    parser.add_argument("--cache-dir", type=str, default=None, help="LLM cache directory for judge calls.")
    parser.add_argument("--provider", type=str, default=None, help="Judge LLM provider override.")
    parser.add_argument("--judge-model", type=str, default=None, help="Judge model identifier override.")
    parser.add_argument("--skip-judge", action="store_true", help="Run deterministic checks only.")
    parser.add_argument("--allow-missing-traces", action="store_true", help="Do not fail if per-case trace files are absent.")
    parser.add_argument("--compare-expected", type=str, default=None, help="Optional held-out expected CSV (e.g. dataset/sample_output.csv).")
    parser.add_argument("--case-ids", type=str, default=None, help="Comma-separated case IDs to evaluate.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of cases evaluated.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent evaluator workers.")
    parser.add_argument("--strict-exit", action="store_true", help="Exit with code 2 if any case fails evaluation.")
    return parser


if __name__ == "__main__":
    raise SystemExit(run_evaluation(build_parser().parse_args()))
