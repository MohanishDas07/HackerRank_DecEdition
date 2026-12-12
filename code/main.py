"""Entry point for running the HackerRank Orchestrate December 2026 campaign planning agent."""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from orchestrate.agent import CampaignPlannerAgent
from orchestrate.config import RuntimeConfig
from orchestrate.db import EvidenceStore
from orchestrate.llm import CachedLLMClient, UsageTracker
from orchestrate.media import MediaInspector
from orchestrate.schemas import CasePlan, validate_output_csv_file, write_output_csv


def render_usage_report(summary: dict, provider: str, model: str) -> str:
    """Format token usage and cost analysis matching problem_statement.md requirements."""
    totals = summary["totals"]
    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Requests processed:** {summary['request_count']}",
        f"- **Default provider / planner model:** `{provider}` / `{model}`",
        f"- **Total logical model calls:** {totals['total_calls']} (live: {totals['live_calls']}, cache hits: {totals['cache_hits']})",
        f"- **Total input tokens:** {totals['input_tokens']:,}",
        f"- **Total output tokens:** {totals['output_tokens']:,}",
        f"- **Total tokens:** {totals['total_tokens']:,}",
        f"- **Average tokens per request:** {totals['avg_tokens_per_request']:,.2f}",
        f"- **Estimated total cost (logical):** ${totals['estimated_total_cost_usd']:.6f}",
        f"- **Estimated cost per request:** ${totals['estimated_cost_per_request_usd']:.6f}",
        f"- **Live billed cost (excluding cache hits):** ${totals['live_total_cost_usd']:.6f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Role | Calls (Live / Cached) | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["breakdown"]:
        rate_note = "" if row["pricing_known"] else " (rate unknown)"
        lines.append(
            f"| {row['provider']} | {row['model']} | {row['role']} | "
            f"{row['total_calls']} ({row['live_calls']} / {row['cache_hits']}) | "
            f"{row['input_tokens']:,} | {row['output_tokens']:,} | {row['total_tokens']:,} | "
            f"${row['estimated_cost_usd']:.6f}{rate_note} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_agent(args: argparse.Namespace) -> int:
    """Execute campaign planning pipeline and write output.csv + usage_report.md."""
    cfg = RuntimeConfig.from_env(
        dataset_dir=args.dataset_dir,
        requests_csv=args.requests_csv,
        output_path=args.output,
        cache_dir=args.cache_dir,
        provider=args.provider,
        model=args.model,
        vision_model=args.vision_model,
    )

    tracker = UsageTracker()
    llm_client = CachedLLMClient(
        provider=cfg.provider,
        cache_dir=cfg.cache_dir,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        usage_tracker=tracker,
    )
    media_inspector = MediaInspector(cfg.dataset_dir)

    with EvidenceStore(cfg.dataset_dir) as store:
        requests = store.load_requests(cfg.requests_csv)
        if args.case_ids:
            wanted = {c.strip() for c in args.case_ids.split(",") if c.strip()}
            requests = [r for r in requests if r["case_id"] in wanted]
        if args.limit is not None and args.limit > 0:
            requests = requests[: args.limit]

        agent = CampaignPlannerAgent(
            config=cfg,
            store=store,
            llm_client=llm_client,
            media_inspector=media_inspector,
        )

        plans_by_id: dict[str, CasePlan] = {}
        failures: list[tuple[str, str]] = []

        if args.workers <= 1:
            for req in requests:
                cid = req["case_id"]
                try:
                    plans_by_id[cid] = agent.solve_case(req, save_trace=True)
                except Exception as exc:
                    failures.append((cid, str(exc)))
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(agent.solve_case, req, True): req["case_id"] for req in requests}
                for fut in as_completed(futures):
                    cid = futures[fut]
                    try:
                        plans_by_id[cid] = fut.result()
                    except Exception as exc:
                        failures.append((cid, str(exc)))

    ordered_ids = [r["case_id"] for r in requests]
    if failures:
        print(f"ERROR: {len(failures)} cases failed during agent run:", file=sys.stderr)
        for cid, msg in failures[:20]:
            print(f"  - {cid}: {msg}", file=sys.stderr)
        return 1

    ordered_plans = [plans_by_id[cid] for cid in ordered_ids]
    write_output_csv(ordered_plans, cfg.output_csv)
    csv_errors = validate_output_csv_file(cfg.output_csv, ordered_ids)
    if csv_errors:
        print("ERROR: output.csv validation failed:", file=sys.stderr)
        for err in csv_errors[:20]:
            print(f"  - {err}", file=sys.stderr)
        return 1

    usage_summary = tracker.summarize(len(ordered_plans))
    cfg.usage_report_md.parent.mkdir(parents=True, exist_ok=True)
    cfg.usage_report_md.write_text(
        render_usage_report(usage_summary, cfg.provider, cfg.model),
        encoding="utf-8",
        newline="\n",
    )
    print(f"Wrote {len(ordered_plans)} rows to {cfg.output_csv} and usage report to {cfg.usage_report_md}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HackerRank Orchestrate December 2026 Campaign Agent")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Path to dataset directory.")
    parser.add_argument("--requests-csv", type=str, default=None, help="Path to requests CSV (default marketing_requests.csv).")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path (default <repo_root>/output.csv).")
    parser.add_argument("--cache-dir", type=str, default=None, help="Disk cache directory for LLM calls.")
    parser.add_argument("--provider", type=str, default=None, help="LLM provider override (gemini|openai|anthropic|mock).")
    parser.add_argument("--model", type=str, default=None, help="Planner model identifier override.")
    parser.add_argument("--vision-model", type=str, default=None, help="Vision model identifier override.")
    parser.add_argument("--case-ids", type=str, default=None, help="Comma-separated case IDs to run.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of requests processed.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent request workers (default 1).")
    return parser


if __name__ == "__main__":
    raise SystemExit(run_agent(build_parser().parse_args()))
