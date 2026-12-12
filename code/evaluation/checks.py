"""Per-case deterministic + LLM-judge evaluator checks grounded in raw <= as_of dataset evidence."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orchestrate.agent import _collect_valid_source_ids, _extract_active_ad_caps
from orchestrate.calculator import (
    compute_primary_metric,
    compute_secondary_metric,
    verify_allocations_constraints,
)
from orchestrate.db import EvidenceStore
from orchestrate.llm import CachedLLMClient
from orchestrate.prompts import LLM_JUDGE_SYSTEM_PROMPT
from orchestrate.schemas import CasePlan, OUTPUT_CSV_COLUMNS


@dataclass
class CaseEvalResult:
    """Honest multi-pillar verdict for one scored case."""

    case_id: str
    passed: bool
    evidence_ok: bool
    reasoning_ok: bool
    decision_ok: bool
    failures: list[tuple[str, str]] = field(default_factory=list)  # (category, detail)
    judge_summary: str = ""
    relevant_steps: list[str] = field(default_factory=list)


def evaluate_single_case(
    request_row: dict[str, Any],
    output_row: dict[str, str] | None,
    trace_data: dict[str, Any] | None,
    store: EvidenceStore,
    judge_client: CachedLLMClient | None = None,
    judge_model: str = "",
    require_trace: bool = True,
) -> CaseEvalResult:
    """Evaluate one case across Evidence, Reasoning, and Decision pillars."""
    cid = request_row["case_id"]
    bundle = store.get_case_evidence(request_row, include_audit_future_ids=True)
    failures: list[tuple[str, str]] = []
    relevant_steps: list[str] = []

    evidence_ok = True
    reasoning_ok = True
    decision_ok = True

    if output_row is None:
        return CaseEvalResult(
            case_id=cid,
            passed=False,
            evidence_ok=False,
            reasoning_ok=False,
            decision_ok=False,
            failures=[("missing_output_row", f"No row found in output.csv for {cid}")],
        )

    # Parse JSON cells safely
    parsed_cells: dict[str, Any] = {}
    for col in [c for c in OUTPUT_CSV_COLUMNS if c.endswith("_json")]:
        try:
            val = json.loads(output_row.get(col, ""))
            if not isinstance(val, list):
                raise ValueError("not a JSON array")
            parsed_cells[col] = val
        except Exception as exc:
            decision_ok = False
            failures.append(("invalid_json_cell", f"{col}: {exc}"))
            parsed_cells[col] = []

    # 1. EVIDENCE PILLAR
    future_ids = _flatten_future_ids(bundle.get("_audit_excluded_future_ids", {}))
    valid_sources = _collect_valid_source_ids(bundle)
    expected_scopes = {s["scope_id"] for s in bundle["scopes"]}

    if trace_data is None:
        if require_trace:
            evidence_ok = False
            failures.append(("missing_trace", f"Missing scored agent trace for {cid}."))
    else:
        tr_scopes = set(trace_data.get("retrieved_scope_ids", []))
        if tr_scopes != expected_scopes:
            evidence_ok = False
            failures.append(("scope_retrieval_mismatch", f"Trace scopes {sorted(tr_scopes)} != expected {sorted(expected_scopes)}"))
        tr_dels = set(trace_data.get("retrieved_delivery_ids", []))
        leaked_tr_dels = tr_dels & future_ids
        if leaked_tr_dels:
            evidence_ok = False
            failures.append(("post_cutoff_leak", f"Trace included post-cutoff deliveries: {sorted(leaked_tr_dels)}"))
        tool_names = [t.get("tool_name") for t in trace_data.get("tool_calls", [])]
        if tool_names:
            relevant_steps.append(f"Tools called: {', '.join(str(x) for x in tool_names)}")

    for ref in parsed_cells["evidence_refs_json"]:
        sid = str(ref.get("source_id", ""))
        if sid in future_ids:
            evidence_ok = False
            failures.append(("post_cutoff_leak", f"evidence_refs cites future source_id '{sid}'."))
        elif sid not in valid_sources:
            evidence_ok = False
            failures.append(("hallucinated_source_id", f"evidence_refs cites unknown source_id '{sid}'."))

    for ref_del in bundle.get("referenced_delivery_ids", []):
        cited = {str(r.get("source_id", "")) for r in parsed_cells["evidence_refs_json"]}
        if ref_del not in cited:
            relevant_steps.append(f"Benchmark {ref_del} queried via request.")

    # 2. REASONING & RECOMPUTATION PILLAR
    dm_errors = _verify_decision_metrics_against_raw(request_row, parsed_cells["decision_metrics_json"], bundle)
    for err in dm_errors:
        reasoning_ok = False
        failures.append(("metric_math_mismatch", err))

    cmp_errors = _verify_comparisons_against_raw(parsed_cells["comparisons_json"], bundle)
    for err in cmp_errors:
        reasoning_ok = False
        failures.append(("comparison_error", err))

    # 3. DECISION, BUDGET & GUARDRAIL PILLAR
    scopes_by_id = {s["scope_id"]: s for s in bundle["scopes"]}
    active_ad_caps = _extract_active_ad_caps(bundle["ad_limits"])
    try:
        unalloc = float(output_row.get("unallocated_budget_usd", ""))
    except ValueError:
        unalloc = -1.0
        decision_ok = False
        failures.append(("invalid_unallocated_budget", "unallocated_budget_usd is not numeric."))

    allocs = parsed_cells["allocations_json"]
    verdict = verify_allocations_constraints(
        budget_usd=float(request_row["budget_usd"]),
        allocations=allocs,
        scopes_by_id=scopes_by_id,
        active_ad_caps=active_ad_caps,
    )
    if not verdict.ok:
        decision_ok = False
        for err in verdict.errors:
            failures.append(("allocation_constraint_violation", err))
    elif abs(verdict.unallocated_budget_usd - unalloc) > 0.015:
        decision_ok = False
        failures.append(
            ("budget_reconciliation_mismatch", f"unallocated_budget_usd={unalloc} != expected {verdict.unallocated_budget_usd}")
        )

    # Verify schema completeness cleanly using CasePlan
    try:
        CasePlan(
            case_id=cid,
            allocations=allocs,
            unallocated_budget_usd=unalloc,
            decision_metrics=parsed_cells["decision_metrics_json"],
            creative_recommendations=parsed_cells["creative_recommendations_json"],
            comparisons=parsed_cells["comparisons_json"],
            evidence_refs=parsed_cells["evidence_refs_json"],
            rationale=output_row.get("rationale", ""),
        )
    except Exception as exc:
        decision_ok = False
        failures.append(("schema_validation_error", str(exc)))

    # Guardrail verification directly against raw <= as_of secondary_reports
    gr_errors = _verify_allocated_guardrails_raw(request_row, allocs, bundle)
    for err in gr_errors:
        decision_ok = False
        failures.append(("guardrail_violation", err))

    # Optional LLM Judge review over reasoning, creative citations, A/B isolation & completeness
    judge_summary = "Deterministic audit only (LLM judge skipped)."
    if judge_client is not None and judge_client.provider not in {"unconfigured"} and judge_model:
        judge_payload = {
            "request": request_row,
            "campaign_brief": bundle["campaign_brief"],
            "scopes": bundle["scopes"],
            "ads": bundle["ads"],
            "ad_limits": bundle["ad_limits"],
            "ab_tests": bundle["ab_tests"],
            "video_segment_metrics": bundle["video_segment_metrics"],
            "trace_tool_calls": (trace_data or {}).get("tool_calls", []),
            "candidate_output": {
                "allocations": allocs,
                "unallocated_budget_usd": unalloc,
                "decision_metrics": parsed_cells["decision_metrics_json"],
                "creative_recommendations": parsed_cells["creative_recommendations_json"],
                "comparisons": parsed_cells["comparisons_json"],
                "evidence_refs": parsed_cells["evidence_refs_json"],
                "rationale": output_row.get("rationale", ""),
            },
        }
        j_res = judge_client.generate_json(
            model=judge_model,
            role="judge",
            system_prompt=LLM_JUDGE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": json.dumps(judge_payload, ensure_ascii=False)}],
        )
        jp = j_res.parsed_json or {}
        judge_summary = str(jp.get("summary", j_res.text[:240]))
        if jp.get("evidence_pass") is False:
            evidence_ok = False
        if jp.get("reasoning_pass") is False:
            reasoning_ok = False
        if jp.get("decision_pass") is False:
            decision_ok = False
        for jf in jp.get("failures", []):
            if isinstance(jf, dict) and jf.get("severity") == "critical":
                cat = f"judge_{jf.get('category', 'reasoning')}"
                failures.append((cat, str(jf.get("detail", "Critical judge failure"))))
                if jf.get("category") == "evidence":
                    evidence_ok = False
                elif jf.get("category") == "decision":
                    decision_ok = False
                else:
                    reasoning_ok = False

    passed = evidence_ok and reasoning_ok and decision_ok and len(failures) == 0
    return CaseEvalResult(
        case_id=cid,
        passed=passed,
        evidence_ok=evidence_ok,
        reasoning_ok=reasoning_ok,
        decision_ok=decision_ok,
        failures=failures,
        judge_summary=judge_summary,
        relevant_steps=relevant_steps,
    )


def _flatten_future_ids(excluded: dict[str, list[str]]) -> set[str]:
    out: set[str] = set()
    for vals in excluded.values():
        out.update(vals)
    return out


def _verify_decision_metrics_against_raw(
    req: dict[str, Any],
    decision_metrics: list[dict[str, Any]],
    bundle: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    dels_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in bundle["deliveries"]:
        dels_by_pair[(d["ad_id"], d["scope_id"])].append(d)

    outs_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in bundle["outcome_reports"]:
        if o["event"] == req["success_event"] and o["stage"] == "outcome":
            outs_by_del[o["delivery_id"]].append(o)

    secs_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in bundle["secondary_reports"]:
        if s["metric"] == req["secondary_metric"]:
            secs_by_del[s["delivery_id"]].append(s)

    for dm in decision_metrics:
        aid = dm.get("ad_variant_id")
        sid = (dm.get("scope") or {}).get("scope_id")
        primary = dm.get("primary") or {}
        sec = dm.get("secondary") or {}

        # Internal secondary consistency check
        if sec.get("value") is not None and sec.get("meets_limit") is not None and sec.get("limit") is not None:
            op = sec.get("operator")
            val = float(sec["value"])
            lim = float(sec["limit"])
            exp_pass = (val <= lim + 0.015) if op == "<=" else (val >= lim - 0.015)
            strict_fail = (val > lim + 0.015) if op == "<=" else (val < lim - 0.015)
            if sec["meets_limit"] is True and strict_fail:
                errors.append(f"({aid}, {sid}) secondary meets_limit=true contradicts {val} {op} {lim}.")
            elif sec["meets_limit"] is False and exp_pass and abs(val - lim) > 0.015:
                errors.append(f"({aid}, {sid}) secondary meets_limit=false contradicts {val} {op} {lim}.")

        # Internal numerator/denominator consistency check
        if sec.get("numerator") is not None and sec.get("denominator"):
            calc = compute_secondary_metric(
                str(sec.get("name", req["secondary_metric"])),
                str(sec.get("operator", req["secondary_operator"])),
                float(sec.get("limit", req["secondary_limit_pct"])),
                int(sec["numerator"]),
                int(sec["denominator"]),
            )
            if sec.get("value") is not None and calc.value is not None and abs(float(sec["value"]) - calc.value) > 0.02:
                errors.append(f"({aid}, {sid}) secondary value {sec['value']} != {calc.value} ({sec['numerator']}/{sec['denominator']}).")

        # Compare against raw deliveries for single-delivery pairs when confirmed
        dels = dels_by_pair.get((str(aid), str(sid)), [])
        if len(dels) == 1 and primary.get("status") == "confirmed":
            did = dels[0]["delivery_id"]
            spend = float(dels[0]["spend_usd"])
            snaps = outs_by_del.get(did, [])
            if snaps:
                possible_vals = set()
                for o in snaps:
                    pm = compute_primary_metric(
                        objective=req["objective"],
                        spend_usd=spend,
                        qualifying_outcomes=o.get("count"),
                        unit_value_usd=req.get("outcome_value_usd"),
                        incentive_cost_usd=req.get("incentive_cost_usd") or 0.0,
                    )
                    if pm.value is not None:
                        possible_vals.add(pm.value)
                if primary.get("value") is not None and possible_vals:
                    if not any(abs(float(primary["value"]) - pv) <= 0.02 for pv in possible_vals):
                        # Only flag if outcome_value_usd wasn't overridden by ad_limits signed SKU terms
                        if req["objective"] != "net_value" or req.get("outcome_value_usd") is not None:
                            errors.append(
                                f"({aid}, {sid}) reported primary={primary['value']} does not match raw snapshots {sorted(possible_vals)}."
                            )

            sec_snaps = secs_by_del.get(did, [])
            if sec_snaps and sec.get("name") == req["secondary_metric"]:
                latest_sec = sec_snaps[-1]
                sc = compute_secondary_metric(
                    metric_name=req["secondary_metric"],
                    operator=req["secondary_operator"],
                    limit_pct=float(req["secondary_limit_pct"]),
                    numerator=latest_sec.get("numerator"),
                    denominator=latest_sec.get("denominator"),
                )
                if sec.get("status") == "confirmed" and sc.status == "pending":
                    errors.append(f"({aid}, {sid}) marked secondary confirmed while latest raw report {latest_sec['report_id']} is pending.")
                elif sec.get("value") is not None and sc.value is not None and abs(float(sec["value"]) - sc.value) > 0.02:
                    errors.append(f"({aid}, {sid}) secondary value {sec['value']} != raw {sc.value}.")
    return errors


def _verify_comparisons_against_raw(comparisons: list[dict[str, Any]], bundle: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    ab_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in bundle["ab_tests"]:
        ab_by_id[row["comparison_id"]].append(row)

    for cmp_item in comparisons:
        status = cmp_item.get("status")
        cid = cmp_item.get("comparison_id")
        if status == "analyzed":
            if cid not in ab_by_id:
                errors.append(f"Analyzed comparison '{cid}' not found <= as_of.")
        elif status == "proposed":
            if cid is not None:
                errors.append(f"Proposed comparison must have comparison_id=null, got '{cid}'.")
            if cmp_item.get("estimated_cost_usd") is not None and cmp_item.get("available_for_test_usd") is not None:
                est = float(cmp_item["estimated_cost_usd"])
                avail = float(cmp_item["available_for_test_usd"])
                exp_fit = est <= avail + 1e-6
                if cmp_item.get("fits_budget") is not None and cmp_item["fits_budget"] != exp_fit:
                    errors.append(f"Proposed test fits_budget={cmp_item['fits_budget']} contradicts est={est} vs avail={avail}.")
    return errors


def _verify_allocated_guardrails_raw(
    req: dict[str, Any],
    allocations: list[dict[str, Any]],
    bundle: dict[str, Any],
) -> list[str]:
    """Ensure no allocation goes to a placement whose latest raw secondary check <= as_of failed or is pending."""
    errors: list[str] = []
    dels_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in bundle["deliveries"]:
        dels_by_pair[(d["ad_id"], d["scope_id"])].append(d)

    secs_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in bundle["secondary_reports"]:
        if s["metric"] == req["secondary_metric"]:
            secs_by_del[s["delivery_id"]].append(s)

    for al in allocations:
        aid = al.get("ad_variant_id")
        sid = (al.get("scope") or {}).get("scope_id")
        dels = dels_by_pair.get((str(aid), str(sid)), [])
        if not dels:
            errors.append(f"Allocated ({aid}, {sid}) has no historical deliveries <= as_of.")
            continue
        if len(dels) == 1:
            did = dels[0]["delivery_id"]
            snaps = secs_by_del.get(did, [])
            if snaps:
                latest = snaps[-1]
                sc = compute_secondary_metric(
                    metric_name=req["secondary_metric"],
                    operator=req["secondary_operator"],
                    limit_pct=float(req["secondary_limit_pct"]),
                    numerator=latest.get("numerator"),
                    denominator=latest.get("denominator"),
                )
                if sc.status == "pending":
                    errors.append(f"Allocated ({aid}, {sid}) with pending secondary report {latest['report_id']}.")
                elif sc.meets_limit is False:
                    errors.append(
                        f"Allocated ({aid}, {sid}) violates secondary guardrail ({sc.value}% vs {sc.operator} {sc.limit}%)."
                    )
    return errors


def compare_against_held_out(
    sample_expected_csv: Path,
    generated_rows: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Compare generated output rows against held-out sample_output.csv strictly for regression reporting."""
    with open(sample_expected_csv, "r", encoding="utf-8", newline="") as fh:
        expected = list(csv.DictReader(fh))
    exact_alloc = 0
    exact_unalloc = 0
    details: list[dict[str, Any]] = []
    for exp in expected:
        cid = exp["case_id"]
        gen = generated_rows.get(cid)
        if not gen:
            details.append({"case_id": cid, "alloc_match": False, "unalloc_match": False, "note": "missing row"})
            continue
        exp_al = {(a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2)) for a in json.loads(exp["allocations_json"])}
        gen_al = {(a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2)) for a in json.loads(gen["allocations_json"])}
        al_ok = exp_al == gen_al
        un_ok = abs(float(exp["unallocated_budget_usd"]) - float(gen["unallocated_budget_usd"])) < 0.02
        if al_ok:
            exact_alloc += 1
        if un_ok:
            exact_unalloc += 1
        details.append({"case_id": cid, "alloc_match": al_ok, "unalloc_match": un_ok})
    return {
        "total": len(expected),
        "exact_alloc_matches": exact_alloc,
        "exact_unalloc_matches": exact_unalloc,
        "details": details,
    }


def render_evaluation_report(
    results: list[CaseEvalResult],
    held_out_summary: dict[str, Any] | None = None,
) -> str:
    """Render honest evaluation.md with aggregate failure breakdown and one verdict per case_id."""
    total = len(results)
    passed_cnt = sum(1 for r in results if r.passed)
    failed_cnt = total - passed_cnt
    ev_fail = sum(1 for r in results if not r.evidence_ok)
    rs_fail = sum(1 for r in results if not r.reasoning_ok)
    dc_fail = sum(1 for r in results if not r.decision_ok)

    cat_counts = Counter()
    for r in results:
        for cat, _ in r.failures:
            cat_counts[cat] += 1

    lines = [
        "# Campaign Agent Evaluation Report",
        "",
        f"- **Total cases evaluated:** {total}",
        f"- **Passed:** {passed_cnt} ({(passed_cnt / max(1, total)) * 100:.1f}%)",
        f"- **Failed:** {failed_cnt} ({(failed_cnt / max(1, total)) * 100:.1f}%)",
        "",
        "## Pillar & Failure Breakdown",
        "",
        f"- **Evidence Retrieval & Cutoff Failures:** {ev_fail}",
        f"- **Reasoning, Math & Comparison Failures:** {rs_fail}",
        f"- **Decision, Budget & Guardrail Failures:** {dc_fail}",
        "",
    ]

    if cat_counts:
        lines.extend(["| Failure Category | Count |", "| --- | ---: |"])
        for cat, cnt in cat_counts.most_common():
            lines.append(f"| `{cat}` | {cnt} |")
        lines.append("")
    else:
        lines.extend(["No failure categories triggered.", ""])

    if held_out_summary is not None:
        lines.extend(
            [
                "## Held-Out Sample Parity Check",
                "",
                f"- **Allocation set exact matches:** {held_out_summary['exact_alloc_matches']} / {held_out_summary['total']}",
                f"- **Unallocated budget exact matches:** {held_out_summary['exact_unalloc_matches']} / {held_out_summary['total']}",
                "",
            ]
        )

    lines.extend(
        [
            "## Per-Case Verdicts",
            "",
            "| `case_id` | Verdict | Evidence | Reasoning | Decision | Reason / Relevant Steps |",
            "| --- | --- | :---: | :---: | :---: | --- |",
        ]
    )
    for r in results:
        verdict = "PASS" if r.passed else "FAIL"
        ev_s = "PASS" if r.evidence_ok else "FAIL"
        rs_s = "PASS" if r.reasoning_ok else "FAIL"
        dc_s = "PASS" if r.decision_ok else "FAIL"
        notes: list[str] = []
        if r.failures:
            notes.append("; ".join(f"[{cat}] {msg}" for cat, msg in r.failures))
        if r.judge_summary:
            notes.append(f"Judge: {r.judge_summary}")
        if r.relevant_steps:
            notes.append("; ".join(r.relevant_steps))
        detail = " | ".join(notes).replace("\n", " ").replace("|", "/")
        lines.append(f"| `{r.case_id}` | **{verdict}** | {ev_s} | {rs_s} | {dc_s} | {detail} |")
    lines.append("")
    return "\n".join(lines)
