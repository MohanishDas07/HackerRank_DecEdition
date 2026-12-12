"""LLM-driven campaign planning agent with multimodal vision tools and deterministic verification."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from orchestrate.calculator import (
    compute_primary_metric,
    compute_secondary_metric,
    compute_test_feasibility,
    compute_unresolved_cohort_bounds,
    project_fixed_block_outcomes,
    project_full_reservation_net_value,
    stress_test_secondary_rate,
    verify_allocations_constraints,
)
from orchestrate.config import RuntimeConfig
from orchestrate.db import EvidenceStore
from orchestrate.llm import CachedLLMClient
from orchestrate.media import MediaInspector
from orchestrate.prompts import (
    AGENT_SYSTEM_PROMPT,
    VISION_INSPECTOR_SYSTEM_PROMPT,
    format_case_evidence_prompt,
)
from orchestrate.schemas import CasePlan


TOOL_SPEC_TEXT = """
You may respond with EITHER:
1) A tool call:
   {"action": "call_tool", "tool_name": "<tool>", "arguments": {...}}
   Available tools:
   - inspect_creative_media(ad_id: str, inspection_focus: str, top_crop_pct: float | null = null, segment_windows_ms: list[list[int]] | null = null)
   - compute_projection(mode: "fixed_block" | "reservation_net_value", budget_or_price_usd: float, hist_spend_usd: float, hist_outcomes: int, signed_unit_contribution_usd: float | null = null, per_order_incentive_usd: float = 0.0)
   - compute_sensitivity_or_bounds(mode: "stress_test" | "unresolved_bounds", numerator: int, denominator: int, operator: "<=" | ">=", limit_pct: float, delta_numerator: int = 0, delta_denominator: int = 0, total_cohort: int | null = null)
   - compute_test_feasibility(media_per_arm_usd: float, arms_count: int = 2, setup_fee_usd: float = 0.0, proposed_rollout_spend_usd: float = 0.0, start_date: str | null = null, required_per_arm: int | null = null, available_total_per_arm: int | null = null, daily_capacity_per_arm: int | null = null, review_days: int | null = null, result_deadline: str | null = null)
   - verify_candidate_plan(plan: object)
2) Or your final verified response:
   {"action": "final_plan", "plan": { ...exact CasePlan fields... }}
"""


class CampaignPlannerAgent:
    """Orchestrates evidence retrieval, deterministic precomputation, multimodal LLM reasoning, and verification."""

    def __init__(
        self,
        config: RuntimeConfig,
        store: EvidenceStore,
        llm_client: CachedLLMClient,
        media_inspector: MediaInspector | None = None,
        max_turns: int = 8,
        max_repairs: int = 2,
    ) -> None:
        self.config = config
        self.store = store
        self.llm = llm_client
        self.media = media_inspector or MediaInspector(config.dataset_dir)
        self.max_turns = max_turns
        self.max_repairs = max_repairs

    def precompute_delivery_metrics(self, bundle: dict[str, Any]) -> list[dict[str, Any]]:
        """Deterministically compute primary and secondary values for each visible delivery snapshot <= as_of."""
        req = bundle["request"]
        client_scope_ids = {s["scope_id"] for s in bundle["scopes"]}
        outcomes_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for o in bundle["outcome_reports"]:
            if o.get("stage") == "outcome" and o.get("event") == req["success_event"]:
                outcomes_by_del[o["delivery_id"]].append(o)

        sec_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in bundle["secondary_reports"]:
            sec_by_del[s["delivery_id"]].append(s)

        precomputed: list[dict[str, Any]] = []
        for d in bundle["deliveries"]:
            did = d["delivery_id"]
            spend = float(d["spend_usd"])
            out_snaps = outcomes_by_del.get(did, [])
            sec_snaps = sec_by_del.get(did, [])

            primary_snaps = []
            for o in out_snaps:
                pm = compute_primary_metric(
                    objective=req["objective"],
                    spend_usd=spend,
                    qualifying_outcomes=o.get("count"),
                    unit_value_usd=req.get("outcome_value_usd"),
                    incentive_cost_usd=req.get("incentive_cost_usd") or 0.0,
                    outcome_status="pending" if o.get("count") is None and o.get("settles_on") else "unavailable",
                )
                primary_snaps.append(
                    {
                        "report_id": o["report_id"],
                        "reported_on": o["reported_on"],
                        "settles_on": o.get("settles_on"),
                        "measurement_definition": o.get("measurement_definition"),
                        "qualifying_outcomes": o.get("count"),
                        "computed_primary": pm.__dict__,
                    }
                )

            secondary_snaps = []
            for s in sec_snaps:
                sm = compute_secondary_metric(
                    metric_name=s["metric"],
                    operator=req["secondary_operator"],
                    limit_pct=float(req["secondary_limit_pct"]),
                    numerator=s.get("numerator"),
                    denominator=s.get("denominator"),
                )
                secondary_snaps.append(
                    {
                        "report_id": s["report_id"],
                        "metric": s["metric"],
                        "matches_request_secondary_metric": s["metric"] == req["secondary_metric"],
                        "reported_on": s["reported_on"],
                        "settles_on": s.get("settles_on"),
                        "window_days": s.get("window_days"),
                        "computed_secondary": sm.__dict__,
                    }
                )

            precomputed.append(
                {
                    "delivery_id": did,
                    "scope_id": d["scope_id"],
                    "is_external_or_peer_scope": d["scope_id"] not in client_scope_ids,
                    "ad_id": d["ad_id"],
                    "delivery_date": d["delivery_date"],
                    "spend_usd": spend,
                    "outcome_snapshots": primary_snaps,
                    "secondary_snapshots": secondary_snaps,
                }
            )
        return precomputed

    def solve_case(self, request_row: dict[str, Any], save_trace: bool = True) -> CasePlan:
        """Run the full LLM + tool + verification loop for one marketing request."""
        case_id = request_row["case_id"]
        bundle = self.store.get_case_evidence(request_row)
        precomputed = self.precompute_delivery_metrics(bundle)

        scopes_by_id = {s["scope_id"]: s for s in bundle["scopes"]}
        active_ad_caps = _extract_active_ad_caps(bundle["ad_limits"])
        ads_by_id = {a["ad_id"]: a for a in bundle["ads"]}

        system_prompt = AGENT_SYSTEM_PROMPT + "\n" + TOOL_SPEC_TEXT
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": format_case_evidence_prompt(bundle, precomputed)}
        ]

        tool_trace: list[dict[str, Any]] = []
        last_errors: list[str] = []
        repair_count = 0

        for turn in range(1, self.max_turns + self.max_repairs + 1):
            res = self.llm.generate_json(
                model=self.config.model,
                role="planner",
                system_prompt=system_prompt,
                messages=messages,
            )
            payload = res.parsed_json or {}
            messages.append({"role": "assistant", "content": res.text})

            action = payload.get("action")
            # Support direct plan dicts cleanly if a model omits the wrapper action key.
            if action is None and "allocations" in payload and "rationale" in payload:
                action = "final_plan"
                plan_raw = payload
            else:
                plan_raw = payload.get("plan") if action == "final_plan" else None

            if action == "call_tool":
                tool_name = str(payload.get("tool_name", ""))
                args = payload.get("arguments") or {}
                tool_out = self._dispatch_tool(
                    tool_name=tool_name,
                    args=args,
                    request_row=request_row,
                    ads_by_id=ads_by_id,
                    scopes_by_id=scopes_by_id,
                    active_ad_caps=active_ad_caps,
                    bundle=bundle,
                )
                tool_trace.append(
                    {
                        "turn": turn,
                        "tool_name": tool_name,
                        "arguments": args,
                        "result": tool_out,
                    }
                )
                messages.append(
                    {
                        "role": "user",
                        "content": f"Tool `{tool_name}` result:\n" + json.dumps(tool_out, ensure_ascii=False),
                    }
                )
                continue

            if action == "final_plan" and isinstance(plan_raw, dict):
                plan_obj, errs = self._validate_and_reconcile_plan(
                    case_id=case_id,
                    budget_usd=float(request_row["budget_usd"]),
                    plan_raw=plan_raw,
                    scopes_by_id=scopes_by_id,
                    active_ad_caps=active_ad_caps,
                    bundle=bundle,
                )
                if plan_obj is not None and not errs:
                    if save_trace:
                        self._write_trace(case_id, request_row, bundle, tool_trace, plan_obj, errors=[])
                    return plan_obj

                last_errors = errs
                repair_count += 1
                if repair_count > self.max_repairs:
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Verification rejected the candidate plan with these exact errors. "
                            "Fix them and return `{\"action\": \"final_plan\", \"plan\": ...}`:\n"
                            + json.dumps(errs, ensure_ascii=False)
                        ),
                    }
                )
                continue

            last_errors = [f"Unrecognized or malformed model action on turn {turn}: {res.text[:250]}"]
            repair_count += 1
            if repair_count > self.max_repairs:
                break
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Respond strictly with valid JSON matching `{\"action\": \"call_tool\", ...}` "
                        "or `{\"action\": \"final_plan\", \"plan\": ...}`."
                    ),
                }
            )

        if save_trace:
            self._write_trace(case_id, request_row, bundle, tool_trace, None, errors=last_errors)
        raise ValueError(f"Agent failed to produce a valid CasePlan for {case_id}: {last_errors}")

    def _dispatch_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        request_row: dict[str, Any],
        ads_by_id: dict[str, dict[str, Any]],
        scopes_by_id: dict[str, dict[str, Any]],
        active_ad_caps: dict[tuple[str, str], float],
        bundle: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            if tool_name == "inspect_creative_media":
                return self._tool_inspect_media(args, ads_by_id, bundle)
            if tool_name == "compute_projection":
                mode = args.get("mode")
                if mode == "fixed_block":
                    out = project_fixed_block_outcomes(
                        quoted_budget_usd=float(args["budget_or_price_usd"]),
                        hist_spend_usd=float(args["hist_spend_usd"]),
                        hist_outcomes=int(args["hist_outcomes"]),
                    )
                    return {"projected_outcomes": out}
                if mode == "reservation_net_value":
                    return project_full_reservation_net_value(
                        reservation_price_usd=float(args["budget_or_price_usd"]),
                        hist_spend_usd=float(args["hist_spend_usd"]),
                        hist_outcomes=int(args["hist_outcomes"]),
                        signed_unit_contribution_usd=float(args["signed_unit_contribution_usd"]),
                        per_order_incentive_usd=float(args.get("per_order_incentive_usd", 0.0) or 0.0),
                    )
                return {"error": f"Unknown projection mode: {mode}"}

            if tool_name == "compute_sensitivity_or_bounds":
                mode = args.get("mode")
                if mode == "stress_test":
                    return stress_test_secondary_rate(
                        numerator=int(args["numerator"]),
                        denominator=int(args["denominator"]),
                        delta_numerator=int(args.get("delta_numerator", 0)),
                        delta_denominator=int(args.get("delta_denominator", 0)),
                        operator=str(args["operator"]),
                        limit_pct=float(args["limit_pct"]),
                    )
                if mode == "unresolved_bounds":
                    return compute_unresolved_cohort_bounds(
                        adjudicated_failures=int(args["numerator"]),
                        adjudicated_count=int(args["denominator"]),
                        total_cohort=int(args["total_cohort"]),
                        operator=str(args["operator"]),
                        limit_pct=float(args["limit_pct"]),
                    )
                return {"error": f"Unknown sensitivity mode: {mode}"}

            if tool_name == "compute_test_feasibility":
                rollout_spend = float(args.get("proposed_rollout_spend_usd", 0.0) or 0.0)
                avail = float(request_row["budget_usd"]) - rollout_spend
                return compute_test_feasibility(
                    media_per_arm_usd=float(args["media_per_arm_usd"]),
                    arms_count=int(args.get("arms_count", 2)),
                    setup_fee_usd=float(args.get("setup_fee_usd", 0.0) or 0.0),
                    available_for_test_usd=avail,
                    start_date=args.get("start_date"),
                    required_per_arm=args.get("required_per_arm"),
                    available_total_per_arm=args.get("available_total_per_arm"),
                    daily_capacity_per_arm=args.get("daily_capacity_per_arm"),
                    review_days=args.get("review_days"),
                    result_deadline=args.get("result_deadline"),
                )

            if tool_name == "verify_candidate_plan":
                plan_raw = args.get("plan") or {}
                _, errs = self._validate_and_reconcile_plan(
                    case_id=request_row["case_id"],
                    budget_usd=float(request_row["budget_usd"]),
                    plan_raw=plan_raw,
                    scopes_by_id=scopes_by_id,
                    active_ad_caps=active_ad_caps,
                    bundle=bundle,
                )
                return {"ok": len(errs) == 0, "errors": errs}

            return {"error": f"Unknown tool_name: {tool_name}"}
        except Exception as exc:
            return {"error": f"Tool `{tool_name}` failed: {exc}"}

    def _tool_inspect_media(
        self,
        args: dict[str, Any],
        ads_by_id: dict[str, dict[str, Any]],
        bundle: dict[str, Any],
    ) -> dict[str, Any]:
        ad_id = str(args.get("ad_id", ""))
        ad = ads_by_id.get(ad_id)
        if ad is None:
            return {"error": f"Unknown ad_id `{ad_id}` for this campaign/case."}

        seg_windows = args.get("segment_windows_ms")
        parsed_windows: list[tuple[int, int]] | None = None
        if seg_windows:
            parsed_windows = [(int(w[0]), int(w[1])) for w in seg_windows if isinstance(w, (list, tuple)) and len(w) == 2]
        else:
            # Automatically include known video segment boundaries for deliveries using this ad.
            del_ids = {d["delivery_id"] for d in bundle["deliveries"] if d["ad_id"] == ad_id}
            auto_wins = [
                (int(s["segment_start_ms"]), int(s["segment_end_ms"]))
                for s in bundle["video_segment_metrics"]
                if s["delivery_id"] in del_ids
            ]
            if auto_wins:
                parsed_windows = sorted(set(auto_wins))

        top_crop_pct = float(args["top_crop_pct"]) if args.get("top_crop_pct") is not None else None
        payload = self.media.inspect_ad_media(
            ad_id=ad_id,
            raw_media_path=ad.get("media_path"),
            segment_windows_ms=parsed_windows,
            top_crop_pct=top_crop_pct,
        )
        if payload.media_type == "none":
            return {
                "ad_id": ad_id,
                "media_type": "none",
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "note": "Text-only ad; no attached image or video.",
            }
        if payload.media_type in {"missing", "error"}:
            return {
                "ad_id": ad_id,
                "media_type": payload.media_type,
                "warnings": payload.warnings,
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
            }

        focus = str(args.get("inspection_focus") or "Describe visible product, text, layout, and placement compliance cues.")
        vision_prompt = json.dumps(
            {
                "ad_id": ad_id,
                "brand": ad.get("brand"),
                "ad_source": ad.get("ad_source"),
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_type": payload.media_type,
                "media_metadata": payload.metadata,
                "inspection_focus": focus,
            },
            ensure_ascii=False,
        )
        vis_res = self.llm.generate_json(
            model=self.config.vision_model,
            role="vision",
            system_prompt=VISION_INSPECTOR_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": vision_prompt}],
            visuals=payload.visuals,
        )
        return {
            "ad_id": ad_id,
            "media_type": payload.media_type,
            "source_paths": payload.source_paths,
            "media_metadata": payload.metadata,
            "warnings": payload.warnings,
            "vision_analysis": vis_res.parsed_json or {"raw_text": vis_res.text},
        }

    def _validate_and_reconcile_plan(
        self,
        case_id: str,
        budget_usd: float,
        plan_raw: dict[str, Any],
        scopes_by_id: dict[str, dict[str, Any]],
        active_ad_caps: dict[tuple[str, str], float],
        bundle: dict[str, Any],
    ) -> tuple[CasePlan | None, list[str]]:
        allocs = plan_raw.get("allocations", [])
        verdict = verify_allocations_constraints(
            budget_usd=budget_usd,
            allocations=allocs,
            scopes_by_id=scopes_by_id,
            active_ad_caps=active_ad_caps,
        )
        errors = list(verdict.errors)

        candidate = {
            "case_id": case_id,
            "allocations": allocs,
            "unallocated_budget_usd": verdict.unallocated_budget_usd,
            "decision_metrics": plan_raw.get("decision_metrics", []),
            "creative_recommendations": plan_raw.get("creative_recommendations", []),
            "comparisons": plan_raw.get("comparisons", []),
            "evidence_refs": plan_raw.get("evidence_refs", []),
            "rationale": plan_raw.get("rationale", ""),
        }
        try:
            plan_obj = CasePlan.model_validate(candidate)
        except Exception as exc:
            return None, errors + [f"Schema validation error: {exc}"]

        valid_sources = _collect_valid_source_ids(bundle)
        valid_ads = {a["ad_id"] for a in bundle["ads"]}
        valid_comps = {ab["comparison_id"] for ab in bundle["ab_tests"]}

        for ref in plan_obj.evidence_refs:
            if ref.source_id not in valid_sources:
                errors.append(f"Hallucinated or post-cutoff evidence source_id '{ref.source_id}'.")

        for cmp_item in plan_obj.comparisons:
            if cmp_item.status == "analyzed" and cmp_item.comparison_id not in valid_comps:
                errors.append(f"Analyzed comparison cites unknown or post-cutoff comparison_id '{cmp_item.comparison_id}'.")
            if cmp_item.status == "proposed" and cmp_item.comparison_id is not None:
                errors.append("Proposed comparison must have comparison_id = null.")

        for cr in plan_obj.creative_recommendations:
            if cr.ad_variant_id is not None and cr.ad_variant_id not in valid_ads:
                errors.append(f"Creative recommendation references unknown ad_variant_id '{cr.ad_variant_id}'.")
            if cr.source_id is not None and cr.source_id not in valid_sources:
                errors.append(f"Creative recommendation cites unknown/post-cutoff source_id '{cr.source_id}'.")

        metrics_by_pair: dict[tuple[str, str], list] = defaultdict(list)
        for dm in plan_obj.decision_metrics:
            metrics_by_pair[(dm.ad_variant_id, dm.scope.scope_id)].append(dm)
            sec = dm.secondary
            if sec.value is not None and sec.meets_limit is not None:
                expected_pass = (sec.value <= sec.limit) if sec.operator == "<=" else (sec.value >= sec.limit)
                if sec.meets_limit != expected_pass and abs(sec.value - sec.limit) > 0.015:
                    errors.append(
                        f"Secondary meets_limit={sec.meets_limit} contradicts value={sec.value} {sec.operator} {sec.limit} for ({dm.ad_variant_id}, {dm.scope.scope_id})."
                    )

        for al in plan_obj.allocations:
            pair_metrics = metrics_by_pair.get((al.ad_variant_id, al.scope.scope_id), [])
            if any(m.secondary.meets_limit is False for m in pair_metrics):
                errors.append(f"Allocated ({al.ad_variant_id}, {al.scope.scope_id}) despite failing secondary guardrail.")

        if errors:
            return None, errors
        return plan_obj, []

    def _write_trace(
        self,
        case_id: str,
        request_row: dict[str, Any],
        bundle: dict[str, Any],
        tool_trace: list[dict[str, Any]],
        plan_obj: CasePlan | None,
        errors: list[str],
    ) -> None:
        self.config.traces_dir.mkdir(parents=True, exist_ok=True)
        trace_path = self.config.traces_dir / f"{case_id}.json"
        trace_payload = {
            "case_id": case_id,
            "campaign_id": request_row["campaign_id"],
            "as_of": request_row["as_of"],
            "decision_deadline": request_row["decision_deadline"],
            "retrieved_scope_ids": [s["scope_id"] for s in bundle["scopes"]],
            "retrieved_delivery_ids": [d["delivery_id"] for d in bundle["deliveries"]],
            "tool_calls": tool_trace,
            "validation_errors": errors,
            "final_plan": plan_obj.model_dump() if plan_obj else None,
        }
        trace_path.write_text(json.dumps(trace_payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _collect_valid_source_ids(bundle: dict[str, Any]) -> set[str]:
    """Collect every valid <= as_of source identifier in the case bundle."""
    ids: set[str] = {bundle["request"]["case_id"], bundle["request"]["campaign_id"]}
    for s in bundle["scopes"] + bundle.get("external_scopes", []):
        ids.add(s["scope_id"])
    for d in bundle["deliveries"]:
        ids.add(d["delivery_id"])
    for o in bundle["outcome_reports"]:
        ids.add(o["report_id"])
    for s in bundle["secondary_reports"]:
        ids.add(s["report_id"])
    for lim in bundle["ad_limits"]:
        ids.add(lim["limit_id"])
    for ab in bundle["ab_tests"]:
        ids.add(ab["comparison_id"])
    for seg in bundle["video_segment_metrics"]:
        ids.add(seg["segment_report_id"])
    for ad in bundle["ads"]:
        ids.add(ad["ad_id"])
    return ids


def _extract_active_ad_caps(ad_limits: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    """Resolve active (effective_on <= as_of) per-(scope, ad) cap keeping latest effective date."""
    caps: dict[tuple[str, str], float] = {}
    for lim in ad_limits:
        if lim.get("is_effective_at_cutoff") and lim.get("max_spend_usd") is not None:
            caps[(lim["scope_id"], lim["ad_id"])] = float(lim["max_spend_usd"])
    return caps
