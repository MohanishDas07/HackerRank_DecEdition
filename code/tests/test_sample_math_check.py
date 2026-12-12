"""Held-out check validating Phase 2 retrieval, math, and constraints against sample_output.csv."""

from __future__ import annotations

import csv
import json
from collections import defaultdict

from orchestrate.calculator import (
    compute_primary_metric,
    compute_secondary_metric,
    verify_allocations_constraints,
)
from orchestrate.config import resolve_project_paths
from orchestrate.db import EvidenceStore


def test_sample_outputs_reconcile_with_db_and_calculator() -> None:
    _, _, ds, _, _ = resolve_project_paths()
    store = EvidenceStore(ds)
    samples = {r["case_id"]: r for r in store.load_requests(ds / "sample_marketing_requests.csv")}

    with open(ds / "sample_output.csv", "r", encoding="utf-8", newline="") as fh:
        expected_rows = list(csv.DictReader(fh))
    assert len(expected_rows) == 37

    for exp in expected_rows:
        cid = exp["case_id"]
        req = samples[cid]
        bundle = store.get_case_evidence(req)
        scopes_by_id = {s["scope_id"]: s for s in bundle["scopes"]}

        # Active ad_limits caps at <= as_of (latest effective_on <= as_of per (scope_id, ad_id))
        active_ad_caps: dict[tuple[str, str], float] = {}
        for lim in bundle["ad_limits"]:
            if lim["is_effective_at_cutoff"] and lim["max_spend_usd"] is not None:
                active_ad_caps[(lim["scope_id"], lim["ad_id"])] = float(lim["max_spend_usd"])

        allocs = json.loads(exp["allocations_json"])
        verdict = verify_allocations_constraints(
            budget_usd=req["budget_usd"],
            allocations=allocs,
            scopes_by_id=scopes_by_id,
            active_ad_caps=active_ad_caps,
        )
        assert verdict.ok, f"{cid} allocation constraint failure: {verdict.errors}"
        assert abs(verdict.unallocated_budget_usd - float(exp["unallocated_budget_usd"])) < 1e-6, cid

        # Verify every decision metric in sample_output matches our deterministic math formulas
        dels_by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for d in bundle["deliveries"]:
            dels_by_pair[(d["ad_id"], d["scope_id"])].append(d)

        outs_by_del: dict[str, list[dict]] = defaultdict(list)
        for o in bundle["outcome_reports"]:
            if o["event"] == req["success_event"] and o["stage"] == "outcome":
                outs_by_del[o["delivery_id"]].append(o)

        secs_by_del: dict[str, list[dict]] = defaultdict(list)
        for s in bundle["secondary_reports"]:
            if s["metric"] == req["secondary_metric"]:
                secs_by_del[s["delivery_id"]].append(s)

        for dm in json.loads(exp["decision_metrics_json"]):
            aid = dm["ad_variant_id"]
            sid = dm["scope"]["scope_id"]
            matching_dels = dels_by_pair.get((aid, sid), [])
            assert matching_dels, f"{cid}: missing delivery for {(aid, sid)}"

            # If a single non-pooled delivery exists, verify exact primary & secondary computation
            if len(matching_dels) == 1:
                did = matching_dels[0]["delivery_id"]
                spend = float(matching_dels[0]["spend_usd"])
                latest_out = outs_by_del[did][-1] if outs_by_del[did] else None
                q_out = latest_out["count"] if latest_out else None

                p_calc = compute_primary_metric(
                    objective=req["objective"],
                    spend_usd=spend,
                    qualifying_outcomes=q_out,
                    unit_value_usd=req["outcome_value_usd"],
                    incentive_cost_usd=req["incentive_cost_usd"] or 0.0,
                )
                assert p_calc.status == dm["primary"]["status"], f"{cid} {(aid, sid)} primary status mismatch"
                if dm["primary"]["value"] is not None:
                    assert abs(p_calc.value - float(dm["primary"]["value"])) <= 0.02, f"{cid} {(aid, sid)} {p_calc.value} != {dm['primary']['value']}"

                latest_sec = secs_by_del[did][-1] if secs_by_del[did] else None
                if latest_sec:
                    s_calc = compute_secondary_metric(
                        metric_name=req["secondary_metric"],
                        operator=req["secondary_operator"],
                        limit_pct=req["secondary_limit_pct"],
                        numerator=latest_sec["numerator"],
                        denominator=latest_sec["denominator"],
                    )
                    assert s_calc.status == dm["secondary"]["status"], f"{cid} {(aid, sid)} sec status mismatch"
                    assert s_calc.meets_limit == dm["secondary"]["meets_limit"], f"{cid} {(aid, sid)} meets_limit mismatch"
                    if dm["secondary"]["value"] is not None:
                        assert abs(s_calc.value - float(dm["secondary"]["value"])) <= 0.02, f"{cid} {(aid, sid)} sec val mismatch"
