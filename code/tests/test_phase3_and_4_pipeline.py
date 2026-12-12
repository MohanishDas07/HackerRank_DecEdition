"""Tests for Phase 3 LLM+Vision agent loop, caching, repair, and Phase 4 evaluator checks."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from evaluation.checks import evaluate_single_case, render_evaluation_report
from orchestrate.agent import CampaignPlannerAgent
from orchestrate.config import RuntimeConfig, resolve_project_paths
from orchestrate.db import EvidenceStore
from orchestrate.llm import CachedLLMClient, UsageTracker
from orchestrate.media import ExtractedVisual


def test_agent_multiturn_vision_and_repair_flow(tmp_path: Path) -> None:
    _, _, ds, _, _ = resolve_project_paths()
    cfg = RuntimeConfig.from_env(
        dataset_dir=ds,
        requests_csv=ds / "sample_marketing_requests.csv",
        output_path=tmp_path / "output.csv",
        cache_dir=tmp_path / "cache",
        provider="mock",
        model="mock-deterministic",
        vision_model="mock-deterministic",
    )
    # Redirect traces into tmp_path for unit test isolation
    cfg = RuntimeConfig(**{**cfg.__dict__, "traces_dir": tmp_path / "traces"})

    turn_counter = {"planner": 0, "vision": 0}

    def mock_handler(_sys_prompt: str, _messages: list, visuals: list[ExtractedVisual], role: str) -> str:
        if role == "vision":
            turn_counter["vision"] += 1
            return json.dumps(
                {
                    "summary": f"Observed {len(visuals)} frames cleanly.",
                    "observed_elements": ["phone ordering screen"],
                    "visible_text": ["Order ahead in the app"],
                    "compliance_findings": [],
                    "suggested_creative_details": [{"element": "video opening", "reference": "00:03-00:04", "detail": "Order ahead shot"}],
                }
            )

        turn_counter["planner"] += 1
        call_no = turn_counter["planner"]
        if call_no == 1:
            return json.dumps(
                {
                    "action": "call_tool",
                    "tool_name": "inspect_creative_media",
                    "arguments": {"ad_id": "ad_13", "inspection_focus": "Find pickup-time / order-ahead segment."},
                }
            )
        if call_no == 2:
            # Deliberately submit an over-cap allocation to test deterministic verifier rejection & repair!
            return json.dumps(
                {
                    "action": "final_plan",
                    "plan": {
                        "allocations": [{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 999}],
                        "decision_metrics": [],
                        "creative_recommendations": [],
                        "comparisons": [],
                        "evidence_refs": [{"source_id": "case_01", "detail": "Budget $180"}],
                        "rationale": "Invalid over-cap candidate for repair test.",
                    },
                }
            )
        # Repaired valid plan on turn 3
        return json.dumps(
            {
                "action": "final_plan",
                "plan": {
                    "allocations": [
                        {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55},
                        {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
                    ],
                    "decision_metrics": [
                        {
                            "ad_variant_id": "ad_12",
                            "scope": {"scope_id": "scope_110"},
                            "spend_usd": 72.0,
                            "qualifying_outcomes": 8,
                            "primary": {"name": "cost_per_outcome", "value": 9.0, "unit": "USD", "status": "confirmed"},
                            "secondary": {
                                "name": "seven_day_uninstall_rate",
                                "value": 4.0,
                                "unit": "percent",
                                "status": "confirmed",
                                "operator": "<=",
                                "limit": 10.0,
                                "meets_limit": True,
                                "numerator": 1,
                                "denominator": 25,
                            },
                        },
                        {
                            "ad_variant_id": "ad_13",
                            "scope": {"scope_id": "scope_29"},
                            "spend_usd": 90.0,
                            "qualifying_outcomes": 15,
                            "primary": {"name": "cost_per_outcome", "value": 6.0, "unit": "USD", "status": "confirmed"},
                            "secondary": {
                                "name": "seven_day_uninstall_rate",
                                "value": 3.33,
                                "unit": "percent",
                                "status": "confirmed",
                                "operator": "<=",
                                "limit": 10.0,
                                "meets_limit": True,
                                "numerator": 1,
                                "denominator": 30,
                            },
                        },
                    ],
                    "creative_recommendations": [
                        {
                            "ad_variant_id": "ad_13",
                            "element": "video opening",
                            "reference": "00:03-00:04",
                            "proposed_change": "Open with order-ahead phone shot.",
                            "source_id": "video-segment_02",
                        }
                    ],
                    "comparisons": [
                        {
                            "status": "analyzed",
                            "comparison_id": "ab-test_01",
                            "arms": ["arm_01", "arm_02"],
                            "varied": ["video vs text"],
                            "held_fixed": ["copy", "CTA", "offer", "audience", "placement", "spend"],
                            "finding": "Boston text passed at 4% uninstalls ($9/order); video failed 10% limit at 12%.",
                        }
                    ],
                    "evidence_refs": [
                        {"source_id": "case_01", "detail": "$180 budget, 10% max uninstalls."},
                        {"source_id": "ab-test_01", "detail": "Boston video vs text comparison."},
                    ],
                    "rationale": "Fund Boston text up to $55 cap and Seattle video up to $110 cap, leaving $15 unallocated.",
                },
            }
        )

    tracker = UsageTracker()
    client = CachedLLMClient(
        provider="mock",
        cache_dir=cfg.cache_dir,
        usage_tracker=tracker,
        mock_handler=mock_handler,
    )
    with EvidenceStore(ds) as store:
        reqs = store.load_requests(ds / "sample_marketing_requests.csv")
        req_01 = next(r for r in reqs if r["case_id"] == "case_01")
        agent = CampaignPlannerAgent(config=cfg, store=store, llm_client=client)
        plan = agent.solve_case(req_01, save_trace=True)

        assert turn_counter["vision"] == 1
        assert turn_counter["planner"] == 3
        assert plan.unallocated_budget_usd == 15
        assert (cfg.traces_dir / "case_01.json").is_file()

        # Verify evaluator passes on valid output + trace, and fails honestly on injected flaws
        trace_data = json.loads((cfg.traces_dir / "case_01.json").read_text(encoding="utf-8"))
        csv_row = {k: str(v) for k, v in plan.to_csv_row().items()}

        ok_res = evaluate_single_case(req_01, csv_row, trace_data, store)
        assert ok_res.passed

        bad_row = dict(csv_row)
        bad_row["unallocated_budget_usd"] = "99"
        bad_row["evidence_refs_json"] = json.dumps([{"source_id": "outcome-report_999999", "detail": "Fake"}])
        bad_res = evaluate_single_case(req_01, bad_row, trace_data, store)
        assert not bad_res.passed
        assert not bad_res.evidence_ok
        assert not bad_res.decision_ok
        cats = {c for c, _ in bad_res.failures}
        assert "hallucinated_source_id" in cats
        assert "budget_reconciliation_mismatch" in cats


def test_cache_key_uniqueness_and_disk_hit(tmp_path: Path) -> None:
    tracker = UsageTracker()
    calls = {"n": 0}

    def fake_live(model: str, sys_p: str, msgs: list, vis: list) -> tuple[str, int, int]:
        calls["n"] += 1
        return '{"ok": true}', 100, 20

    client = CachedLLMClient(provider="gemini", cache_dir=tmp_path, usage_tracker=tracker)
    client._call_live_provider = fake_live  # type: ignore[method-assign]

    v1 = ExtractedVisual(label="f1", mime_type="image/jpeg", image_bytes=b"abc", width=10, height=10)
    v2 = ExtractedVisual(label="f1", mime_type="image/jpeg", image_bytes=b"xyz", width=10, height=10)

    r1 = client.generate_json("gemini-2.5-flash", "vision", "sys", [{"role": "user", "content": "hi"}], visuals=[v1])
    r2 = client.generate_json("gemini-2.5-flash", "vision", "sys", [{"role": "user", "content": "hi"}], visuals=[v1])
    r3 = client.generate_json("gemini-2.5-flash", "vision", "sys", [{"role": "user", "content": "hi"}], visuals=[v2])

    assert calls["n"] == 2
    assert r1.cached is False and r2.cached is True and r3.cached is False
    summary = tracker.summarize(request_count=1)
    assert summary["totals"]["live_calls"] == 2
    assert summary["totals"]["cache_hits"] == 1


def test_deterministic_evaluator_passes_all_37_held_out_samples(tmp_path: Path) -> None:
    _, _, ds, _, _ = resolve_project_paths()
    with EvidenceStore(ds) as store:
        samples = store.load_requests(ds / "sample_marketing_requests.csv")
        with open(ds / "sample_output.csv", "r", encoding="utf-8", newline="") as fh:
            out_rows = {r["case_id"]: r for r in csv.DictReader(fh)}

        results = [
            evaluate_single_case(
                request_row=req,
                output_row=out_rows.get(req["case_id"]),
                trace_data=None,
                store=store,
                judge_client=None,
                require_trace=False,
            )
            for req in samples
        ]
        failed = [r for r in results if not r.passed]
        assert failed == [], f"Unexpected failures on held-out sample_output.csv: {[(f.case_id, f.failures) for f in failed]}"

        md = render_evaluation_report(results)
        (tmp_path / "evaluation.md").write_text(md, encoding="utf-8", newline="\n")
        assert "Passed:** 37 (100.0%)" in md
