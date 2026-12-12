"""Unit and integration tests for Phase 2 retrieval, media extraction, math, and schema rules."""

from __future__ import annotations

from pathlib import Path

import pytest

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
from orchestrate.config import RuntimeConfig, resolve_project_paths
from orchestrate.db import EvidenceStore
from orchestrate.media import MediaInspector
from orchestrate.schemas import (
    AllocationItem,
    CasePlan,
    ComparisonItem,
    CreativeRecommendationItem,
    DecisionMetricItem,
    EvidenceRefItem,
    PrimaryMetricEntry,
    ScopeRef,
    SecondaryMetricEntry,
    validate_output_csv_file,
    write_output_csv,
)


def _dataset_dir() -> Path:
    _, _, ds, _, _ = resolve_project_paths()
    return ds


def test_runtime_config_resolves_dataset() -> None:
    cfg = RuntimeConfig.from_env()
    assert cfg.dataset_dir.is_dir()
    assert cfg.requests_csv.is_file()


def test_strict_as_of_cutoff_across_all_requests() -> None:
    ds = _dataset_dir()
    with EvidenceStore(ds) as store:
        all_rows = store.load_requests(ds / "sample_marketing_requests.csv") + store.load_requests(ds / "marketing_requests.csv")
        assert len(all_rows) == 537

        for req in all_rows:
            as_of = req["as_of"]
            bundle = store.get_case_evidence(req)
            assert bundle["campaign_brief"]["campaign_id"] == req["campaign_id"]
            assert len(bundle["scopes"]) > 0
            for d in bundle["deliveries"]:
                assert d["delivery_date"] <= as_of
            for o in bundle["outcome_reports"]:
                assert o["reported_on"] <= as_of
            for s in bundle["secondary_reports"]:
                assert s["reported_on"] <= as_of
            for lim in bundle["ad_limits"]:
                assert lim["reported_on"] <= as_of
                assert lim["is_effective_at_cutoff"] == (lim["effective_on"] <= as_of)
            for ab in bundle["ab_tests"]:
                assert ab["reported_on"] <= as_of
            for seg in bundle["video_segment_metrics"]:
                assert seg["reported_on"] <= as_of


def test_external_delivery_benchmark_and_multi_snapshot_outcomes() -> None:
    ds = _dataset_dir()
    with EvidenceStore(ds) as store:
        scored = {r["case_id"]: r for r in store.load_requests(ds / "marketing_requests.csv")}

        # case_46 asks about delivery_1963 which sits on scope_1081
        b46 = store.get_case_evidence(scored["case_46"])
        assert "delivery_1963" in {d["delivery_id"] for d in b46["deliveries"]}

        # case_164 as_of=2026-01-29 must hide 2026-01-30 reconciliation while surfacing 2026-01-26 signed + 2026-01-29 operational
        b164 = store.get_case_evidence(scored["case_164"], include_audit_future_ids=True)
        vis_out_ids = {o["report_id"] for o in b164["outcome_reports"]}
        assert "outcome-report_1879" in vis_out_ids
        assert "outcome-report_5212" in vis_out_ids
        assert "outcome-report_1882" not in vis_out_ids
        assert "outcome-report_1882" in b164["_audit_excluded_future_ids"]["outcome_reports"]


def test_media_inspector_handles_image_crop_carousel_video_and_missing() -> None:
    ds = _dataset_dir()
    inspector = MediaInspector(ds)

    # Single image with top 76% crop
    img_payload = inspector.inspect_ad_media(
        "ad_71",
        "media/amul/nashik-scooping-parlour-1931441694681199.jpg",
        top_crop_pct=76.0,
    )
    assert img_payload.media_type == "image"
    assert len(img_payload.visuals) == 2
    assert img_payload.metadata["top_crop_pct"] == 76.0

    # Multi-image carousel (8 images)
    car_payload = inspector.inspect_ad_media(
        "ad_36",
        "\n".join(
            f"media/dailyobjects/stack-leatherette-fit-and-finish-2566306807184176-0{i}.jpg"
            for i in range(1, 9)
        ),
    )
    assert car_payload.media_type == "carousel"
    assert len(car_payload.visuals) == 8

    # Video extraction with segment bounds via PyAV
    vid_payload = inspector.inspect_ad_media(
        "ad_13",
        "media/starbucks/scheduled-pickup-1094349916323568.mp4",
        segment_windows_ms=[(0, 3000), (3000, 4000), (4000, 7800)],
        max_video_frames=8,
    )
    assert vid_payload.media_type == "video"
    assert vid_payload.metadata["duration_sec"] > 9.0
    assert vid_payload.metadata["has_audio_stream"] is True
    assert len(vid_payload.visuals) >= 6

    # Text-only and unsafe/missing path resilience
    assert inspector.inspect_ad_media("ad_12", "").media_type == "none"
    assert inspector.inspect_ad_media("ad_bad", "../outside_secret.jpg").media_type == "missing"


def test_calculator_metrics_projections_bounds_and_constraints() -> None:
    p_cpo = compute_primary_metric("cost_per_outcome", 75.0, 19)
    assert p_cpo.value == 3.95 and p_cpo.status == "confirmed"

    p_zero = compute_primary_metric("cost_per_outcome", 60.0, 0)
    assert p_zero.value is None and p_zero.status == "unavailable"

    p_nv = compute_primary_metric("net_value", 52.0, 16, unit_value_usd=42.0)
    assert p_nv.value == 620.0

    s_exact = compute_secondary_metric("published_workflow_verification_rate", ">=", 94.0, 47, 50)
    assert s_exact.value == 94.0 and s_exact.meets_limit is True

    s_drop = stress_test_secondary_rate(47, 50, delta_numerator=-1, operator=">=", limit_pct=94.0)
    assert s_drop["rate_pct"] == 92.0 and s_drop["meets_limit"] is False

    bounds = compute_unresolved_cohort_bounds(
        adjudicated_failures=0, adjudicated_count=98, total_cohort=100, operator="<=", limit_pct=2.0
    )
    assert bounds["best_case_rate_pct"] == 0.0 and bounds["worst_case_rate_pct"] == 2.0
    assert bounds["worst_case_meets_limit"] is True

    assert project_fixed_block_outcomes(131.0, 66.0, 13) == 25
    res_nv = project_full_reservation_net_value(135.0, 50.0, 10, signed_unit_contribution_usd=7.0, per_order_incentive_usd=0.55)
    assert res_nv["projected_outcomes"] == 27
    assert res_nv["projected_net_value_usd"] == 39.15

    feas = compute_test_feasibility(
        media_per_arm_usd=22.0,
        arms_count=2,
        setup_fee_usd=6.0,
        available_for_test_usd=42.0,
        start_date="2026-01-28",
        required_per_arm=15,
        available_total_per_arm=34,
        daily_capacity_per_arm=18,
        review_days=2,
        result_deadline="2026-01-31",
    )
    assert feas["estimated_cost_usd"] == 50
    assert feas["fits_budget"] is False
    assert feas["earliest_result_date"] == "2026-01-31"
    assert feas["fits_deadline"] is True

    scopes = {
        "scope_a": {"scope_id": "scope_a", "eligible": 1, "max_spend_usd": 80.0},
        "scope_b": {"scope_id": "scope_b", "eligible": 0, "max_spend_usd": None},
    }
    bad = verify_allocations_constraints(
        budget_usd=100.0,
        allocations=[{"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_b"}, "allocation_usd": 20}],
        scopes_by_id=scopes,
        active_ad_caps={},
    )
    assert not bad.ok

    ok = verify_allocations_constraints(
        budget_usd=100.0,
        allocations=[{"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_a"}, "allocation_usd": 50}],
        scopes_by_id=scopes,
        active_ad_caps={("scope_a", "ad_1"): 60.0},
        shared_caps=[({"ad_1", "ad_2"}, 55.0)],
    )
    assert ok.ok and ok.unallocated_budget_usd == 50.0


def test_schema_serialization_and_csv_validator(tmp_path: Path) -> None:
    plan = CasePlan(
        case_id="case_test",
        allocations=[AllocationItem(ad_variant_id="ad_1", scope=ScopeRef(scope_id="scope_1"), allocation_usd=50)],
        unallocated_budget_usd=10,
        decision_metrics=[
            DecisionMetricItem(
                ad_variant_id="ad_1",
                scope=ScopeRef(scope_id="scope_1"),
                spend_usd=40.0,
                qualifying_outcomes=10,
                primary=PrimaryMetricEntry(name="cost_per_outcome", value=4.0, unit="USD", status="confirmed"),
                secondary=SecondaryMetricEntry(
                    name="return_rate",
                    value=0.0,
                    unit="percent",
                    status="confirmed",
                    operator="<=",
                    limit=8.0,
                    meets_limit=True,
                    numerator=0,
                    denominator=20,
                ),
            )
        ],
        creative_recommendations=[
            CreativeRecommendationItem(ad_variant_id="ad_1", element="opening", proposed_change="Test earlier shot.")
        ],
        comparisons=[
            ComparisonItem(
                status="proposed",
                comparison_id=None,
                arms=["control", "treatment"],
                varied=["opening"],
                held_fixed=["audience", "CTA"],
                decision_rule="Switch if CPO drops and return rate <= 8%.",
            )
        ],
        evidence_refs=[EvidenceRefItem(source_id="case_test", detail="Budget $60, 8% max return rate.")],
        rationale="Fund ad_1 in scope_1 up to cap.",
    )
    out_csv = tmp_path / "output.csv"
    write_output_csv([plan], out_csv)
    errs = validate_output_csv_file(out_csv, ["case_test"])
    assert errs == []
