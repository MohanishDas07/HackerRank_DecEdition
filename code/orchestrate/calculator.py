"""Deterministic metric math, rate uncertainty bounds, block projections, and constraint verifier."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any


@dataclass(frozen=True)
class PrimaryMetricCalc:
    """Computed primary objective measurement."""

    name: str
    value: float | None
    unit: str
    status: str  # "confirmed" | "pending" | "unavailable" | "projected"


@dataclass(frozen=True)
class SecondaryMetricCalc:
    """Computed secondary metric rate and guardrail compliance check."""

    name: str
    value: float | None
    unit: str
    status: str  # "confirmed" | "pending" | "unavailable"
    operator: str
    limit: float
    meets_limit: bool | None
    numerator: int | None
    denominator: int | None


def compute_primary_metric(
    objective: str,
    spend_usd: float,
    qualifying_outcomes: int | None,
    unit_value_usd: float | None = None,
    incentive_cost_usd: float = 0.0,
    outcome_status: str = "confirmed",
) -> PrimaryMetricCalc:
    """Compute primary metric strictly from spend, outcome count, and economic inputs."""
    if qualifying_outcomes is None:
        unit = "count" if objective == "max_confirmed_outcomes" else "USD"
        return PrimaryMetricCalc(name=objective, value=None, unit=unit, status=outcome_status)

    if objective == "cost_per_outcome":
        if qualifying_outcomes <= 0:
            return PrimaryMetricCalc(name="cost_per_outcome", value=None, unit="USD", status="unavailable")
        return PrimaryMetricCalc(
            name="cost_per_outcome",
            value=round(spend_usd / qualifying_outcomes, 2),
            unit="USD",
            status="confirmed",
        )

    if objective == "max_confirmed_outcomes":
        return PrimaryMetricCalc(
            name="max_confirmed_outcomes",
            value=int(qualifying_outcomes),
            unit="count",
            status="confirmed",
        )

    if objective == "net_value":
        if unit_value_usd is None:
            return PrimaryMetricCalc(name="net_value", value=None, unit="USD", status="unavailable")
        net = round(qualifying_outcomes * (unit_value_usd - incentive_cost_usd) - spend_usd, 2)
        return PrimaryMetricCalc(name="net_value", value=net, unit="USD", status="confirmed")

    raise ValueError(f"Unsupported objective: {objective}")


def compute_secondary_metric(
    metric_name: str,
    operator: str,
    limit_pct: float,
    numerator: int | None,
    denominator: int | None,
) -> SecondaryMetricCalc:
    """Compute secondary guardrail percentage and exact boundary check without rounding drift."""
    if numerator is None:
        return SecondaryMetricCalc(
            name=metric_name,
            value=None,
            unit="percent",
            status="pending",
            operator=operator,
            limit=float(limit_pct),
            meets_limit=None,
            numerator=None,
            denominator=denominator,
        )

    if denominator is None or denominator <= 0:
        return SecondaryMetricCalc(
            name=metric_name,
            value=None,
            unit="percent",
            status="unavailable",
            operator=operator,
            limit=float(limit_pct),
            meets_limit=None,
            numerator=numerator,
            denominator=denominator,
        )

    pct = round((numerator / denominator) * 100.0, 2)
    if operator == "<=":
        meets = (numerator * 100.0) <= (float(limit_pct) * denominator + 1e-12)
    elif operator == ">=":
        meets = (numerator * 100.0) >= (float(limit_pct) * denominator - 1e-12)
    else:
        raise ValueError(f"Unsupported secondary_operator: {operator}")

    return SecondaryMetricCalc(
        name=metric_name,
        value=pct,
        unit="percent",
        status="confirmed",
        operator=operator,
        limit=float(limit_pct),
        meets_limit=meets,
        numerator=int(numerator),
        denominator=int(denominator),
    )


def stress_test_secondary_rate(
    numerator: int,
    denominator: int,
    delta_numerator: int,
    delta_denominator: int = 0,
    operator: str = "<=",
    limit_pct: float = 0.0,
) -> dict[str, Any]:
    """Deterministically evaluate sensitivity (+1 failure/return, -1 verified outcome, or unresolved bounds)."""
    new_num = numerator + delta_numerator
    new_den = denominator + delta_denominator
    if new_den <= 0:
        return {"numerator": new_num, "denominator": new_den, "rate_pct": None, "meets_limit": None}
    pct = round((new_num / new_den) * 100.0, 2)
    if operator == "<=":
        meets = (new_num * 100.0) <= (limit_pct * new_den + 1e-12)
        max_tolerable = math.floor((limit_pct / 100.0) * new_den + 1e-12)
        additional_tolerable = max(0, max_tolerable - numerator)
    else:
        meets = (new_num * 100.0) >= (limit_pct * new_den - 1e-12)
        min_required = math.ceil((limit_pct / 100.0) * new_den - 1e-12)
        additional_tolerable = max(0, numerator - min_required)
    return {
        "numerator": new_num,
        "denominator": new_den,
        "rate_pct": pct,
        "meets_limit": meets,
        "additional_tolerable": additional_tolerable,
    }


def compute_unresolved_cohort_bounds(
    adjudicated_failures: int,
    adjudicated_count: int,
    total_cohort: int,
    operator: str,
    limit_pct: float,
) -> dict[str, Any]:
    """Compute best-case and worst-case secondary rates over a fixed cohort with pending items."""
    unresolved = max(0, total_cohort - adjudicated_count)
    best = stress_test_secondary_rate(adjudicated_failures, total_cohort, 0, 0, operator, limit_pct)
    worst = stress_test_secondary_rate(adjudicated_failures, total_cohort, unresolved, 0, operator, limit_pct)
    return {
        "total_cohort": total_cohort,
        "adjudicated_count": adjudicated_count,
        "unresolved_count": unresolved,
        "adjudicated_failures": adjudicated_failures,
        "best_case_rate_pct": best["rate_pct"],
        "worst_case_rate_pct": worst["rate_pct"],
        "best_case_meets_limit": best["meets_limit"],
        "worst_case_meets_limit": worst["meets_limit"],
        "max_additional_tolerable_failures": best["additional_tolerable"],
    }


def project_fixed_block_outcomes(quoted_budget_usd: float, hist_spend_usd: float, hist_outcomes: int) -> int | None:
    """Project whole outcomes via floor(quoted_budget / historical_spend * historical_outcomes)."""
    if hist_spend_usd <= 0 or hist_outcomes < 0 or quoted_budget_usd <= 0:
        return None
    return math.floor((quoted_budget_usd / hist_spend_usd) * hist_outcomes + 1e-12)


def project_full_reservation_net_value(
    reservation_price_usd: float,
    hist_spend_usd: float,
    hist_outcomes: int,
    signed_unit_contribution_usd: float,
    per_order_incentive_usd: float = 0.0,
) -> dict[str, Any]:
    """Compute projected outcomes and net value for a full-budget reservation block."""
    proj_outcomes = project_fixed_block_outcomes(reservation_price_usd, hist_spend_usd, hist_outcomes)
    if proj_outcomes is None:
        return {"projected_outcomes": None, "projected_net_value_usd": None}
    net_unit = signed_unit_contribution_usd - per_order_incentive_usd
    net_val = round(proj_outcomes * net_unit - reservation_price_usd, 2)
    return {
        "projected_outcomes": proj_outcomes,
        "net_contribution_per_outcome_usd": round(net_unit, 4),
        "projected_net_value_usd": net_val,
    }


def compute_test_feasibility(
    media_per_arm_usd: float,
    arms_count: int = 2,
    setup_fee_usd: float = 0.0,
    available_for_test_usd: float = 0.0,
    start_date: str | None = None,
    required_per_arm: int | None = None,
    available_total_per_arm: int | None = None,
    daily_capacity_per_arm: int | None = None,
    review_days: int | None = None,
    result_deadline: str | None = None,
) -> dict[str, Any]:
    """Deterministically compute future A/B test cost, leftover budget fit, capacity fit, and result date."""
    est_cost = round(arms_count * media_per_arm_usd + setup_fee_usd, 2)
    avail = round(available_for_test_usd, 2)
    fits_budget = est_cost <= avail + 1e-9

    out: dict[str, Any] = {
        "estimated_cost_usd": _clean_num(est_cost),
        "available_for_test_usd": _clean_num(avail),
        "fits_budget": fits_budget,
        "budget_delta_usd": _clean_num(avail - est_cost),
    }

    if start_date and required_per_arm is not None and daily_capacity_per_arm is not None and review_days is not None:
        capacity_ok = True if available_total_per_arm is None else (available_total_per_arm >= required_per_arm)
        delivery_days = math.ceil(required_per_arm / daily_capacity_per_arm) if daily_capacity_per_arm > 0 else 9999
        earliest = date.fromisoformat(start_date) + timedelta(days=delivery_days + review_days)
        out["capacity_sufficient"] = capacity_ok
        out["delivery_days"] = delivery_days
        out["review_days"] = review_days
        out["earliest_result_date"] = earliest.isoformat()
        if result_deadline:
            out["fits_deadline"] = bool(capacity_ok and earliest <= date.fromisoformat(result_deadline))
    return out


@dataclass
class VerificationReport:
    """Result of deterministic allocation & constraint verification."""

    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    total_allocated_usd: float = 0.0
    unallocated_budget_usd: float = 0.0


def verify_allocations_constraints(
    budget_usd: float,
    allocations: list[dict[str, Any]],
    scopes_by_id: dict[str, dict[str, Any]],
    active_ad_caps: dict[tuple[str, str], float],
    shared_caps: list[tuple[set[str], float]] | None = None,
) -> VerificationReport:
    """Strictly verify scope eligibility, budget reconciliation, scope caps, ad caps, and shared caps."""
    errors: list[str] = []
    warnings: list[str] = []
    total_alloc = 0.0
    spend_by_scope: dict[str, float] = {}
    spend_by_ad: dict[str, float] = {}

    for idx, item in enumerate(allocations):
        aid = item.get("ad_variant_id")
        sid = (item.get("scope") or {}).get("scope_id")
        amt = float(item.get("allocation_usd", 0.0))

        if amt < 0:
            errors.append(f"Allocation {idx} ({aid}, {sid}) has negative amount {amt}.")
            continue
        if amt == 0:
            warnings.append(f"Allocation {idx} ({aid}, {sid}) has $0 amount; omit zero-dollar entries.")

        scope = scopes_by_id.get(sid)
        if scope is None:
            errors.append(f"Allocation {idx} references unknown scope_id '{sid}'.")
            continue
        if scope.get("eligible") != 1:
            errors.append(f"Allocation {idx} uses ineligible scope '{sid}' (eligible={scope.get('eligible')}).")

        if (sid, aid) in active_ad_caps:
            ad_cap = active_ad_caps[(sid, aid)]
            if amt > ad_cap + 1e-6:
                errors.append(
                    f"Allocation ({aid}, {sid})=${amt} exceeds active ad_limit cap ${ad_cap}."
                )

        total_alloc += amt
        spend_by_scope[sid] = spend_by_scope.get(sid, 0.0) + amt
        if aid:
            spend_by_ad[aid] = spend_by_ad.get(aid, 0.0) + amt

    for sid, spent in spend_by_scope.items():
        sc = scopes_by_id.get(sid)
        if sc and sc.get("max_spend_usd") is not None:
            cap = float(sc["max_spend_usd"])
            if spent > cap + 1e-6:
                errors.append(f"Scope '{sid}' total allocation ${spent} exceeds scope cap ${cap}.")

    if shared_caps:
        for ad_set, cap in shared_caps:
            combined = sum(spend_by_ad.get(a, 0.0) for a in ad_set)
            if combined > cap + 1e-6:
                errors.append(f"Shared cap for {sorted(ad_set)} exceeded: ${combined} > ${cap}.")

    if total_alloc > budget_usd + 1e-6:
        errors.append(f"Total allocated ${total_alloc} exceeds request budget ${budget_usd}.")

    unalloc = round(budget_usd - total_alloc, 2)
    return VerificationReport(
        ok=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        total_allocated_usd=round(total_alloc, 2),
        unallocated_budget_usd=unalloc,
    )


def _clean_num(val: float) -> int | float:
    rounded = round(float(val), 6)
    if abs(rounded - round(rounded)) < 1e-9:
        return int(round(rounded))
    return round(rounded, 2)
