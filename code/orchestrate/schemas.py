"""Pydantic schemas and strict output.csv serializer/validator per dataset/output_json.md."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


OUTPUT_CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


class ScopeRef(BaseModel):
    """Scope reference object inside allocations and decision metrics."""

    model_config = ConfigDict(extra="allow")
    scope_id: str


class AllocationItem(BaseModel):
    """Single recommended placement allocation entry."""

    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float


class PrimaryMetricEntry(BaseModel):
    """Primary objective metric measurement or forecast."""

    model_config = ConfigDict(extra="allow")
    name: str
    value: float | None
    unit: str
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class SecondaryMetricEntry(BaseModel):
    """Secondary guardrail metric measurement and limit check."""

    model_config = ConfigDict(extra="allow")
    name: str
    value: float | None
    unit: str
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: bool | None
    numerator: int | None = None
    denominator: int | None = None


class DecisionMetricItem(BaseModel):
    """Metric report entry per (ad_variant_id, scope_id) pair."""

    model_config = ConfigDict(extra="allow")
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: float | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetricEntry
    secondary: SecondaryMetricEntry


class CreativeRecommendationItem(BaseModel):
    """Creative recommendation or brief entry."""

    model_config = ConfigDict(extra="allow")
    ad_variant_id: str | None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ComparisonItem(BaseModel):
    """Completed A/B test finding or proposed follow-up experiment design."""

    model_config = ConfigDict(extra="allow")
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


class EvidenceRefItem(BaseModel):
    """Source citation entry linking a database/creative ID to a specific claim."""

    model_config = ConfigDict(extra="forbid")
    source_id: str
    detail: str


class CasePlan(BaseModel):
    """Validated complete campaign plan matching one row of output.csv."""

    model_config = ConfigDict(extra="forbid")
    case_id: str
    allocations: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float
    decision_metrics: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str

    @field_validator("rationale")
    @classmethod
    def _clean_rationale(cls, value: str) -> str:
        text = " ".join(value.split()).strip()
        if not text:
            raise ValueError("rationale must not be empty")
        return text

    def to_csv_row(self) -> dict[str, Any]:
        """Serialize plan into compact single-line JSON strings matching output.csv."""
        def dump_list(items: list[BaseModel]) -> str:
            payload = [item.model_dump(exclude_none=False) for item in items]
            # Keep optional fields tidy by omitting unset None keys unless explicitly meaningful.
            cleaned = []
            for obj in payload:
                cleaned_obj = _prune_optional_nones(obj)
                cleaned.append(cleaned_obj)
            return json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))

        unalloc = _clean_number(self.unallocated_budget_usd)
        alloc_items = []
        for item in self.allocations:
            d = item.model_dump()
            d["allocation_usd"] = _clean_number(d["allocation_usd"])
            alloc_items.append(d)

        return {
            "case_id": self.case_id,
            "allocations_json": json.dumps(alloc_items, ensure_ascii=False, separators=(",", ":")),
            "unallocated_budget_usd": unalloc,
            "decision_metrics_json": dump_list(self.decision_metrics),
            "creative_recommendations_json": dump_list(self.creative_recommendations),
            "comparisons_json": dump_list(self.comparisons),
            "evidence_refs_json": dump_list(self.evidence_refs),
            "rationale": self.rationale,
        }


def _clean_number(value: float) -> int | float:
    """Format exact integer floats as ints to match clean numeric output."""
    rounded = round(float(value), 6)
    if abs(rounded - round(rounded)) < 1e-9:
        return int(round(rounded))
    return round(rounded, 2)


def _prune_optional_nones(obj: dict[str, Any]) -> dict[str, Any]:
    """Preserve explicit contract nulls (primary.value, secondary.value/meets_limit, ad_variant_id, comparison_id) while pruning omitted optional keys."""
    preserve_null_keys = {"value", "meets_limit", "ad_variant_id", "comparison_id"}
    out: dict[str, Any] = {}
    for k, v in obj.items():
        if isinstance(v, dict):
            out[k] = _prune_optional_nones(v)
        elif v is None and k not in preserve_null_keys:
            continue
        else:
            out[k] = v
    return out


def write_output_csv(plans: list[CasePlan], output_path: Path) -> None:
    """Write validated plans to output.csv in UTF-8 with LF line endings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for plan in plans:
            writer.writerow(plan.to_csv_row())


def validate_output_csv_file(output_path: Path, expected_case_ids: list[str]) -> list[str]:
    """Validate an output.csv file against schema, case coverage, JSON syntax, and LF line endings."""
    errors: list[str] = []
    if not output_path.is_file():
        return [f"Output file does not exist: {output_path}"]

    raw = output_path.read_bytes()
    if b"\r\n" in raw:
        errors.append("output.csv contains CRLF line endings; UTF-8 LF is required.")

    with open(output_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != OUTPUT_CSV_COLUMNS:
            errors.append(f"Header mismatch: got {reader.fieldnames}, expected {OUTPUT_CSV_COLUMNS}")
            return errors
        rows = list(reader)

    if len(rows) != len(expected_case_ids):
        errors.append(f"Row count mismatch: got {len(rows)}, expected {len(expected_case_ids)}")

    seen_ids = [r["case_id"] for r in rows]
    if seen_ids != expected_case_ids:
        missing = sorted(set(expected_case_ids) - set(seen_ids))
        extra = sorted(set(seen_ids) - set(expected_case_ids))
        dups = len(seen_ids) - len(set(seen_ids))
        errors.append(f"Case ID coverage mismatch (missing={missing[:5]}, extra={extra[:5]}, duplicates={dups})")

    json_cols = [c for c in OUTPUT_CSV_COLUMNS if c.endswith("_json")]
    for idx, row in enumerate(rows, start=1):
        cid = row.get("case_id", f"row_{idx}")
        for col in json_cols:
            cell = row.get(col, "")
            if "\n" in cell or "\r" in cell:
                errors.append(f"{cid} {col}: JSON cell contains newlines")
            try:
                parsed = json.loads(cell)
            except json.JSONDecodeError as exc:
                errors.append(f"{cid} {col}: invalid JSON ({exc})")
                continue
            if not isinstance(parsed, list):
                errors.append(f"{cid} {col}: expected JSON array, got {type(parsed).__name__}")
        if not (row.get("rationale") or "").strip():
            errors.append(f"{cid}: rationale is empty")

    return errors
