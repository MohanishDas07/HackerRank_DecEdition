"""Read-only SQLite and campaign brief evidence retrieval with strict <= as_of cutoff."""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any


DELIVERY_REF_RE = re.compile(r"\b(delivery_\d+)\b")


class EvidenceStore:
    """Read-only indexed evidence interface over campaign briefs, CSVs, and all 8 SQLite databases."""

    DB_TABLES = {
        "ads": "ads",
        "case_scopes": "case_scopes",
        "delivery_report": "delivery_report",
        "outcome_reports": "outcome_reports",
        "secondary_reports": "secondary_reports",
        "ad_limits": "ad_limits",
        "ab_tests": "ab_tests",
        "video_segment_metrics": "video_segment_metrics",
    }

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir.resolve()
        self.briefs = self._load_campaign_briefs()
        self._build_indexes()

    def close(self) -> None:
        """No-op retained for context-manager API compatibility after one-shot RO load."""

    def __enter__(self) -> "EvidenceStore":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def _read_all_rows(self, db_name: str, order_by: str = "") -> list[dict[str, Any]]:
        db_path = self.dataset_dir / f"{db_name}.sqlite"
        if not db_path.is_file():
            raise FileNotFoundError(f"Missing SQLite database: {db_path}")
        table = self.DB_TABLES[db_name]
        sql = f"SELECT * FROM {table}" + (f" ORDER BY {order_by}" if order_by else "")
        try:
            conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            try:
                return [dict(r) for r in conn.execute(sql).fetchall()]
            finally:
                conn.close()
        except sqlite3.Error as exc:
            raise RuntimeError(f"SQLite error in {db_name}: {exc}") from exc

    def _build_indexes(self) -> None:
        """Load all 8 small read-only SQLite tables once into memory-indexed O(1) lookups."""
        self._ads_by_id: dict[str, dict[str, Any]] = {}
        self._ads_by_campaign: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self._read_all_rows("ads", "ad_id"):
            self._ads_by_id[row["ad_id"]] = row
            self._ads_by_campaign[row["campaign_id"]].append(row)

        self._scopes_by_id: dict[str, dict[str, Any]] = {}
        self._scopes_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self._read_all_rows("case_scopes", "scope_id"):
            self._scopes_by_id[row["scope_id"]] = row
            if row.get("case_id"):
                self._scopes_by_case[row["case_id"]].append(row)

        self._deliveries_by_id: dict[str, dict[str, Any]] = {}
        self._deliveries_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._deliveries_by_ad: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self._read_all_rows("delivery_report", "delivery_date, delivery_id"):
            self._deliveries_by_id[row["delivery_id"]] = row
            self._deliveries_by_scope[row["scope_id"]].append(row)
            self._deliveries_by_ad[row["ad_id"]].append(row)

        self._outcomes_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self._read_all_rows("outcome_reports", "reported_on, report_id"):
            self._outcomes_by_del[row["delivery_id"]].append(row)

        self._secondary_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self._read_all_rows("secondary_reports", "reported_on, report_id"):
            self._secondary_by_del[row["delivery_id"]].append(row)

        self._limits_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self._read_all_rows("ad_limits", "effective_on, reported_on, limit_id"):
            self._limits_by_scope[row["scope_id"]].append(row)

        self._ab_by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._comps_by_del: dict[str, set[str]] = defaultdict(set)
        for row in self._read_all_rows("ab_tests", "comparison_id, arm_id, delivery_id"):
            self._ab_by_comp[row["comparison_id"]].append(row)
            self._comps_by_del[row["delivery_id"]].add(row["comparison_id"])

        self._segments_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self._read_all_rows("video_segment_metrics", "reported_on, segment_start_ms, segment_report_id"):
            self._segments_by_del[row["delivery_id"]].append(row)

    def _load_campaign_briefs(self) -> dict[str, dict[str, str]]:
        briefs_dir = self.dataset_dir / "campaign_briefs"
        result: dict[str, dict[str, str]] = {}
        if not briefs_dir.is_dir():
            return result
        for md_path in sorted(briefs_dir.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            match = re.search(r"`(campaign_\d+)`", text)
            if match:
                cid = match.group(1)
                result[cid] = {
                    "campaign_id": cid,
                    "brief_file": f"campaign_briefs/{md_path.name}",
                    "content": text.strip(),
                }
        return result

    def load_requests(self, requests_csv: Path) -> list[dict[str, Any]]:
        """Read requests CSV cleanly, normalizing numeric strings where present."""
        with open(requests_csv, "r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        parsed: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["budget_usd"] = _to_float_or_zero(row.get("budget_usd"))
            item["secondary_limit_pct"] = _to_float_or_none(row.get("secondary_limit_pct"))
            item["outcome_value_usd"] = _to_float_or_none(row.get("outcome_value_usd"))
            item["incentive_cost_usd"] = _to_float_or_none(row.get("incentive_cost_usd"))
            parsed.append(item)
        return parsed

    def get_campaign_brief(self, campaign_id: str) -> dict[str, str]:
        """Return brief text for a campaign_id, or structured missing placeholder."""
        return self.briefs.get(
            campaign_id,
            {
                "campaign_id": campaign_id,
                "brief_file": "",
                "content": f"Missing campaign brief for {campaign_id}.",
            },
        )

    def get_case_evidence(self, request_row: dict[str, Any], include_audit_future_ids: bool = False) -> dict[str, Any]:
        """Retrieve all scopes, deliveries, outcomes, secondary reports, limits, A/B tests,
        video segments, campaign/peer ads, and referenced external benchmark deliveries <= as_of.
        """
        case_id = request_row["case_id"]
        campaign_id = request_row["campaign_id"]
        as_of = request_row["as_of"]
        question = request_row.get("question", "")

        brief = self.get_campaign_brief(campaign_id)
        scopes = list(self._scopes_by_case.get(case_id, []))
        scope_ids = [s["scope_id"] for s in scopes]
        scope_id_set = set(scope_ids)

        combined_deliveries: list[dict[str, Any]] = []
        known_del_ids: set[str] = set()
        for sid in scope_ids:
            for d in self._deliveries_by_scope.get(sid, []):
                if d["delivery_id"] not in known_del_ids:
                    combined_deliveries.append(d)
                    known_del_ids.add(d["delivery_id"])

        referenced_del_ids = DELIVERY_REF_RE.findall(question)
        extra_scopes: dict[str, dict[str, Any]] = {}
        for ref_did in referenced_del_ids:
            if ref_did not in known_del_ids:
                ext_d = self._deliveries_by_id.get(ref_did)
                if ext_d:
                    combined_deliveries.append(ext_d)
                    known_del_ids.add(ref_did)
                    ext_sid = ext_d["scope_id"]
                    if ext_sid not in scope_id_set and ext_sid not in extra_scopes:
                        sc = self._scopes_by_id.get(ext_sid)
                        if sc:
                            extra_scopes[ext_sid] = sc

        # Also attach shared campaign peer-ad deliveries (whose scopes have case_id IS NULL) <= as_of.
        for ad in self._ads_by_campaign.get(campaign_id, []):
            if ad.get("ad_source") == "peer":
                for peer_d in self._deliveries_by_ad.get(ad["ad_id"], []):
                    if peer_d["delivery_id"] in known_del_ids:
                        continue
                    sc = self._scopes_by_id.get(peer_d["scope_id"])
                    if sc and sc.get("case_id") is None:
                        combined_deliveries.append(peer_d)
                        known_del_ids.add(peer_d["delivery_id"])
                        if peer_d["scope_id"] not in scope_id_set and peer_d["scope_id"] not in extra_scopes:
                            extra_scopes[peer_d["scope_id"]] = sc

        visible_deliveries: list[dict[str, Any]] = []
        future_ids: dict[str, list[str]] = defaultdict(list)

        for d in combined_deliveries:
            if (d.get("delivery_date") or "") <= as_of:
                visible_deliveries.append(d)
            else:
                future_ids["delivery_report"].append(d["delivery_id"])

        vis_del_ids = [d["delivery_id"] for d in visible_deliveries]
        vis_outcomes, fut_outcomes = self._filter_by_delivery(self._outcomes_by_del, vis_del_ids, as_of, "report_id")
        vis_secondary, fut_secondary = self._filter_by_delivery(self._secondary_by_del, vis_del_ids, as_of, "report_id")
        vis_segments, fut_segments = self._filter_by_delivery(
            self._segments_by_del, vis_del_ids, as_of, "segment_report_id"
        )

        future_ids["outcome_reports"].extend(fut_outcomes)
        future_ids["secondary_reports"].extend(fut_secondary)
        future_ids["video_segment_metrics"].extend(fut_segments)

        vis_limits, fut_limits = self._filter_ad_limits(scope_ids, as_of)
        future_ids["ad_limits"].extend(fut_limits)

        vis_ab_tests, fut_ab_tests = self._filter_ab_tests(vis_del_ids, as_of)
        future_ids["ab_tests"].extend(fut_ab_tests)

        ads_by_id = {a["ad_id"]: a for a in self._ads_by_campaign.get(campaign_id, [])}
        for d in visible_deliveries:
            aid = d["ad_id"]
            if aid not in ads_by_id and aid in self._ads_by_id:
                ads_by_id[aid] = self._ads_by_id[aid]

        bundle: dict[str, Any] = {
            "request": request_row,
            "campaign_brief": brief,
            "scopes": scopes,
            "external_scopes": list(extra_scopes.values()),
            "deliveries": visible_deliveries,
            "referenced_delivery_ids": referenced_del_ids,
            "outcome_reports": vis_outcomes,
            "secondary_reports": vis_secondary,
            "ad_limits": vis_limits,
            "ab_tests": vis_ab_tests,
            "video_segment_metrics": vis_segments,
            "ads": list(ads_by_id.values()),
        }
        if include_audit_future_ids:
            bundle["_audit_excluded_future_ids"] = dict(future_ids)
        return bundle

    def _filter_by_delivery(
        self,
        index: dict[str, list[dict[str, Any]]],
        delivery_ids: list[str],
        as_of: str,
        id_col: str,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        visible: list[dict[str, Any]] = []
        future: list[str] = []
        for did in delivery_ids:
            for r in index.get(did, []):
                if (r.get("reported_on") or "") <= as_of:
                    visible.append(r)
                else:
                    future.append(str(r.get(id_col)))
        return visible, future

    def _filter_ad_limits(self, scope_ids: list[str], as_of: str) -> tuple[list[dict[str, Any]], list[str]]:
        visible: list[dict[str, Any]] = []
        future: list[str] = []
        for sid in scope_ids:
            for r in self._limits_by_scope.get(sid, []):
                rep = r.get("reported_on") or ""
                eff = r.get("effective_on") or ""
                if rep <= as_of:
                    enriched = dict(r)
                    enriched["is_effective_at_cutoff"] = eff <= as_of
                    visible.append(enriched)
                else:
                    future.append(str(r.get("limit_id")))
        return visible, future

    def _filter_ab_tests(self, delivery_ids: list[str], as_of: str) -> tuple[list[dict[str, Any]], list[str]]:
        comp_ids: set[str] = set()
        for did in delivery_ids:
            comp_ids.update(self._comps_by_del.get(did, set()))
        visible: list[dict[str, Any]] = []
        future: set[str] = set()
        for cid in sorted(comp_ids):
            for r in self._ab_by_comp.get(cid, []):
                if (r.get("reported_on") or "") <= as_of:
                    visible.append(r)
                else:
                    future.add(str(r.get("comparison_id")))
        return visible, sorted(future)


def _to_float_or_none(value: Any) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _to_float_or_zero(value: Any) -> float:
    parsed = _to_float_or_none(value)
    return 0.0 if parsed is None else parsed
