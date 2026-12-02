"""Issuance, Fed-stock, and holder-preference scenario transforms."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from issuance_calibration import ISSUANCE_RULE_MODE, IssuanceCalibrationError, normalize_target_path
from tdc_shared import (
    HOLDER_EVENT_ORDER,
    HOLDER_TYPES,
    MARKETABLE_PREFERENCE_CATEGORIES,
    PRIVATE_SUBBUCKET_SHARES_KEY,
    PRIVATE_AUCTION_SUBBUCKETS,
)

MARKETABLE_SECURITY_TYPES = MARKETABLE_PREFERENCE_CATEGORIES
SCENARIO_SOURCE_ROLE = "scenario_assumption"


class PortfolioTransformError(ValueError):
    """Raised when a portfolio scenario transform is malformed."""


@dataclass(frozen=True)
class IssuanceMix:
    """Validated marketable issuance mix with maturity distribution summary."""

    security_shares: Mapping[str, float]
    maturity_distributions: Mapping[str, tuple[Mapping[str, float], ...]]
    weighted_average_maturity_years: float
    negative_issuance_action: str


def compile_bill_share_target_override(override: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate a bill-share target override: a constant or a dated linear path."""

    required = {"mode", "bill_share_target"}
    if override.get("mode") != ISSUANCE_RULE_MODE or set(override) - {"tenor_transfer"} != required:
        raise PortfolioTransformError(
            f"issuance_mix mode {ISSUANCE_RULE_MODE} requires bill_share_target and accepts an optional tenor_transfer"
        )
    try:
        return normalize_target_path(override["bill_share_target"], label="issuance_mix.bill_share_target")
    except IssuanceCalibrationError as exc:
        raise PortfolioTransformError(str(exc)) from exc


def compile_issuance_mix_override(override: Mapping[str, Any]) -> IssuanceMix:
    """Validate and summarize a replace-shares issuance-mix override."""

    if override.get("mode") != "replace_shares":
        raise PortfolioTransformError(f"issuance_mix mode must be replace_shares or {ISSUANCE_RULE_MODE}")
    tips_share = float(override["tips_share"])
    frn_share = float(override["frn_share"])
    if tips_share + frn_share > 1.0 + 1e-12:
        raise PortfolioTransformError("tips_share plus frn_share must not exceed 1.0")
    fixed = override.get("fixed_remainder_shares")
    if not isinstance(fixed, Mapping):
        raise PortfolioTransformError("fixed_remainder_shares must be a mapping")
    _assert_unit_sum((float(fixed["bills"]), float(fixed["notes"]), float(fixed["bonds"])), label="fixed_remainder_shares")
    remainder = 1.0 - tips_share - frn_share
    security_shares = {
        "bills": remainder * float(fixed["bills"]),
        "notes": remainder * float(fixed["notes"]),
        "bonds": remainder * float(fixed["bonds"]),
        "tips": tips_share,
        "frn": frn_share,
    }
    _assert_unit_sum(security_shares.values(), label="issuance security shares")
    distributions = _maturity_distributions(override.get("maturity_distributions"))
    wam = 0.0
    for security_type, share in security_shares.items():
        wam += share * sum(float(item["maturity_years"]) * float(item["share"]) for item in distributions[security_type])
    action = str(override.get("negative_issuance_action") or "error")
    if action not in {"error", "retire_shortest_public_marketable"}:
        raise PortfolioTransformError(f"unsupported negative_issuance_action: {action}")
    return IssuanceMix(
        security_shares=security_shares,
        maturity_distributions=distributions,
        weighted_average_maturity_years=wam,
        negative_issuance_action=action,
    )


def apply_fed_holdings_override(
    rows: Iterable[Mapping[str, Any]],
    override: Mapping[str, Any],
    *,
    marketable_debt_rows: Iterable[Mapping[str, Any]] | None = None,
    replacement_rows: Iterable[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Apply Fed-stock target overrides and enforce the marketable-debt bound."""

    mode = str(override.get("mode") or "")
    if mode == "absolute_path_file":
        out = _replacement_rows(
            replacement_rows,
            required_columns=("period_end", "holder_type", "cbo_fed_holdings_target_bil"),
            mode=mode,
        )
        _assert_fed_bounds(out, _marketable_debt_by_date(marketable_debt_rows))
        return out
    debt_bound = _marketable_debt_by_date(marketable_debt_rows)
    out = []
    for row in rows:
        new = dict(row)
        current = float(new["cbo_fed_holdings_target_bil"])
        if mode == "scale_path":
            new["cbo_fed_holdings_target_bil"] = current * float(override["scale"])
        elif mode == "additive_bil":
            new["cbo_fed_holdings_target_bil"] = current + float(override["additive_bil"])
        elif mode == "fy_endpoint_anchors":
            new["cbo_fed_holdings_target_bil"] = _interpolate_anchor(_fiscal_year(new), _anchors(override))
        else:
            raise PortfolioTransformError(f"unsupported fed_holdings mode: {mode}")
        value = float(new["cbo_fed_holdings_target_bil"])
        if value < -1e-12:
            raise PortfolioTransformError("Fed holdings target must be nonnegative")
        bound = debt_bound.get(str(new.get("period_end") or ""))
        if bound is not None and value > bound + 1e-9:
            raise PortfolioTransformError("Fed holdings target must not exceed marketable debt target")
        new["source_role"] = SCENARIO_SOURCE_ROLE
        new["scenario_transform"] = mode
        new["runtime_role"] = "hard_target"
        new["claim_boundary"] = "fed_holdings_path_guides_holder_allocation_not_total_issuance"
        out.append(new)
    return out


def _replacement_rows(
    replacement_rows: Iterable[Mapping[str, Any]] | None,
    *,
    required_columns: tuple[str, ...],
    mode: str,
) -> list[dict[str, Any]]:
    if replacement_rows is None:
        raise PortfolioTransformError(f"{mode} requires replacement_rows supplied by the compiler")
    out = []
    for row in replacement_rows:
        missing = [col for col in required_columns if col not in row]
        if missing:
            raise PortfolioTransformError(f"{mode} replacement row is missing columns: {missing}")
        new = dict(row)
        new["source_role"] = SCENARIO_SOURCE_ROLE
        new["scenario_transform"] = mode
        new["runtime_role"] = "hard_target"
        new["claim_boundary"] = "fed_holdings_path_guides_holder_allocation_not_total_issuance"
        out.append(new)
    return out


def _assert_fed_bounds(rows: Iterable[Mapping[str, Any]], debt_bound: Mapping[str, float]) -> None:
    for row in rows:
        value = float(row["cbo_fed_holdings_target_bil"])
        if value < -1e-12:
            raise PortfolioTransformError("Fed holdings target must be nonnegative")
        bound = debt_bound.get(str(row.get("period_end") or ""))
        if bound is not None and value > bound + 1e-9:
            raise PortfolioTransformError("Fed holdings target must not exceed marketable debt target")


def validate_holder_preferences(
    override: Mapping[str, Any],
    *,
    fed_stock_target_active: bool = False,
) -> list[dict[str, Any]]:
    """Validate holder shares and return normalized row dictionaries."""

    mode = str(override.get("mode") or "")
    if mode == "quarterly_path_file":
        raise PortfolioTransformError("quarterly_path_file requires compiler-resolved replacement rows")
    if mode not in {"static_shares", "dated_static_shares"}:
        raise PortfolioTransformError(f"unsupported holder_preferences mode: {mode}")
    rows = override.get("rows")
    if not isinstance(rows, list) or not rows:
        raise PortfolioTransformError(f"{mode} requires rows")
    out = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        security_type = str(row["security_type"])
        if mode == "dated_static_shares":
            if security_type not in MARKETABLE_SECURITY_TYPES:
                raise PortfolioTransformError("dated_static_shares supports marketable security types only")
            effective_date = _iso_date(row.get("effective_date"), label="holder preference effective_date")
        else:
            if row.get("effective_date"):
                raise PortfolioTransformError("static_shares does not accept effective_date")
            effective_date = ""
        effective_quarter = str(row.get("effective_quarter") or "")
        key = (effective_date or effective_quarter, security_type)
        if key in seen:
            raise PortfolioTransformError(f"duplicate holder preference row: {key}")
        seen.add(key)
        shares = row.get("shares")
        if not isinstance(shares, Mapping):
            raise PortfolioTransformError("holder preference shares must be a mapping")
        normalized = {holder: float(shares[holder]) for holder in HOLDER_TYPES}
        total = sum(normalized.values())
        if security_type == "nonmarketable":
            if abs(total) > 1e-12:
                raise PortfolioTransformError("nonmarketable auction holder shares must be zero")
        else:
            _assert_unit_sum(normalized.values(), label=f"{security_type} holder shares")
        if fed_stock_target_active and security_type != "nonmarketable" and normalized["CB"] != 0.0:
            raise PortfolioTransformError("CB auction share must be zero when Fed stock target is active")
        private_routes = None
        if "private_routes" in row:
            if mode != "dated_static_shares":
                raise PortfolioTransformError("private_routes is supported only in dated_static_shares rows")
            private_routes = _private_routes(row["private_routes"], private_share=normalized["Private"], label=key)
        out.append(
            {
                "mode": mode,
                "effective_date": effective_date or None,
                "effective_quarter": effective_quarter or None,
                "security_type": security_type,
                "shares": normalized,
                "private_routes": private_routes,
                "source_role": SCENARIO_SOURCE_ROLE,
                "runtime_role": "runtime_event" if mode == "dated_static_shares" else "memo_only",
                "claim_boundary": "holder preference profile not exact holder ownership",
            }
        )
    return out


def compile_holder_preference_events(
    override: Mapping[str, Any],
    *,
    fed_stock_target_active: bool = False,
) -> list[dict[str, Any]]:
    """Compile dated holder share rows into engine-native sector preference events."""

    if str(override.get("mode") or "") != "dated_static_shares":
        raise PortfolioTransformError("holder preference events require dated_static_shares mode")
    rows = validate_holder_preferences(override, fed_stock_target_active=fed_stock_target_active)
    actions_by_date: dict[str, list[dict[str, Any]]] = {}
    order = {security_type: idx for idx, security_type in enumerate(MARKETABLE_SECURITY_TYPES)}
    for row in sorted(rows, key=lambda item: (str(item["effective_date"]), order[str(item["security_type"])])):
        event_date = str(row["effective_date"])
        pref_key = f"{row['security_type']}_pct"
        actions = actions_by_date.setdefault(event_date, [])
        for holder in HOLDER_EVENT_ORDER:
            actions.append(
                {
                    "parameter_path": f"sector_preferences.{holder}.{pref_key}",
                    "new_value": float(row["shares"][holder]),
                    "source_role": row["source_role"],
                    "runtime_role": row["runtime_role"],
                    "claim_boundary": row["claim_boundary"],
                }
            )
        for route, share in (row["private_routes"] or {}).items():
            actions.append(
                {
                    "parameter_path": (
                        f"sector_preferences.{PRIVATE_SUBBUCKET_SHARES_KEY}.{row['security_type']}.{route}"
                    ),
                    "new_value": share,
                    "source_role": row["source_role"],
                    "runtime_role": row["runtime_role"],
                    "claim_boundary": row["claim_boundary"],
                }
            )
    return [
        {
            "id": f"cbo_holder_preferences_{event_date}",
            "date": event_date,
            "actions": actions,
        }
        for event_date, actions in sorted(actions_by_date.items())
    ]


def _private_routes(raw: Any, *, private_share: float, label: tuple[str, str]) -> dict[str, float]:
    """Validate a row's split of the Private share across the registered private routes."""

    if not isinstance(raw, Mapping) or set(raw) != set(PRIVATE_AUCTION_SUBBUCKETS):
        raise PortfolioTransformError(f"private_routes for {label} must have exactly {list(PRIVATE_AUCTION_SUBBUCKETS)}")
    if private_share <= 0.0:
        raise PortfolioTransformError(f"private_routes for {label} requires a positive Private share")
    routes = {}
    for route in PRIVATE_AUCTION_SUBBUCKETS:
        value = raw[route]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
            raise PortfolioTransformError(f"private_routes.{route} for {label} must be a number in [0, 1]")
        routes[route] = float(value)
    _assert_unit_sum(routes.values(), label=f"private_routes for {label}")
    return routes


def reject_non_fed_stock_targets(targets: Mapping[str, Any]) -> None:
    """Reject stock-target controls outside the Fed path for CBO scenario v1."""

    unknown = sorted(key for key in targets if key not in {"CB", "FedInternal"})
    if unknown:
        raise PortfolioTransformError(f"non-Fed stock targets are not supported in CBO scenario v1: {unknown}")


def _maturity_distributions(raw: Any) -> Mapping[str, tuple[Mapping[str, float], ...]]:
    if not isinstance(raw, Mapping):
        raise PortfolioTransformError("maturity_distributions must be a mapping")
    out: dict[str, tuple[Mapping[str, float], ...]] = {}
    for security_type in MARKETABLE_SECURITY_TYPES:
        rows = raw.get(security_type)
        if not isinstance(rows, list) or not rows:
            raise PortfolioTransformError(f"{security_type} maturity distribution is required")
        normalized = []
        for item in rows:
            maturity = float(item["maturity_years"])
            share = float(item["share"])
            if maturity <= 0:
                raise PortfolioTransformError("maturity_years must be positive")
            normalized.append({"maturity_years": maturity, "share": share})
        _assert_unit_sum((item["share"] for item in normalized), label=f"{security_type} maturity distribution")
        _assert_supported_maturities(security_type, normalized)
        out[security_type] = tuple(normalized)
    return out


def _assert_supported_maturities(security_type: str, distribution: Iterable[Mapping[str, float]]) -> None:
    rows = tuple(distribution)
    if security_type == "frn":
        if len(rows) != 1 or abs(float(rows[0]["maturity_years"]) - 2.0) > 1e-9 or abs(float(rows[0]["share"]) - 1.0) > 1e-9:
            raise PortfolioTransformError("frn maturity distribution must be exactly 2.0 years with share 1.0")
        return
    for item in rows:
        maturity = float(item["maturity_years"])
        if security_type == "bills" and maturity > 1.0 + 1e-9:
            raise PortfolioTransformError("bills maturity_years must be at most 1.0")
        if security_type == "notes" and (maturity <= 1.0 + 1e-9 or maturity > 10.0 + 1e-9):
            raise PortfolioTransformError("notes maturity_years must be greater than 1.0 and at most 10.0")
        if security_type == "bonds" and maturity <= 10.0 + 1e-9:
            raise PortfolioTransformError("bonds maturity_years must be greater than 10.0")


def _marketable_debt_by_date(rows: Iterable[Mapping[str, Any]] | None) -> dict[str, float]:
    if rows is None:
        return {}
    return {str(row["period_end"]): float(row["marketable_treasury_public_target_bil"]) for row in rows}


def _anchors(override: Mapping[str, Any]) -> dict[int, float]:
    raw = override.get("anchors")
    if not isinstance(raw, list) or not raw:
        raise PortfolioTransformError("fy_endpoint_anchors requires anchors")
    anchors = {int(item["fiscal_year"]): float(item["value_bil"]) for item in raw}
    if len(anchors) != len(raw):
        raise PortfolioTransformError("duplicate fiscal-year anchors are not allowed")
    return dict(sorted(anchors.items()))


def _fiscal_year(row: Mapping[str, Any]) -> int:
    for key in ("source_fiscal_year", "fiscal_year"):
        if key in row and row[key] not in ("", None):
            return int(row[key])
    raise PortfolioTransformError("row is missing source_fiscal_year")


def _interpolate_anchor(fiscal_year: int, anchors: Mapping[int, float]) -> float:
    years = sorted(anchors)
    if fiscal_year <= years[0]:
        return anchors[years[0]]
    if fiscal_year >= years[-1]:
        return anchors[years[-1]]
    for left, right in zip(years, years[1:]):
        if left <= fiscal_year <= right:
            weight = (fiscal_year - left) / (right - left)
            return anchors[left] + (anchors[right] - anchors[left]) * weight
    raise PortfolioTransformError("failed to interpolate fiscal-year anchor")


def _assert_unit_sum(values: Iterable[float], *, label: str) -> None:
    total = sum(float(value) for value in values)
    if abs(total - 1.0) > 1e-9:
        raise PortfolioTransformError(f"{label} must sum to 1.0, got {total}")


def _iso_date(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise PortfolioTransformError(f"{label} is required")
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise PortfolioTransformError(f"{label} must be YYYY-MM-DD") from exc


__all__ = [
    "IssuanceMix",
    "PortfolioTransformError",
    "apply_fed_holdings_override",
    "compile_holder_preference_events",
    "compile_issuance_mix_override",
    "reject_non_fed_stock_targets",
    "validate_holder_preferences",
]
