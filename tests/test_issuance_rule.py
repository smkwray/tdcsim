"""Bill-share issuance rule, its auction calibration, and operating-cash financing.

Gross Treasury issuance is mostly bills because bills roll over several times a year;
outstanding debt is only about a fifth bills. A rule that splits gross issuance by fixed
shares therefore terms the debt out as bills mature. These tests pin the replacement:
bills fill toward an outstanding bill-share target measured from the opening book, the
rest follows coupon shares measured from public auction volume, and cash financing keeps
the TGA on its operating-cash path so scenario cost differences land in debt.
"""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from issuance_calibration import (
    AUCTION_REQUIRED_COLUMNS,
    CALIBRATION_FILE,
    CALIBRATION_SCHEMA_VERSION,
    SETTLEMENT_CALENDAR,
    MAX_TENOR_TRANSFER_FRACTION,
    IssuanceCalibrationError,
    bill_issuance_amount,
    build_auction_calibration,
    build_issuance_calibration,
    controlled_debt_and_bills,
    engine_rule_profile,
    normalize_target_path,
    target_for_date,
    transfer_tenor_allocations,
)
from sim_engine import (
    _bill_share_allocations,
    _build_bill_share_supply_schedule,
    _issuance_pricing_context,
    run_simulation,
)
from sim_pricing import get_security_category_for_prefs
from simulation_calendar import build_simulation_calendar, is_fedwire_business_day
from tdc_shared import BOND_PORTFOLIO_COLS, PORTFOLIO_DTYPES
from tdcsim_cbo._json import write_json
from test_cbo_engine_integration import _build_temp_forecast_inputs, _minimal_engine_params


START = "2026-06-21"


# --- Fixture helpers shared with the package-level tests --------------------------------


FIXTURE_BILL_TERMS = [
    {"weeks": 4, "share": 0.5},
    {"weeks": 13, "share": 0.3},
    {"weeks": 26, "share": 0.2},
]
FIXTURE_COUPON_TERMS = [
    {"kind": "nominal", "tenor_years": 2, "share": 0.5},
    {"kind": "nominal", "tenor_years": 10, "share": 0.3},
    {"kind": "nominal", "tenor_years": 30, "share": 0.2},
]
# The registry calendar restricted to the fixture's securities, with every coupon a new
# issue each month on its registry day, so a fixture book needs nothing to reopen.
FIXTURE_SETTLEMENT_CALENDAR = {
    "fiscal_year_close": SETTLEMENT_CALENDAR["fiscal_year_close"],
    "bills": [entry for entry in SETTLEMENT_CALENDAR["bills"] if entry["weeks"] in {4, 13, 26}],
    "coupons": [
        {
            **entry,
            "schedule": [{"issue": "new", "months": list(range(1, 13)), "day": entry["schedule"][0]["day"]}],
        }
        for entry in SETTLEMENT_CALENDAR["coupons"]
        if entry["kind"] == "nominal" and entry["tenor_years"] in {2, 10, 30}
    ],
}


def write_fixture_issuance_calibration(inputs_dir: Path, *, bill_share_target: float = 0.2) -> dict:
    """Write a package calibration with nominal coupons only (no TIPS or FRN curves needed)."""

    payload = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "source_file": "sources/fiscaldata/auctions_query.csv",
        "bill_terms": FIXTURE_BILL_TERMS,
        "coupon_terms": FIXTURE_COUPON_TERMS,
        "settlement_calendar": FIXTURE_SETTLEMENT_CALENDAR,
        "bill_share_target": bill_share_target,
    }
    write_json(Path(inputs_dir) / CALIBRATION_FILE, payload)
    return payload


def _auction_row(
    issue: str,
    security_type: str,
    term: str,
    total: float,
    soma: float = 0.0,
    *,
    cmb: str = "No",
    frn: str = "No",
    tips: str = "No",
    days: int | None = None,
) -> dict[str, str]:
    issue_date = date.fromisoformat(issue)
    maturity = issue_date + timedelta(days=days if days is not None else 365)
    return {
        "record_date": issue,
        "security_type": security_type,
        "security_term": term,
        "issue_date": issue,
        "maturity_date": maturity.isoformat(),
        "total_accepted": f"{total * 1e9:.0f}",
        "soma_accepted": f"{soma * 1e9:.0f}",
        "cash_management_bill_cmb": cmb,
        "floating_rate": frn,
        "inflation_index_security": tips,
    }


def _fixture_auctions() -> list[dict[str, str]]:
    return [
        # Before the window: proves the source covers the window start, never counted.
        _auction_row("2025-05-01", "Bill", "4-Week", 999.0, days=28),
        # Bills: public = total - SOMA. 4-week 90, 13-week 30 => 75% / 25%.
        _auction_row("2025-07-01", "Bill", "4-Week", 100.0, 10.0, days=28),
        _auction_row("2026-06-16", "Bill", "13-Week", 30.0, days=91),
        # A cash management bill is excluded however large.
        _auction_row("2026-01-05", "Bill", "27-Day", 500.0, cmb="Yes", days=27),
        # Coupons: a 30-year reopening, a TIPS reopening, an FRN reopening, a 2-year note.
        _auction_row("2025-11-15", "Bond", "29-Year 10-Month", 20.0, 5.0),
        _auction_row("2026-01-31", "Note", "9-Year 8-Month", 10.0, tips="Yes"),
        _auction_row("2026-02-27", "Note", "1-Year 10-Month", 5.0, frn="Yes"),
        _auction_row("2026-03-31", "Note", "2-Year", 30.0),
        # After the window: issued on or after the start, never counted.
        _auction_row("2026-06-25", "Bill", "26-Week", 999.0, days=182),
    ]


def _write_auctions(path: Path, rows: list[dict[str, str]], columns=None) -> Path:
    columns = list(columns or ["record_date", *AUCTION_REQUIRED_COLUMNS])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _portfolio_row(bond_id: int, *, security_type: str, years: float, maturity: str, face: float, holder="Private"):
    row = {column: pd.NA for column in BOND_PORTFOLIO_COLS}
    issue = pd.Timestamp(maturity) - pd.Timedelta(days=round(years * 365.25))
    row.update(
        {
            "BondID": bond_id,
            "SecurityType": security_type,
            "IssueDate": issue,
            "MaturityDate": pd.Timestamp(maturity),
            "OriginalMaturityYears": years,
            "FaceValue": face,
            "CouponRate": 0.0 if years <= 1.0 else 0.04,
            "HolderType": holder,
            "HolderSubBucket": "",
            "Status": "Active",
            "MaturityCategory": "bills" if years <= 1.0 else "notes",
            "OriginalPrincipal": face,
            "AdjustedPrincipal": face,
            "ReferenceCPI_Issue": 0.0,
            "IndexRatio": 1.0,
            "FixedSpread": 0.0,
            "AccruedInterest_FRN": 0.0,
            "BenchmarkRate_FRN": 0.0,
            "LastAccrualDate": pd.NaT,
            "IssuePriceRatio": 0.99 if years <= 1.0 else 1.0,
            "IssueProceeds": face * (0.99 if years <= 1.0 else 1.0),
            "IssueYieldAtIssue": 0.04,
        }
    )
    return row


def _portfolio(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=BOND_PORTFOLIO_COLS).astype(PORTFOLIO_DTYPES, errors="ignore")


def _rule_profile(target: float) -> dict:
    return engine_rule_profile(
        target_path=[{"date": None, "bill_share_target": target}],
        bill_terms=FIXTURE_BILL_TERMS,
        coupon_terms=FIXTURE_COUPON_TERMS,
        settlement_calendar=FIXTURE_SETTLEMENT_CALENDAR,
    )


def _pricing() -> dict:
    return _issuance_pricing_context(
        tips_real_curve_years=[],
        tips_real_curve_rates=[],
        current_yield_curve_years=[0.08, 0.25, 0.5, 1.0, 2.0, 10.0, 30.0],
        current_yield_curve_rates=[0.04, 0.04, 0.04, 0.04, 0.04, 0.045, 0.05],
        yield_interpolation_method="linear",
        yield_floor_zero=True,
        evaluated_nominal_shock=None,
        tips_real_coupon=0.0,
        frn_spread=0.001,
        cbo_funding_mode=False,
        cbo_inputs={},
        cbo_scenario_id="test",
    )


# --- Auction calibration ----------------------------------------------------------------


def test_calibration_measures_public_auction_shares(tmp_path: Path) -> None:
    """Shares must reflect what the public bought: the Fed's add-ons and cash management
    bills are not modeled supply, and a reopening is the security it reopens."""

    path = _write_auctions(tmp_path / "auctions.csv", _fixture_auctions())
    calibration = build_auction_calibration(path, simulation_start_date=START)

    bills = {term["weeks"]: term for term in calibration["bill_terms"]}
    assert bills[4]["public_amount_bil"] == pytest.approx(90.0)
    assert bills[4]["share"] == pytest.approx(0.75)
    assert bills[13]["share"] == pytest.approx(0.25)
    assert sum(term["share"] for term in calibration["bill_terms"]) == pytest.approx(1.0)
    assert calibration["excluded"]["cash_management_bills"] == 1
    assert calibration["amounts_bil"]["soma_accepted"] == pytest.approx(15.0)

    coupons = {(term["kind"], term["tenor_years"]): term for term in calibration["coupon_terms"]}
    # Public coupon volume 15 + 10 + 5 + 30 = 60; TIPS and FRN are separate kinds.
    assert coupons[("nominal", 30)]["share"] == pytest.approx(15.0 / 60.0)
    assert coupons[("tips", 10)]["share"] == pytest.approx(10.0 / 60.0)
    assert coupons[("frn", 2)]["share"] == pytest.approx(5.0 / 60.0)
    assert coupons[("nominal", 2)]["share"] == pytest.approx(30.0 / 60.0)
    assert coupons[("nominal", 10)]["share"] == 0.0
    assert calibration["reopenings_mapped_to_original_tenor"] == 3
    assert calibration["public_bill_share_of_gross_volume"] == pytest.approx(120.0 / 180.0)
    assert calibration["window"] == {
        "issue_date_start_inclusive": "2025-06-21",
        "issue_date_end_exclusive": START,
        "latest_issue_date": "2026-06-16",
    }


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda rows: rows.append(_auction_row("2026-03-01", "Bill", "10-Week", 5.0, days=70)), "unmapped bill term"),
        (lambda rows: rows.append(_auction_row("2026-03-01", "Bond", "15-Year", 5.0)), "unmapped nominal term"),
        (lambda rows: rows[1].update(total_accepted="null"), "total_accepted is not a number"),
        (lambda rows: rows[1].update(soma_accepted=""), "soma_accepted is not a number"),
        (lambda rows: rows[1].update(floating_rate="maybe"), "floating_rate must be Yes or No"),
        (lambda rows: rows[2].update(maturity_date="2026-09-16"), None),
    ],
)
def test_calibration_raises_on_malformed_or_unmapped_rows(tmp_path: Path, mutate, message) -> None:
    """A row the registry cannot place would silently shift every share; it must raise."""

    rows = _fixture_auctions()
    mutate(rows)
    path = _write_auctions(tmp_path / "auctions.csv", rows)
    if message is None:
        # A 13-week bill dated 92 days out on its only auction: the modal term is wrong.
        with pytest.raises(IssuanceCalibrationError, match="13-week bills mostly do not mature"):
            build_auction_calibration(path, simulation_start_date=START)
        return
    with pytest.raises(IssuanceCalibrationError, match=message):
        build_auction_calibration(path, simulation_start_date=START)


def test_calibration_raises_on_missing_columns_empty_or_uncovered_window(tmp_path: Path) -> None:
    """A source that cannot cover the twelve months must not calibrate on part of them."""

    rows = _fixture_auctions()
    missing = _write_auctions(
        tmp_path / "missing.csv", rows, columns=[c for c in AUCTION_REQUIRED_COLUMNS if c != "soma_accepted"]
    )
    with pytest.raises(IssuanceCalibrationError, match="missing columns"):
        build_auction_calibration(missing, simulation_start_date=START)

    empty = _write_auctions(tmp_path / "empty.csv", [rows[0]])
    with pytest.raises(IssuanceCalibrationError, match="no auctions issued"):
        build_auction_calibration(empty, simulation_start_date=START)

    stale = _write_auctions(tmp_path / "stale.csv", [row for row in rows if row["issue_date"] < "2026-06-01"])
    with pytest.raises(IssuanceCalibrationError, match="more than 7 days before"):
        build_auction_calibration(stale, simulation_start_date=START)

    late_start = _write_auctions(tmp_path / "late.csv", rows[1:])
    with pytest.raises(IssuanceCalibrationError, match="after the window start"):
        build_auction_calibration(late_start, simulation_start_date=START)


def test_package_calibration_records_opening_bill_share(tmp_path: Path) -> None:
    """The default target is the opening book's own bill share, measured on the same basis
    as the run's outstanding metrics, so a baseline starts on target rather than jumping."""

    path = _write_auctions(tmp_path / "auctions.csv", _fixture_auctions())
    portfolio = _portfolio(
        [
            _portfolio_row(1, security_type="Fixed", years=28 / 365.25, maturity="2026-07-09", face=200.0),
            _portfolio_row(2, security_type="Fixed", years=2.0, maturity="2027-09-30", face=700.0),
            # Intragovernmental and matured holdings are outside controlled debt.
            _portfolio_row(3, security_type="Fixed", years=0.5, maturity="2026-09-30", face=999.0, holder="TrustFunds"),
            _portfolio_row(4, security_type="TIPS", years=10.0, maturity="2030-01-15", face=80.0),
        ]
    )
    portfolio.loc[3, "AdjustedPrincipal"] = 100.0
    calibration = build_issuance_calibration(
        path,
        simulation_start_date=START,
        source_relative_path="sources/fiscaldata/auctions_query.csv",
        opening_portfolio=portfolio,
        check_calendar=False,
    )
    assert controlled_debt_and_bills(portfolio) == pytest.approx((1000.0, 200.0))
    assert calibration["bill_share_target"] == pytest.approx(0.2)
    assert calibration["source_sha256"]


# --- The rule ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bill_face, expected_bills",
    [
        (150.0, 70.0),  # below target: fill the gap 0.2 * 1100 - 150
        (0.0, 100.0),  # gap larger than the day's issuance: all bills
        (300.0, 0.0),  # above target: no bills, the share drifts down through coupons
    ],
)
def test_bill_amount_fills_toward_target(bill_face: float, expected_bills: float) -> None:
    """Bills are sized on the post-issuance stock, so rollovers keep the share on target."""

    assert bill_issuance_amount(100.0, target=0.2, controlled_debt=1000.0, bill_face=bill_face) == pytest.approx(
        expected_bills
    )


def test_schedule_splits_bills_by_term_and_coupons_by_shares() -> None:
    """The split must close to the day's amount and date each bill in whole weeks, or
    bills would roll on the wrong days and coupons would land in the wrong holder bucket."""

    profile = _rule_profile(0.2)
    schedule, target = _build_bill_share_supply_schedule(
        100.0,
        face_target_mode=True,
        issuance_leg="ordinary_issuance",
        issuance_profile=profile,
        controlled_debt=1000.0,
        controlled_bills=150.0,
        current_date=pd.Timestamp("2026-07-07"),
        pricing=_pricing(),
    )
    assert target == pytest.approx(0.2)
    bills = [item for item in schedule if item["type"] == "Fixed" and item["maturity"] <= 1.0]
    coupons = [item for item in schedule if item not in bills]
    assert sum(item["face_amount"] for item in bills) == pytest.approx(70.0)
    assert sum(item["face_amount"] for item in coupons) == pytest.approx(30.0)
    by_days = {(item["maturity_date"] - pd.Timestamp("2026-07-07")).days: item for item in bills}
    assert sorted(by_days) == [28, 91, 182]
    assert by_days[28]["face_amount"] == pytest.approx(35.0)
    assert by_days[91]["face_amount"] == pytest.approx(21.0)
    for item in bills:
        assert get_security_category_for_prefs("Fixed", item["maturity"], profile) == "bills"
    categories = {
        item["maturity"]: get_security_category_for_prefs(item["type"], item["maturity"], profile)
        for item in coupons
    }
    assert categories == {2.0: "notes", 10.0: "notes", 30.0: "bonds"}
    assert get_security_category_for_prefs("TIPS", 10.0, profile) == "tips"
    assert get_security_category_for_prefs("FRN", 2.0, profile) == "frn"


@pytest.mark.parametrize("kind, sources, target, final", [
    ("nominal", [20, 30], 2, 0.65), ("bill", [13, 17, 26, 52], 4, 0.5),
])
def test_tenor_transfer_changes_only_the_named_public_issuance_weights(kind, sources, target, final):
    profile = _full_registry_profile()
    # Give the two long fixed coupons different weights to expose an equal split.
    coupons = {term["maturity_years"]: term for term in profile["coupon_terms"] if term["security_type"] == "Fixed"}
    coupons[20]["share"] -= 0.02
    coupons[30]["share"] += 0.02

    def allocations(day):
        rows, bill_target = _bill_share_allocations(
            100.0, issuance_profile=profile, controlled_debt=1000.0, controlled_bills=150.0, current_date=day,
        )
        assert bill_target == 0.2
        return {row[0]: row[-1] for row in rows}

    base = allocations("2026-06-21")
    profile["tenor_transfer"] = {
        "kind": kind, "from_tenors": sources, "to_tenor": target,
        "path": [{"date": "2026-06-21", "fraction": 0}, {"date": "2027-06-30", "fraction": final}],
    }
    instrument = "bill" if kind == "bill" else "Fixed"
    for day, fraction in [
        ("2028-03-01", final), ("2026-06-20", 0), ("2026-12-25", final / 2), ("2027-06-30", final),
    ]:
        expected = base.copy()
        for tenor in sources:
            amount = base[instrument, tenor] * fraction
            expected[instrument, tenor] -= amount
            expected[instrument, target] += amount
        actual = allocations(day)
        assert actual == pytest.approx(expected)
        for key in base:
            if key[0] != instrument or key[1] not in [*sources, target]:
                assert actual[key] == base[key]
        assert sum(v for k, v in actual.items() if k[0] == "bill") == pytest.approx(70.0)
        assert sum(actual.values()) == pytest.approx(100.0)


def test_proceeds_amount_overshoots_target_by_at_most_the_bill_discount() -> None:
    """Cash financing sizes proceeds, and the rule treats them as face. Bills issue at a
    discount, so bill face exceeds the rule's amount; the realized share stays within the
    discount of the target rather than drifting."""

    profile = _rule_profile(0.2)
    schedule, _ = _build_bill_share_supply_schedule(
        100.0,
        face_target_mode=False,
        issuance_leg="operating_cash_target_financing",
        issuance_profile=profile,
        controlled_debt=1000.0,
        controlled_bills=150.0,
        current_date=pd.Timestamp("2026-07-07"),
        pricing=_pricing(),
    )
    assert sum(item["proceeds"] for item in schedule) == pytest.approx(100.0)
    bill_face = sum(item["face_amount"] for item in schedule if item["type"] == "Fixed" and item["maturity"] <= 1.0)
    total_face = sum(item["face_amount"] for item in schedule)
    realized = (150.0 + bill_face) / (1000.0 + total_face)
    assert bill_face > 70.0
    # 26-week bills at 4% discount about 2%; a fifth of 70 bn of bills is in them.
    assert realized - 0.2 == pytest.approx(0.0, abs=0.001)


def test_target_path_is_linear_between_dates_and_flat_outside() -> None:
    """Scenarios phase a target in over time; the path must not extrapolate past its ends."""

    path = normalize_target_path(
        [{"date": "2027-01-01", "bill_share_target": 0.2}, {"date": "2027-01-11", "bill_share_target": 0.3}],
        label="path",
    )
    points = [(pd.Timestamp(p["date"]), p["bill_share_target"]) for p in path]
    assert target_for_date(points, "2026-06-01") == pytest.approx(0.2)
    assert target_for_date(points, "2027-01-06") == pytest.approx(0.25)
    assert target_for_date(points, "2028-01-01") == pytest.approx(0.3)
    with pytest.raises(IssuanceCalibrationError, match="strictly increasing"):
        normalize_target_path(
            [{"date": "2027-01-11", "bill_share_target": 0.2}, {"date": "2027-01-01", "bill_share_target": 0.3}],
            label="path",
        )
    with pytest.raises(IssuanceCalibrationError, match="between 0 and 1"):
        normalize_target_path(1.2, label="path")


# --- Engine -----------------------------------------------------------------------------

ENGINE_START = "2026-06-30"
ENGINE_END = "2026-09-30"


def _engine_params(
    tmp_path: Path,
    *,
    profile,
    mode: str,
    rate_shift: float = 0.0,
    start: str = ENGINE_START,
    end: str = ENGINE_END,
    later_fiscal_years: dict | None = None,
    debt_target: float = 1_080.0,
    primary_flow: float = 60.0,
) -> dict:
    periods = build_simulation_calendar(start, end, "daily")
    paths = _build_temp_forecast_inputs(
        tmp_path,
        periods=periods,
        period_start=start,
        period_end=end,
        cbo_public_debt_target_bil=debt_target,
        pre_issuance_controlled_debt_bil=1_000.0,
        base_cash_balance_bil=800.0,
        signed_primary_flow_bil=primary_flow,
        later_fiscal_years=later_fiscal_years,
    )
    params = _minimal_engine_params(paths)
    params["initial_bonds_df"] = _portfolio(
        [
            _portfolio_row(1, security_type="Fixed", years=28 / 365.25, maturity="2026-07-14", face=100.0),
            _portfolio_row(2, security_type="Fixed", years=56 / 365.25, maturity="2026-08-11", face=100.0),
            _portfolio_row(3, security_type="Fixed", years=91 / 365.25, maturity="2026-09-08", face=100.0),
            _portfolio_row(4, security_type="Fixed", years=2.0, maturity="2027-09-30", face=700.0),
        ]
    )
    params["treasury_issuance_profile"] = profile
    params["yield_curve"]["rates"] = [rate + rate_shift for rate in params["yield_curve"]["rates"]]
    params["funding_rule"].update(
        {"mode": mode, "cash_closure_target_bil": 0.0, "validation_floor_bil": -0.000001}
    )
    return params


def _bill_share_by_date(results) -> pd.Series:
    rows = results.attrs["handoff_tables"]["tdcsim_scenario_metrics"]
    return pd.Series({row["date"]: row["outstanding_controlled_bill_share"] for row in rows})


def test_engine_keeps_bill_share_on_target_through_rollovers(tmp_path: Path) -> None:
    """Every opening bill matures inside the window. Fixed gross shares would refinance
    them mostly into coupons; the rule rolls them into bills and holds the share.

    Each opening bill is a tenth of the book and is replaced partly by 13- and 26-week
    bills that settle on the next Thursday, so the share dips between a Tuesday maturity
    and that Thursday. Once the week's bills have settled it is back on target, within
    the bill discount and the coupons still pending until their monthly dates."""

    rule = _engine_params(tmp_path / "rule", profile=_rule_profile(0.3), mode="cbo_operating_cash_target_financing_v1")
    results, _ = run_simulation(rule, ENGINE_START, ENGINE_END, freq="D", scenario_name="baseline")
    share = _bill_share_by_date(results)
    assert len(share) == len(results) - 1
    thursdays = [day for day in share.index if pd.Timestamp(day).weekday() == 3]
    assert len(thursdays) == 13
    assert (share[thursdays] - 0.3).abs().max() < 0.005
    assert share["2026-09-10"] == pytest.approx(0.3, abs=0.005)
    assert (share - 0.3).abs().mean() < 0.01

    fixed = _engine_params(tmp_path / "fixed", profile=_fixed_share_profile(), mode="cbo_operating_cash_target_financing_v1")
    fixed_results, _ = run_simulation(fixed, ENGINE_START, ENGINE_END, freq="D", scenario_name="baseline")
    assert _bill_share_by_date(fixed_results).iloc[-1] < 0.15


def _fixed_share_profile() -> dict:
    return {
        "bills": {"category_cutoff_years": 1.0, "target_percentage_of_remainder": 0.225, "maturities": [0.5], "maturity_distribution": [1.0]},
        "notes": {"category_cutoff_years": 10.0, "target_percentage_of_remainder": 0.55, "maturities": [5.0], "maturity_distribution": [1.0]},
        "bonds": {"category_cutoff_years": 999.0, "target_percentage_of_remainder": 0.225, "maturities": [20.0], "maturity_distribution": [1.0]},
        "remainder_maturity_years": 1.0,
    }


def test_operating_cash_mode_holds_tga_and_puts_rate_costs_in_debt(tmp_path: Path) -> None:
    """Cash financing that waits for the TGA to hit zero makes scenario comparisons depend
    on timing. Holding the TGA on its path makes a costlier scenario show up as more debt,
    with the same cash, every day."""

    mode = "cbo_operating_cash_target_financing_v1"
    base, _ = run_simulation(
        _engine_params(tmp_path / "base", profile=_rule_profile(0.3), mode=mode),
        ENGINE_START, ENGINE_END, freq="D", scenario_name="baseline",
    )
    high, _ = run_simulation(
        _engine_params(tmp_path / "high", profile=_rule_profile(0.3), mode=mode, rate_shift=0.01),
        ENGINE_START, ENGINE_END, freq="D", scenario_name="baseline",
    )
    for results in (base, high):
        running = results.iloc[1:]
        decided = running["IssuanceNeedProceeds"] > 1e-9
        assert decided.any()
        # Cash decided but not yet settled closes the gap exactly: no day is financed twice.
        excess = running["TGA"] + running["PendingIssuanceProceeds"] - running["CBOOperatingCashTarget"]
        assert (excess >= -1e-6).all()
        assert excess[decided].abs().max() < 1e-6
        assert (running["TGA"] >= 0.0).all()
        assert running["CashFinancingProceeds"].sum() == pytest.approx(running["AuctionProceeds"].sum())
        assert running["CBOControlledDebtTargetError"].abs().max() == 0.0
        assert running["DebtDriftFromReference"].iloc[-1] == pytest.approx(
            running["ScenarioControlledDebt"].iloc[-1] - running["CBOControlledDebtReference"].iloc[-1]
        )
    def cash_with_pending(results):
        return results["TGA"].iloc[-1] + results["PendingIssuanceProceeds"].iloc[-1]

    assert cash_with_pending(high) == pytest.approx(cash_with_pending(base), abs=1e-6)
    assert high["ScenarioControlledDebt"].iloc[-1] > base["ScenarioControlledDebt"].iloc[-1] + 0.1


def test_operating_cash_mode_issues_nothing_while_tga_is_above_target(tmp_path: Path) -> None:
    """Surplus cash stays in the TGA until spending draws it back to the target; issuing
    into a surplus would build debt the scenario does not need."""

    params = _engine_params(tmp_path, profile=_rule_profile(0.3), mode="cbo_operating_cash_target_financing_v1")
    params["initial_values"]["tga"] = 900.0
    results, _ = run_simulation(params, ENGINE_START, "2026-07-10", freq="D", scenario_name="baseline")
    running = results.iloc[1:]
    assert (running["TGA"] > running["CBOOperatingCashTarget"] + 1.0).all()
    assert running["AuctionProceeds"].abs().max() == 0.0


def test_operating_cash_mode_fails_on_negative_tga(tmp_path: Path) -> None:
    """A target below zero cannot be met without an overdraft; the run must fail."""

    params = _engine_params(tmp_path, profile=_rule_profile(0.3), mode="cbo_operating_cash_target_financing_v1")
    params["initial_values"]["tga"] = 0.0
    operating_cash = Path(params["baseline_input_paths"]["operating_cash_path_file"])
    frame = pd.read_csv(operating_cash)
    frame["operating_cash_target_bil"] = -5.0
    frame.to_csv(operating_cash, index=False)
    with pytest.raises(RuntimeError, match="TGA-floor financing failed"):
        run_simulation(params, ENGINE_START, "2026-07-10", freq="D", scenario_name="baseline")


def test_runner_row_budget_covers_every_rule_supply_item() -> None:
    """The bounded runner caps portfolio rows up front; a cap sized for five fixed-share
    categories aborts a long rule run partway (it did, 360 days into a 15-month run)."""

    from tdcsim_cbo.runner import _portfolio_row_budget
    from tdc_shared import HOLDER_TYPES

    profile = _rule_profile(0.2)
    params = {"initial_bonds_df": _portfolio([]), "treasury_issuance_profile": profile}
    budget = _portfolio_row_budget(params, start="2026-06-21", end="2027-09-30")
    days = len(pd.date_range("2026-06-21", "2027-09-30", freq="D")) - 1
    items = len(profile["bill_terms"]) + len(profile["coupon_terms"])
    assert budget >= days * items * (len(HOLDER_TYPES) + 1)


# --- Settlement calendar ----------------------------------------------------------------


def _new_issues(portfolio) -> pd.DataFrame:
    issued = portfolio.loc[pd.to_datetime(portfolio["IssueDate"]) > pd.Timestamp(ENGINE_START)].copy()
    issued["IssueDate"] = pd.to_datetime(issued["IssueDate"]).dt.normalize()
    return issued


def _supply_key(row) -> tuple[str, float]:
    years = float(row["OriginalMaturityYears"])
    if row["SecurityType"] == "Fixed" and years <= 1.0:
        return ("bill", round(years * 365.25 / 7.0))
    return (str(row["SecurityType"]), years)


@pytest.mark.parametrize("coupon_shift", [False, True])
def test_securities_settle_only_on_their_calendar_days(tmp_path: Path, coupon_shift: bool) -> None:
    """Treasury settles each security on its own calendar; issuing every security every day
    multiplies portfolio rows and engine time without adding realism."""

    from issuance_calibration import CASH_MANAGEMENT_BILL_WEEKS
    from sim_engine import _fiscal_year_close_dates, _settlement_schedule

    params = _engine_params(tmp_path, profile=_rule_profile(0.3), mode="cbo_operating_cash_target_financing_v1")
    if coupon_shift:
        params["treasury_issuance_profile"]["tenor_transfer"] = {
            "kind": "nominal", "from_tenors": [10, 30], "to_tenor": 2,
            "path": [{"date": ENGINE_START, "fraction": 0.65}],
        }
    results, portfolio = run_simulation(params, ENGINE_START, ENGINE_END, freq="D", scenario_name="baseline")
    profile = params["treasury_issuance_profile"]
    schedule = _settlement_schedule(profile, ENGINE_START, ENGINE_END)
    allowed = {(day, key) for day, keys in schedule.items() for key in keys}
    # All regular securities keep their own dates through the fiscal close.
    closes = _fiscal_year_close_dates(profile, ENGINE_START, ENGINE_END)
    assert closes == [pd.Timestamp("2026-09-30")]
    allowed.add((closes[0], ("bill", CASH_MANAGEMENT_BILL_WEEKS)))
    issued = _new_issues(portfolio)
    assert not issued.empty
    assert results["EarlySettlementProceeds"].abs().max() == 0.0
    for _, row in issued.iterrows():
        assert (row["IssueDate"], _supply_key(row)) in allowed
    # 4-week bills on Tuesdays, 13- and 26-week on Thursdays, 10/30-year on the 15th
    # (2026-08-15 is a Saturday, so the 17th), 2-year on the month's last business day.
    regular = issued.loc[issued["IssueDate"] != pd.Timestamp("2026-09-30")]
    days_by_key = regular.groupby(regular.apply(_supply_key, axis=1))["IssueDate"].apply(set)
    assert {day.weekday() for day in days_by_key[("bill", 4)]} == {1}
    assert {day.weekday() for day in days_by_key[("bill", 13)]} == {3}
    assert pd.Timestamp("2026-08-17") in days_by_key[("Fixed", 10.0)]
    assert days_by_key[("Fixed", 2.0)] == {pd.Timestamp("2026-07-31"), pd.Timestamp("2026-08-31")}


def test_row_growth_is_bounded_by_the_calendar(tmp_path: Path) -> None:
    """Rows per year must scale with settlement events, not with days times securities."""

    from sim_engine import _fiscal_year_close_dates, _settlement_schedule
    from tdc_shared import HOLDER_TYPES

    params = _engine_params(tmp_path, profile=_rule_profile(0.3), mode="cbo_operating_cash_target_financing_v1")
    _, portfolio = run_simulation(params, ENGINE_START, ENGINE_END, freq="D", scenario_name="baseline")
    profile = params["treasury_issuance_profile"]
    schedule = _settlement_schedule(profile, ENGINE_START, ENGINE_END)
    events = sum(len(keys) for day, keys in schedule.items() if day > pd.Timestamp(ENGINE_START))
    # One cash-management bill can settle at each fiscal close.
    events += len(_fiscal_year_close_dates(profile, ENGINE_START, ENGINE_END))
    issued = _new_issues(portfolio)
    assert issued.groupby(["IssueDate", "OriginalMaturityYears"]).ngroups <= events
    assert len(issued) <= events * (len(HOLDER_TYPES) + 1)
    days = len(pd.date_range(ENGINE_START, ENGINE_END)) - 1
    securities = len(FIXTURE_BILL_TERMS) + len(FIXTURE_COUPON_TERMS)
    # Daily issuance would create one item per security per day; the calendar cuts that
    # several-fold (about thirteen-fold for the full eighteen-security mix).
    assert events * 3 < days * securities


def test_pending_amounts_count_as_issued_for_cash_and_bill_share() -> None:
    """A security decided on Monday and settling Thursday must not be decided again on
    Tuesday: pending face counts toward debt and bills, and settlement releases exactly
    what was pending."""

    from sim_engine import _decide_and_settle_pending

    profile = _rule_profile(0.2)
    pending = {("bill", 4.0): ["Fixed", 28 / 365.25, 28, 50.0]}
    settled, early = _decide_and_settle_pending(
        pending,
        need=100.0,
        issuance_profile=profile,
        pre_issuance_position=(1000.0, 150.0),
        due_keys=[],
        projected_tga_without_settlement=500.0,
        current_date=pd.Timestamp("2026-07-06"),
    )
    assert settled == [] and early == 0.0
    # 0.2 x (1000 + 50 pending + 100) - (150 + 50 pending) = 30 of bills, not 70.
    bills = sum(item[3] for key, item in pending.items() if key[0] == "bill")
    assert bills == pytest.approx(50.0 + 30.0)
    assert sum(item[3] for item in pending.values()) == pytest.approx(150.0)

    settled, early = _decide_and_settle_pending(
        pending,
        need=0.0,
        issuance_profile=profile,
        pre_issuance_position=(1000.0, 150.0),
        due_keys=[("bill", 4.0)],
        projected_tga_without_settlement=500.0,
        current_date=pd.Timestamp("2026-07-07"),
    )
    assert early == 0.0
    assert [item[0] for item in settled] == [("bill", 4.0)]
    assert settled[0][-1] == pytest.approx(50.0 + 30.0 * 0.5)


def test_pending_bills_settle_early_rather_than_overdraw_the_tga() -> None:
    """Between settlements the TGA runs below target by what is pending; it must never be
    pushed negative while bills that could settle are waiting."""

    from sim_engine import _decide_and_settle_pending

    pending = {
        ("bill", 13.0): ["Fixed", 91 / 365.25, 91, 40.0],
        ("Fixed", 10.0): ["Fixed", 10.0, None, 25.0],
    }
    settled, early = _decide_and_settle_pending(
        pending,
        need=0.0,
        issuance_profile=_rule_profile(0.2),
        pre_issuance_position=(1000.0, 150.0),
        due_keys=[],
        projected_tga_without_settlement=-10.0,
        current_date=pd.Timestamp("2026-07-06"),
    )
    assert early == pytest.approx(40.0)
    assert [item[0] for item in settled] == [("bill", 13.0)]
    assert list(pending) == [("Fixed", 10.0)]

    # Only when pending bills cannot cover the shortfall do coupons settle early too.
    pending = {
        ("bill", 13.0): ["Fixed", 91 / 365.25, 91, 4.0],
        ("Fixed", 10.0): ["Fixed", 10.0, None, 25.0],
    }
    settled, early = _decide_and_settle_pending(
        pending,
        need=0.0,
        issuance_profile=_rule_profile(0.2),
        pre_issuance_position=(1000.0, 150.0),
        due_keys=[],
        projected_tga_without_settlement=-10.0,
        current_date=pd.Timestamp("2026-07-06"),
    )
    assert early == pytest.approx(29.0)
    assert pending == {}


def test_financing_missing_its_last_auction_redirects_in_time_to_last_bill_terms() -> None:
    from sim_engine import _decide_and_settle_pending

    # With no bills needed by the stock controller, the entire fiscal need would
    # normally go to coupons. These coupon auctions have passed for the year.
    day = pd.Timestamp("2026-09-29")
    pending = {}
    bills = [("bill", 4.0), ("bill", 13.0)]
    settled, early = _decide_and_settle_pending(
        pending, need=90.0, issuance_profile=_rule_profile(0.20),
        pre_issuance_position=(1000.0, 900.0), due_keys=bills,
        projected_tga_without_settlement=500.0, current_date=day,
        last_settlements=dict.fromkeys(bills, day),
    )
    assert early == 0.0 and pending == {}
    assert {key: amount for key, _, _, _, amount in settled} == pytest.approx({bills[0]: 56.25, bills[1]: 33.75})


@pytest.mark.parametrize("passed", [(4,), (52,), ()])
def test_fiscal_close_transfer_never_changes_unnamed_tenors(passed) -> None:
    """Near the fiscal close the coupons' need goes to the bills still auctioning. A
    transfer from 13/17/26/52-week bills to the 4-week must leave the 6- and 8-week
    amounts alone. When the 4-week's last auction has passed, nothing moves: donors keep
    their calibrated amounts rather than spilling the transfer onto unnamed bills."""

    from issuance_calibration import BILL_TERM_WEEKS
    from sim_engine import _decide_and_settle_pending

    day = pd.Timestamp("2027-09-29")
    bills = [("bill", float(weeks)) for weeks in BILL_TERM_WEEKS]
    open_bills = [key for key in bills if key[1] not in passed]
    last = {key: day - pd.Timedelta(days=1) if key[1] in passed else day for key in bills}

    def settle(profile):
        pending = {}
        settled, early = _decide_and_settle_pending(
            pending, need=90.0, issuance_profile=profile,
            pre_issuance_position=(1000.0, 900.0), due_keys=open_bills,
            projected_tga_without_settlement=500.0, current_date=day, last_settlements=last,
        )
        assert early == 0.0 and pending == {}
        return {key: amount for key, _, _, _, amount in settled}

    profile = _full_registry_profile()
    base = settle(profile)
    assert set(base) == set(open_bills)
    profile["tenor_transfer"] = {
        "kind": "bill", "from_tenors": [13, 17, 26, 52], "to_tenor": 4,
        "path": [{"date": "2026-06-21", "fraction": 0}, {"date": "2027-06-30", "fraction": 0.5}],
    }
    shifted = settle(profile)
    assert shifted[("bill", 6.0)] == base[("bill", 6.0)]
    assert shifted[("bill", 8.0)] == base[("bill", 8.0)]
    assert sum(shifted.values()) == pytest.approx(90.0)
    if 4 in passed:
        assert shifted == base
        return
    donors = [key for key in open_bills if key[1] in (13, 17, 26, 52)]
    expected = {**base, **{key: base[key] * 0.5 for key in donors}}
    expected[("bill", 4.0)] += 0.5 * sum(base[key] for key in donors)
    assert shifted == pytest.approx(expected)


def test_transfer_never_takes_a_donor_allocation_below_the_issuance_tolerance() -> None:
    """A donor allocation that would issue keeps an amount that issues. Even the largest
    allowed fraction leaves a dust allocation under the tolerance at which issuance is
    dropped; that donor keeps its calibrated amount for the day, so its auction is never
    cancelled. Larger allocations move the full fraction."""

    from tdc_shared import TGA_FLOOR_TOLERANCE

    profile = _rule_profile(0.2)
    profile["tenor_transfer"] = {
        "kind": "nominal", "from_tenors": [10, 30], "to_tenor": 2,
        "path": [{"date": "2026-06-21", "fraction": MAX_TENOR_TRANSFER_FRACTION}],
    }
    dust = 50.0 * TGA_FLOOR_TOLERANCE
    allocations = [
        (("Fixed", 2.0), "Fixed", 2.0, None, 10.0),
        (("Fixed", 10.0), "Fixed", 10.0, None, dust),
        (("Fixed", 30.0), "Fixed", 30.0, None, 20.0),
    ]
    shifted = {item[0]: item[-1] for item in transfer_tenor_allocations(allocations, profile, "2026-08-03")}
    assert shifted[("Fixed", 10.0)] == dust
    assert shifted[("Fixed", 30.0)] == pytest.approx(20.0 * (1.0 - MAX_TENOR_TRANSFER_FRACTION))
    assert shifted[("Fixed", 30.0)] > TGA_FLOOR_TOLERANCE
    assert shifted[("Fixed", 2.0)] == pytest.approx(10.0 + 20.0 * MAX_TENOR_TRANSFER_FRACTION)
    assert sum(shifted.values()) == pytest.approx(30.0 + dust)


def test_fiscal_close_need_goes_to_a_cash_management_bill_when_open_bills_have_no_weight() -> None:
    """All calibrated bill weight is on the 4-week bill. After its last auction before the
    fiscal close only the 13-week bill, with zero weight, still settles; spreading the
    stranded need by weight would divide by zero, and giving it to the 13-week would change
    a tenor the calibration never issues. It goes to a cash-management bill on the close."""

    from sim_engine import _CASH_MANAGEMENT_BILL_KEY, _decide_and_settle_pending

    day = pd.Timestamp("2026-09-30")
    profile = engine_rule_profile(
        target_path=[{"date": None, "bill_share_target": 0.2}],
        bill_terms=[{"weeks": 4, "share": 1.0}, {"weeks": 13, "share": 0.0}, {"weeks": 26, "share": 0.0}],
        coupon_terms=FIXTURE_COUPON_TERMS, settlement_calendar=FIXTURE_SETTLEMENT_CALENDAR,
    )
    thirteen = ("bill", 13.0)
    last = {("bill", 4.0): day - pd.Timedelta(days=1), thirteen: day, ("bill", 26.0): day - pd.Timedelta(days=1)}
    pending = {}
    settled, early = _decide_and_settle_pending(
        pending, need=90.0, issuance_profile=profile,
        pre_issuance_position=(1000.0, 900.0), due_keys=[thirteen],
        projected_tga_without_settlement=500.0, current_date=day, last_settlements=last,
        fiscal_close_today=True,
    )
    assert early == 0.0 and pending == {}
    assert {key: amount for key, _, _, _, amount in settled} == pytest.approx({_CASH_MANAGEMENT_BILL_KEY: 90.0})


def _reopening_calendar_params(tmp_path: Path, fraction: float) -> dict:
    """The fixture securities on the registry calendar: 10- and 30-year bonds are new in
    August and reopened in July and September, so the book opens with their May issues."""

    calendar = {
        **FIXTURE_SETTLEMENT_CALENDAR,
        "coupons": [
            entry for entry in SETTLEMENT_CALENDAR["coupons"]
            if entry["kind"] == "nominal" and entry["tenor_years"] in {2, 10, 30}
        ],
    }
    profile = engine_rule_profile(
        target_path=[{"date": None, "bill_share_target": 0.3}],
        bill_terms=FIXTURE_BILL_TERMS, coupon_terms=FIXTURE_COUPON_TERMS, settlement_calendar=calendar,
        tenor_transfer={
            "kind": "nominal", "from_tenors": [10, 30], "to_tenor": 2,
            "path": [{"date": ENGINE_START, "fraction": fraction}],
        },
    )
    # A deficit large enough that the bond auctions draw need in every month.
    params = _engine_params(
        tmp_path, profile=profile, mode="cbo_operating_cash_target_financing_v1", primary_flow=300.0,
    )
    opening = params["initial_bonds_df"]
    may_issues = _portfolio([
        _portfolio_row(5, security_type="Fixed", years=10.0, maturity="2036-05-15", face=50.0),
        _portfolio_row(6, security_type="Fixed", years=30.0, maturity="2056-05-15", face=50.0),
    ])
    may_issues["IssueDate"] = pd.Timestamp("2026-05-15")
    params["initial_bonds_df"] = pd.concat([opening, may_issues], ignore_index=True)
    return params


def test_transfer_keeps_donor_auctions_so_reopenings_follow_the_latest_issue(tmp_path: Path) -> None:
    """A reopening sells more of the tenor's latest new issue. A transfer that cancelled
    the August bond auctions would leave September reopening the May issues. A fraction
    of 0.9999999999999999 leaves each donor a residual below the issuance tolerance, which
    cancels those auctions as surely as 1 does, so fractions above 0.99 are rejected; at
    the largest fraction allowed each auction is still held and September reopens August."""

    for fraction in (1.0, 0.9999999999999999, float(np.nextafter(MAX_TENOR_TRANSFER_FRACTION, 1.0))):
        with pytest.raises(IssuanceCalibrationError, match="at most 0.99"):
            _reopening_calendar_params(tmp_path / "full", fraction)
    params = _reopening_calendar_params(tmp_path / "partial", MAX_TENOR_TRANSFER_FRACTION)
    _, portfolio = run_simulation(params, ENGINE_START, ENGINE_END, freq="D", scenario_name="baseline")
    issued = _new_issues(portfolio)
    for years, may, august in [(10.0, "2036-05-15", "2036-08-15"), (30.0, "2056-05-15", "2056-08-15")]:
        rows = issued.loc[issued["SecurityType"].eq("Fixed") & issued["OriginalMaturityYears"].sub(years).abs().lt(0.5)]
        maturity_by_month = rows.groupby(rows["IssueDate"].dt.month)["MaturityDate"].apply(
            lambda dates: set(pd.to_datetime(dates).dt.normalize())
        )
        assert maturity_by_month[7] == {pd.Timestamp(may)}
        assert maturity_by_month[8] == {pd.Timestamp(august)}
        assert maturity_by_month[9] == {pd.Timestamp(august)}


def test_tga_returns_to_target_when_everything_pending_settles(tmp_path: Path) -> None:
    """The TGA dips below target only by cash that is decided and waiting; once a quiet
    spell lets every balance settle, it is back on target, and it never goes negative."""

    params = _engine_params(tmp_path, profile=_rule_profile(0.3), mode="cbo_operating_cash_target_financing_v1")
    results, _ = run_simulation(params, ENGINE_START, ENGINE_END, freq="D", scenario_name="baseline")
    running = results.iloc[1:]
    assert (running["TGA"] >= 0.0).all()
    gap = running["CBOOperatingCashTarget"] - running["TGA"]
    assert gap.max() > 1.0
    assert (gap - running["PendingIssuanceProceeds"]).abs().max() < 1e-6
    # With an all-bill target and the deficit stopped after July, the only later need is
    # Tuesday 2026-08-04's rollover, whose bills all settle by Thursday 08-06; by Friday
    # nothing is pending and the TGA is back on target.
    quiet = _engine_params(tmp_path / "quiet", profile=_rule_profile(1.0), mode="cbo_operating_cash_target_financing_v1")
    primary = Path(quiet["baseline_input_paths"]["primary_deficit_path_file"])
    frame = pd.read_csv(primary)
    frame.loc[pd.to_datetime(frame["period_end"]) > pd.Timestamp("2026-07-31"), "primary_deficit_bil"] = 0.0
    frame.to_csv(primary, index=False)
    quiet_results, _ = run_simulation(quiet, ENGINE_START, "2026-08-07", freq="D", scenario_name="baseline")
    assert quiet_results.loc["2026-08-04", "IssuanceNeedProceeds"] > 1.0
    last = quiet_results.iloc[-1]
    assert last["PendingIssuanceProceeds"] == pytest.approx(0.0, abs=1e-9)
    assert last["TGA"] == pytest.approx(last["CBOOperatingCashTarget"], abs=1e-6)


def test_calendar_redirection_keeps_fiscal_year_end_tga_equal_across_scenarios(tmp_path: Path) -> None:
    """Scenario comparisons use fiscal-year-end stocks and TRC includes the TGA. Pending
    cash that differs between scenarios at a fiscal-year end would leak into those
    differences. The calendar redirects the funding in time to hold the same TGA
    closing balance across issuance mixes."""

    mode = "cbo_operating_cash_target_financing_v1"
    runs = {}
    for target in (0.2, 0.4):
        params = _engine_params(tmp_path / str(target), profile=_rule_profile(target), mode=mode)
        runs[target], _ = run_simulation(params, ENGINE_START, ENGINE_END, freq="D", scenario_name="baseline")
    fiscal_year_end = pd.Timestamp("2026-09-30")
    for results in runs.values():
        row = results.loc[fiscal_year_end]
        assert row["PendingIssuanceProceeds"] == pytest.approx(0.0, abs=1e-9)
        assert row["CashManagementBillProceeds"] > 0.0
        assert row["TGA"] == pytest.approx(row["CBOOperatingCashTarget"], abs=1e-6)
        # The cash-management bill covers the newly stranded need. Scheduled coupon
        # auctions can still settle their regular balances on the close.
        assert row["CashManagementBillProceeds"] <= row["IssuanceNeedProceeds"] + 1e-9
    assert runs[0.2].loc[fiscal_year_end, "TGA"] == pytest.approx(runs[0.4].loc[fiscal_year_end, "TGA"], abs=1e-6)
    assert runs[0.2].loc[fiscal_year_end, "ScenarioControlledDebt"] != pytest.approx(
        runs[0.4].loc[fiscal_year_end, "ScenarioControlledDebt"]
    )


# --- Review follow-ups -------------------------------------------------------------------


def _full_registry_profile(target: float = 0.2) -> dict:
    from issuance_calibration import BILL_TERM_WEEKS, COUPON_TENORS

    coupons = [(kind, tenor) for kind, tenors in COUPON_TENORS.items() for tenor in tenors]
    return engine_rule_profile(
        target_path=[{"date": None, "bill_share_target": target}],
        bill_terms=[{"weeks": weeks, "share": 1.0 / len(BILL_TERM_WEEKS)} for weeks in BILL_TERM_WEEKS],
        coupon_terms=[{"kind": kind, "tenor_years": tenor, "share": 1.0 / len(coupons)} for kind, tenor in coupons],
        settlement_calendar=SETTLEMENT_CALENDAR,
    )


def test_month_ends_and_holidays_roll_forward_on_the_fedwire_calendar() -> None:
    """Treasury settles a month-end issue on the next business day when the month end is
    not one; the auction file shows 2-year notes issued 2025-09-02, 2025-12-01,
    2026-03-02 and 2026-06-01. Business days are Fedwire's: open on the Friday before a
    Saturday holiday, closed on the Monday after a Sunday holiday."""

    from sim_engine import _settlement_schedule

    assert is_fedwire_business_day("2026-07-03")  # July 4 is a Saturday
    assert is_fedwire_business_day("2027-12-31")  # New Year's Day 2028 is a Saturday
    assert not is_fedwire_business_day("2027-07-05")  # July 4 is a Sunday
    assert not is_fedwire_business_day("2026-11-26")  # Thanksgiving

    schedule = _settlement_schedule(_full_registry_profile(), "2025-08-01", "2027-12-31")
    two_year = sorted(day for day, keys in schedule.items() if ("Fixed", 2.0) in keys)
    for observed in ("2025-09-02", "2025-12-01", "2026-03-02", "2026-06-01"):
        assert pd.Timestamp(observed) in two_year
    assert pd.Timestamp("2026-11-02") in two_year  # 2026-10-31 is a Saturday
    assert pd.Timestamp("2027-06-01") in two_year  # 2027-05-31 is Memorial Day
    assert pd.Timestamp("2027-12-31") in two_year  # open under Fedwire
    assert pd.Timestamp("2026-10-30") not in two_year
    thursday_bills = {day for day, keys in schedule.items() if ("bill", 13.0) in keys}
    assert pd.Timestamp("2026-11-27") in thursday_bills  # Thanksgiving Thursday rolls to Friday
    assert pd.Timestamp("2026-11-26") not in thursday_bills


def test_fiscal_year_close_settles_on_the_last_business_day_and_the_weekend_is_still(tmp_path: Path) -> None:
    """When September 30 is a Saturday or Sunday (2028, 2029, 2034, 2035) the books close
    on Friday. Only a cash-management bill can finance the gap left after the last
    regular bill auction. Nothing settles, pays or moves cash over the weekend."""

    from issuance_calibration import CASH_MANAGEMENT_BILL_WEEKS, bill_days, bill_maturity
    from sim_engine import _fiscal_year_close_dates, _settlement_schedule

    profile = _full_registry_profile()
    closes = _fiscal_year_close_dates(profile, "2028-06-01", "2035-12-31")
    assert [day.date().isoformat() for day in closes][:2] == ["2028-09-29", "2029-09-28"]
    assert all(is_fedwire_business_day(day) for day in closes)

    # Run the mechanics on a Saturday month end inside a fixture window: move the close
    # month to October, whose last day in 2026 is a Saturday.
    rule = _rule_profile(0.3)
    rule["settlement_calendar"] = {**rule["settlement_calendar"], "fiscal_year_close": [
        {"month": 10, "day_of_month": "last_business_day"}
    ]}
    params = _engine_params(
        tmp_path,
        profile=rule,
        mode="cbo_operating_cash_target_financing_v1",
        end="2026-11-17",
        later_fiscal_years={2027: (1_200.0, 70.0)},
    )
    results, portfolio = run_simulation(params, ENGINE_START, "2026-11-17", freq="D", scenario_name="baseline")
    close = results.loc["2026-10-30"]
    assert pd.Timestamp("2026-10-30").weekday() == 4
    assert close["PendingIssuanceProceeds"] == pytest.approx(0.0, abs=1e-9)
    assert close["CashManagementBillProceeds"] > 0.0
    assert close["TGA"] == pytest.approx(close["CBOOperatingCashTarget"], abs=1e-6)
    for weekend in ("2026-10-31", "2026-11-01"):
        day = results.loc[weekend]
        assert day["NewDebtIssued"] == 0.0 and day["IssuanceNeedProceeds"] == 0.0
        assert day["PrincipalPaid_Bonds"] == 0.0 and day["InterestPaid_Bonds"] == 0.0
        assert day["TGA"] == close["TGA"] and day["PendingIssuanceProceeds"] == 0.0
    issued = pd.to_datetime(portfolio["IssueDate"])
    assert all(is_fedwire_business_day(day) for day in issued[issued > pd.Timestamp(ENGINE_START)])
    assert results["EarlySettlementProceeds"].eq(0.0).all()
    regular = _settlement_schedule(rule, ENGINE_START, "2026-11-17")
    cmb_face = 0.0
    for row in portfolio.loc[issued > pd.Timestamp(ENGINE_START)].itertuples():
        if row.IssueDate == pd.Timestamp("2026-10-30") and round(row.OriginalMaturityYears * 365.25) <= bill_days(CASH_MANAGEMENT_BILL_WEEKS) + 3:
            assert row.Status == "Matured"
            assert row.MaturityDate.date() == bill_maturity(row.IssueDate.date(), CASH_MANAGEMENT_BILL_WEEKS)
            assert row.IssueAmortizationPerDay == pytest.approx(
                (row.FaceValue - row.IssueProceeds) / (row.MaturityDate - row.IssueDate).days
            )
            cmb_face += float(row.FaceValue)
            continue
        key = (
            ("bill", round(row.OriginalMaturityYears * 365.25 / 7))
            if row.OriginalMaturityYears <= 1.0
            else (row.SecurityType, row.OriginalMaturityYears)
        )
        assert key in regular[row.IssueDate]
    cmb_due = pd.Timestamp(bill_maturity(pd.Timestamp("2026-10-30").date(), CASH_MANAGEMENT_BILL_WEEKS))
    assert cmb_face > close["CashManagementBillProceeds"]
    assert results.loc[cmb_due, "PrincipalPaid_Bonds"] >= cmb_face - 1e-9


def test_an_event_may_not_switch_the_issuance_rule_mid_run(tmp_path: Path) -> None:
    """Calendar settlement and pending balances are set up from the opening rule; an
    event that swaps in fixed shares would strand pending issuance."""

    params = _engine_params(tmp_path, profile=_rule_profile(0.3), mode="cbo_operating_cash_target_financing_v1")
    params["events"] = [
        {"date": "2026-07-15", "actions": [{"parameter_path": "treasury_issuance_profile", "new_value": _fixed_share_profile()}]}
    ]
    with pytest.raises(ValueError, match="issuance rule changed during the run"):
        run_simulation(params, ENGINE_START, ENGINE_END, freq="D", scenario_name="baseline")


def test_reference_mode_row_budget_covers_both_daily_legs(tmp_path: Path) -> None:
    """The reference closure can issue a debt-path leg and a TGA-floor leg on the same
    day. Here a note matures every day, so the debt path calls for a reference leg each
    day and the bill discount leaves the TGA short, calling for a floor leg too; with
    fourteen securities across eligible holders, an issuance cap sized for one leg is exceeded."""

    from issuance_calibration import BILL_TERM_WEEKS, COUPON_TENORS
    from tdc_shared import HOLDER_TYPES
    from tdcsim_cbo.runner import _portfolio_row_budget

    # Every bill term and every nominal coupon (TIPS and FRN need curves this fixture lacks).
    profile = engine_rule_profile(
        target_path=[{"date": None, "bill_share_target": 0.3}],
        bill_terms=[{"weeks": weeks, "share": 1.0 / len(BILL_TERM_WEEKS)} for weeks in BILL_TERM_WEEKS],
        coupon_terms=[
            {"kind": "nominal", "tenor_years": tenor, "share": 1.0 / len(COUPON_TENORS["nominal"])}
            for tenor in COUPON_TENORS["nominal"]
        ],
        settlement_calendar={
            "fiscal_year_close": SETTLEMENT_CALENDAR["fiscal_year_close"],
            "bills": SETTLEMENT_CALENDAR["bills"],
            "coupons": [entry for entry in SETTLEMENT_CALENDAR["coupons"] if entry["kind"] == "nominal"],
        },
    )
    end = "2026-07-30"
    params = _engine_params(
        tmp_path,
        profile=profile,
        mode="cbo_debt_reference_plus_tga_floor_financing_v1",
        debt_target=1_080.0,
        primary_flow=-70.0,
    )
    # Each day a bill and a note mature in the target proportion, so both legs split
    # across bills and coupons; the opening book sits on the 30% target.
    maturing = []
    for day in range(1, 31):
        maturity = (pd.Timestamp(ENGINE_START) + pd.Timedelta(days=day)).date().isoformat()
        maturing.append(_portfolio_row(100 + day, security_type="Fixed", years=91 / 365.25, face=6.0, maturity=maturity))
        maturing.append(_portfolio_row(200 + day, security_type="Fixed", years=2.0, face=14.0, maturity=maturity))
    params["initial_bonds_df"] = _portfolio(
        [
            _portfolio_row(1, security_type="Fixed", years=182 / 365.25, maturity="2026-11-30", face=120.0),
            _portfolio_row(2, security_type="Fixed", years=2.0, maturity="2027-09-30", face=280.0),
            *maturing,
        ]
    )
    # A small surplus offsets the coupon and discount cash so both legs persist daily.
    params["initial_values"]["tga"] = 0.0
    shares = {"bills_pct": 0.25, "notes_pct": 0.25, "bonds_pct": 0.25}
    params["sector_preferences"] = {
        holder: (shares if holder in {"Banks", "CB", "Foreign", "Private"} else {"bills_pct": 0.0, "notes_pct": 0.0, "bonds_pct": 0.0})
        for holder in ("Banks", "CB", "Foreign", "Private", "FedInternal", "TrustFunds")
    }
    split = {"domestic_nonbank_deposit_funded": 0.5, "mmf_cash_fund_route": 0.5}
    params["sector_preferences"]["__private_subbucket_shares__"] = {
        category: dict(split) for category in ("bills", "notes", "bonds")
    }
    results, portfolio = run_simulation(params, ENGINE_START, end, freq="D", scenario_name="baseline")
    # Fiscal flows fall on business days, so the surplus that keeps both legs going does
    # too; the TGA starts at zero and the floor leg starts in the second week.
    running = results.loc["2026-07-06":]
    running = running[[is_fedwire_business_day(day) for day in running.index]]
    assert (running["CashFinancingProceeds"] > 0.0).mean() > 0.9
    assert (running["NewDebtIssued"] > running["CashFinancingFaceIssued"] + 1.0).mean() > 0.9
    rows = len(portfolio)
    # Compare with the conservative single-leg issuance allowance. This fixture has no
    # Fed stock target, so its issued rows cannot use the allowance for Fed transfers.
    one_leg_per_period = (len(BILL_TERM_WEEKS) + len(COUPON_TENORS["nominal"])) * (len(HOLDER_TYPES) + 1)
    new_rows_by_day = pd.to_datetime(portfolio["IssueDate"]).value_counts()
    assert new_rows_by_day.loc[running.index[running["CashFinancingProceeds"] > 0.0]].max() > one_leg_per_period
    assert rows <= _portfolio_row_budget(params, start=ENGINE_START, end=end)


def test_controlled_debt_measures_raise_on_rows_they_cannot_classify() -> None:
    """A Fixed row without an original maturity is not known to be a bill, and a TIPS
    row without adjusted principal is not worth its face; guessing either moves the
    bill share the rule steers by."""

    from issuance_calibration import bill_mask, debt_base

    fixed = _portfolio([_portfolio_row(1, security_type="Fixed", years=0.5, maturity="2026-12-01", face=10.0)])
    fixed["OriginalMaturityYears"] = float("nan")
    with pytest.raises(IssuanceCalibrationError, match="no original maturity"):
        bill_mask(fixed)
    tips = _portfolio([_portfolio_row(1, security_type="TIPS", years=10.0, maturity="2030-01-15", face=10.0)])
    tips["AdjustedPrincipal"] = float("nan")
    with pytest.raises(IssuanceCalibrationError, match="no adjusted principal"):
        debt_base(tips)


def _closing(**values) -> dict:
    row = {
        "TGA": 900.0,
        "PendingIssuanceProceeds": 100.0,
        "CBOOperatingCashTarget": 1000.0,
        "IssuanceNeedProceeds": 20.0,
        "AuctionProceeds": 30.0,
        "FedRolloverProceeds": 0.0,
        "FedRolloverCashSizingDifference": 0.0,
    }
    row.update(values)
    return row


@pytest.mark.parametrize(
    "bridge, closing, message",
    [
        ({"funding_mode": "cbo_public_debt_target", "target_error_bil": 0.5}, _closing(), "missed the CBO debt target"),
        (
            {"funding_mode": "cbo_debt_reference_plus_tga_floor_financing_v1", "debt_drift_from_reference_bil": -1.0},
            _closing(),
            "fell below the CBO debt reference",
        ),
        ({"funding_mode": "cbo_operating_cash_target_financing_v1"}, _closing(TGA=890.0), "off its operating-cash target"),
        (
            {"funding_mode": "cbo_operating_cash_target_financing_v1"},
            _closing(PendingIssuanceProceeds=95.0, TGA=905.0),
            "pending issuance identity",
        ),
    ],
)
def test_period_close_rejects_each_modes_violation(bridge, closing, message) -> None:
    """Each funding mode's closure rule fails the period that breaks it. The opening
    pending of 110 plus a need of 20 less 30 settled leaves 100 pending."""

    from tdcsim_cbo.bounded_output import BoundedEvidenceError, _validate_funding_mode_close

    opening = {"PendingIssuanceProceeds": 110.0}
    _validate_funding_mode_close({"funding_mode": "cbo_operating_cash_target_financing_v1"}, _closing(), opening)
    with pytest.raises(BoundedEvidenceError, match=message):
        _validate_funding_mode_close(bridge, closing, opening)


@pytest.mark.parametrize(
    "column, value, message",
    [
        ("DebtDriftFromReference", 5.0, "debt drift identity"),
        ("CashFinancingProceeds", 1.0, "all issuance is operating-cash financing"),
        ("CBOControlledDebtTargetError", 1.0, "binding CBO debt target error"),
        ("PendingIssuanceProceeds", 7.0, "pending issuance identity"),
        ("EarlySettlementProceeds", -1.0, "must be nonnegative"),
    ],
)
def test_operating_cash_results_verifier_rejects_each_broken_claim(tmp_path: Path, column, value, message) -> None:
    """The verifier recomputes the operating-cash claims from a real run's results; each
    tampered column must fail with its own reason."""

    from tdcsim_cbo.verifier import VerificationError, _verify_operating_cash_financing_results

    params = _engine_params(tmp_path, profile=_rule_profile(0.3), mode="cbo_operating_cash_target_financing_v1")
    results, _ = run_simulation(params, ENGINE_START, "2026-07-20", freq="D", scenario_name="baseline")
    _verify_operating_cash_financing_results(results)
    tampered = results.copy()
    row = tampered.index[5]
    tampered.loc[row, column] = (tampered.loc[row, column] + value) if column != "EarlySettlementProceeds" else value
    with pytest.raises(VerificationError, match=message):
        _verify_operating_cash_financing_results(tampered)


def test_controlled_debt_and_bills_do_not_depend_on_row_order():
    # The package verifier rebuilds the calibration from the written opening book, whose
    # rows may be ordered differently from the builder's frame; the recorded bill share
    # must rebuild bit for bit, so the sums cannot depend on order.
    import numpy as np
    import pandas as pd

    from issuance_calibration import controlled_debt_and_bills

    rng = np.random.default_rng(7)
    n = 400
    frame = pd.DataFrame({
        "Status": "Active",
        "SecurityType": "Fixed",
        "HolderType": "Banks",
        "OriginalMaturityYears": np.where(np.arange(n) % 3 == 0, 0.5, 5.0),
        "FaceValue": rng.uniform(1e-6, 1e3, n) * 10.0 ** rng.integers(-3, 3, n),
        "AdjustedPrincipal": np.nan,
    })
    expected = controlled_debt_and_bills(frame)
    for seed in range(5):
        assert controlled_debt_and_bills(frame.sample(frac=1, random_state=seed)) == expected
