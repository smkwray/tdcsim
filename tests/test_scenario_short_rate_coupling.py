"""Supply scenarios must reach the explicit 13-week quote and FRN reset path."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(directory))

from bill_quote_basis import discount_rate_to_investment_rate  # noqa: E402
from tdcsim_cbo.compiler import _apply_overrides  # noqa: E402
from tdcsim_cbo.transforms.rates import apply_cbo_bill_quote_shock  # noqa: E402
from write_scenario_family import family_scenarios  # noqa: E402


def _write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _inputs(root):
    base_rate = discount_rate_to_investment_rate(0.03281, 91)
    _write(root / "tdcsim_yield_curve_surface.csv", [
        {"curve_date": "2026-04-01", "tenor_years": t,
         "nominal_rate": base_rate * 100, "nominal_rate_decimal": base_rate}
        for t in (1 / 12, 0.25, 0.5, 1, 2, 5, 10, 30)
    ])
    _write(root / "tdcsim_macro_forecast_path.csv", [{
        "scenario_id": "baseline", "period_start": "2026-04-01", "period_end": "2026-06-30",
        "cbo_3m_tbill_rate_pct": 3.281, "cbo_10y_treasury_rate_pct": 4.093,
        "cbo_cpi_u_index": 330.708,
    }])
    _write(root / "tdcsim_frn_rate_path.csv", [{
        "period_start": "2026-06-21", "period_end": "2026-06-22",
        "benchmark_rate_decimal": base_rate, "auction_high_rate_decimal": base_rate,
        "money_market_yield_decimal": base_rate, "day_count_basis": 360,
        "lockout_business_days": 2, "spread_treatment": "add_security_fixed_spread_decimal",
    }])
    return base_rate


def _override(short):
    return {"mode": "key_rate_bp", "interpolation": "log_tenor_linear", "shocks": [
        {"tenor_years": 1.0, "shock_bp": short},
        {"tenor_years": 2.0, "shock_bp": 0.0},
        {"tenor_years": 10.0, "shock_bp": -25.0},
    ]}


class TestScenarioShortRateCoupling(unittest.TestCase):
    def test_quote_conversion_preserves_basis_and_zero_identity(self):
        original = [{"cbo_3m_tbill_rate_pct": "3.281", "source_role": "official_source"}]
        self.assertEqual(apply_cbo_bill_quote_shock(original, 0), original)
        for shock in (-15.0, 10.0):
            with self.subTest(shock=shock):
                changed = apply_cbo_bill_quote_shock(original, shock)[0]
                equivalent = discount_rate_to_investment_rate(float(changed["cbo_3m_tbill_rate_pct"]) / 100, 91)
                self.assertAlmostEqual(equivalent - discount_rate_to_investment_rate(0.03281, 91), shock / 10000, places=14)

    def test_missing_macro_quote_preserves_curve_fallback(self):
        # The engine uses the shocked nominal surface when an explicit quote is absent.
        rows = [{"source_role": "original"}, {"cbo_3m_tbill_rate_pct": ""},
                {"cbo_3m_tbill_rate_pct": "NaN"}]
        self.assertEqual(apply_cbo_bill_quote_shock(rows, 10), rows)

    def test_compiler_reaches_bill_price_and_frn_with_same_curve_change(self):
        import pandas as pd
        from sim_engine import _quote_supply_item

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_rate = _inputs(root)
            before_frn = _rows(root / "tdcsim_frn_rate_path.csv")[0]
            changed = _apply_overrides(root, None, {
                "nominal_yield_curve": _override(10),
                "frn_benchmark": {"mode": "parallel_bp", "shock_bp": 10},
            }, {"frn_benchmark": "independent_explicit_path", "tips_real_yield": "independent_explicit_path"})
            self.assertEqual(changed, {"tdcsim_yield_curve_surface.csv", "tdcsim_macro_forecast_path.csv", "tdcsim_frn_rate_path.csv"})
            macro = _rows(root / "tdcsim_macro_forecast_path.csv")[0]
            frn = _rows(root / "tdcsim_frn_rate_path.csv")[0]
            self.assertAlmostEqual(float(frn["benchmark_rate_decimal"]), base_rate + 0.001, places=11)
            for key in ("period_start", "period_end", "day_count_basis", "lockout_business_days", "spread_treatment"):
                self.assertEqual(frn[key], before_frn[key])
            self.assertEqual(float(macro["cbo_10y_treasury_rate_pct"]), 4.093)
            self.assertEqual(float(macro["cbo_cpi_u_index"]), 330.708)
            curve = _rows(root / "tdcsim_yield_curve_surface.csv")
            pricing = {
                "tips_real_curve_years": [], "tips_real_curve_rates": [],
                "current_yield_curve_years": [float(row["tenor_years"]) for row in curve],
                "current_yield_curve_rates": [float(row["nominal_rate_decimal"]) for row in curve],
                "yield_interpolation_method": "pchip", "yield_floor_zero": False,
                "evaluated_nominal_shock": None, "cbo_funding_mode": True,
                "cbo_inputs": {"macro_forecast": pd.DataFrame([macro])}, "cbo_scenario_id": "baseline",
            }
            issue = _quote_supply_item("Fixed", 91 / 365, 100,
                face_target_mode=True, issuance_leg="public", current_date=pd.Timestamp("2026-06-22"),
                bill_term_days=91, pricing=pricing)
            # Independent Treasury identity: P = 1 / (1 + investment_yield * n/365).
            expected_price = 1 / (1 + (base_rate + 0.001) * 91 / 365)
            self.assertAlmostEqual(issue["issue_price_ratio"], expected_price, places=12)

    def test_baseline_and_long_only_roles_keep_macro_and_frn_bytes(self):
        for overrides in ({}, {"nominal_yield_curve": _override(0)}):
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _inputs(root)
                before = {name: (root / name).read_bytes() for name in (
                    "tdcsim_macro_forecast_path.csv", "tdcsim_frn_rate_path.csv")}
                changed = _apply_overrides(root, None, overrides, {})
                for name, payload in before.items():
                    self.assertEqual((root / name).read_bytes(), payload)
                    self.assertNotIn(name, changed)

    def test_issuance_menu_v2_pins_roles_controls_and_curve_response(self):
        # This is the registered menu contract, not a replacement for the v1 pin.
        # A deliberately different opening share catches hard-coded bill targets.
        opening = 0.23
        expected = {
            "bills_5": (0.05, None, None, None, (21.2112, 9.9698, -3.2417, -15.1760, -29.1470)),
            "bills_3_targeted": (0.03, [7, 20], 2, 0.40, (12.7295, 5.9832, -3.4635, -16.2139, -31.1406)),
            "bills_2_five_year": (0.02, [20, 30], 5, 0.35, (8.4863, 3.9888, -4.5063, -21.0958, -40.5166)),
            "long_to_two": (0.0, [20, 30], 2, 0.35, (0.0, 0.0, -3.4250, -16.0340, -30.7949)),
            "targeted_to_two": (0.0, [7, 20], 2, 0.40, (0.0, 0.0, -1.5762, -7.3789, -14.1720)),
            "bills_minus_2": (-0.02, [20, 30], 2, 0.35, (-8.4863, -3.9888, -2.2620, -10.5894, -20.3380)),
            "bills_minus_3": (-0.03, [20, 30], 2, 0.50, (-12.7295, -5.9832, -3.3155, -15.5214, -29.8105)),
            "bills_minus_5": (-0.05, [20, 30], 2, 0.50, (-21.2158, -9.9719, -2.2182, -10.3843, -19.9441)),
        }
        family = json.loads((ROOT / "scenarios/issuance_menu_v2.json").read_text())
        self.assertEqual(family["family_id"], "issuance_menu_v2")
        self.assertEqual(family["funding_closure_mode"], "cbo_operating_cash_target_financing_v1")
        self.assertTrue(family["export_holder_stocks"])
        roles = ["baseline", *expected]
        self.assertEqual([item["role"] for item in family["scenarios"]], roles)
        baseline = SimpleNamespace(package_id="test", package_sha256="1" * 64,
            manifest_sha256="2" * 64, attestation=SimpleNamespace(sha256="3" * 64))
        with patch("write_scenario_family.baseline_holder_shares", return_value={}), \
             patch("write_scenario_family.baseline_bill_share", return_value=opening):
            written = family_scenarios(baseline, family)
        self.assertEqual(list(written), [f"{i:02d}_{role}.json" for i, role in enumerate(roles)])
        self.assertEqual(written["00_baseline.json"]["overrides"], {})
        tenors = [1 / 12, 0.25, 0.5, 1, 2, 5, 10, 20, 30]
        for index, (role, (delta, donors, recipient, fraction, rates)) in enumerate(expected.items(), 1):
            with self.subTest(role=role):
                item = family["scenarios"][index]
                scenario = written[f"{index:02d}_{role}.json"]
                self.assertEqual(scenario["scenario_id"], f"tdcsim_issuance_menu_v2_{role}")
                overrides = scenario["overrides"]
                keys = {"issuance_mix", "nominal_yield_curve"}
                if delta:
                    keys.add("frn_benchmark")
                    self.assertIs(item["link_frn_to_key_rate"], True)
                    self.assertEqual(set(overrides["frn_benchmark"]), {"mode", "shock_bp"})
                    self.assertEqual(overrides["frn_benchmark"]["mode"], "parallel_bp")
                    self.assertAlmostEqual(overrides["frn_benchmark"]["shock_bp"], rates[1], places=12)
                else:
                    self.assertNotIn("link_frn_to_key_rate", item)
                self.assertEqual(set(overrides), keys)
                mix = overrides["issuance_mix"]
                self.assertEqual(mix["mode"], "bill_share_target_v1")
                target = ([{"date": "2026-06-21", "bill_share_target": opening},
                           {"date": "2027-06-30", "bill_share_target": opening + delta}] if delta else opening)
                self.assertEqual(mix["bill_share_target"], target)
                if donors is None:
                    self.assertNotIn("tenor_transfer", mix)
                else:
                    self.assertEqual(mix["tenor_transfer"], {"kind": "nominal", "from_tenors": donors,
                        "to_tenor": recipient, "path": [{"date": "2026-06-21", "fraction": 0.0},
                                                       {"date": "2027-06-30", "fraction": fraction}]})
                bp = [rates[0], rates[1], rates[1], rates[1], rates[2], rates[3], rates[4], rates[4], rates[4]]
                self.assertEqual(overrides["nominal_yield_curve"], {"mode": "key_rate_bp",
                    "interpolation": "log_tenor_linear", "shocks": [
                        {"tenor_years": float(t), "shock_bp": float(s)} for t, s in zip(tenors, bp)]})
                self.assertEqual(scenario["coupling"]["frn_benchmark"], "independent_explicit_path")
                self.assertEqual(scenario["coupling"]["tips_real_yield"], "independent_explicit_path")

    def test_writer_derives_frn_shock_and_preserves_noop(self):
        baseline = SimpleNamespace(package_id="test", package_sha256="1" * 64,
            manifest_sha256="2" * 64, attestation=SimpleNamespace(sha256="3" * 64))
        family = {"schema_version": "tdcsim_scenario_family_spec_v1", "family_id": "test",
            "as_of_date": "2026-12-02", "scenarios": [
                {"role": "baseline", "scenario_id": "base", "label": "Baseline"},
                {"role": "bills", "scenario_id": "bills", "label": "Bill supply",
                 "key_rate_shocks_bp": _override(10)["shocks"], "link_frn_to_key_rate": True},
            ]}
        with patch("write_scenario_family.baseline_holder_shares", return_value={}):
            written = family_scenarios(baseline, family)
            self.assertEqual(written["00_baseline.json"]["overrides"], {})
            scenario = written["01_bills.json"]
            self.assertEqual(scenario["overrides"]["frn_benchmark"], {"mode": "parallel_bp", "shock_bp": 10.0})
            self.assertEqual(scenario["coupling"]["frn_benchmark"], "independent_explicit_path")
            del family["scenarios"][1]["key_rate_shocks_bp"]
            with self.assertRaisesRegex(ValueError, "needs key_rate_shocks_bp"):
                family_scenarios(baseline, family)


if __name__ == "__main__":
    unittest.main()
