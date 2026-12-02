"""Scenario families: holder-share shifts and the verified fiscal-year export."""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from write_scenario_family import (  # noqa: E402
    FAMILY_SPEC_SCHEMA,
    bill_buyer_rows,
    bill_holder_rows,
    bill_share_target_path,
    build_fraction,
    fed_holdings_rows,
    family_scenarios,
    rate_path_surface,
    shifted_holder_rows,
)

BASE = {
    "bills": {"Banks": 0.2, "CB": 0.0, "FedInternal": 0.0, "Foreign": 0.3, "Private": 0.5, "TrustFunds": 0.0},
    "bonds": {"Banks": 0.1, "CB": 0.0, "FedInternal": 0.0, "Foreign": 0.25, "Private": 0.65, "TrustFunds": 0.0},
}


def test_shift_moves_only_the_released_foreign_share() -> None:
    rows = {row["security_type"]: row["shares"] for row in shifted_holder_rows(
        BASE, holder="Foreign", multiplier=0.6, absorbers={"Private": 0.75, "Banks": 0.25})}
    assert rows["bills"]["Foreign"] == pytest.approx(0.18)
    assert rows["bills"]["Private"] == pytest.approx(0.5 + 0.12 * 0.75)
    assert rows["bills"]["Banks"] == pytest.approx(0.2 + 0.12 * 0.25)
    for shares in rows.values():
        assert sum(shares.values()) == pytest.approx(1.0)
        assert shares["CB"] == 0.0


def test_per_type_multipliers_release_official_shares_by_security() -> None:
    """Official holders own a smaller share of foreign bills than of coupons, so the cuts differ by type."""

    rows = {row["security_type"]: row["shares"] for row in shifted_holder_rows(
        BASE, holder="Foreign", multiplier={"bills": 0.9, "bonds": 0.5}, absorbers={"Banks": 1.0})}
    assert rows["bills"]["Foreign"] == pytest.approx(0.27)
    assert rows["bonds"]["Foreign"] == pytest.approx(0.125)
    assert rows["bonds"]["Banks"] == pytest.approx(0.1 + 0.125)
    with pytest.raises(ValueError, match="exactly"):
        shifted_holder_rows(BASE, holder="Foreign", multiplier={"bills": 0.9}, absorbers={"Banks": 1.0})


def _stocks(foreign_by_date: dict[str, float]) -> list[tuple[str, dict[str, float]]]:
    # Total marketable debt of 1,000 so that a shortfall of 10 is one percentage point.
    return [(day, {"Banks": 100.0, "CB": 100.0, "Foreign": value, "Private": 800.0 - value})
            for day, value in sorted(foreign_by_date.items())]


def test_rate_path_scales_with_shortfall_share_without_look_ahead() -> None:
    surface = [
        {"curve_date": day, "tenor_years": str(tenor), "nominal_rate": "4.0", "nominal_rate_decimal": "0.04"}
        for day in ("2026-04-01", "2026-07-01", "2026-10-01")
        for tenor in (1.0, 2.0, 5.0, 10.0, 30.0)
    ]
    baseline = _stocks({"2026-06-21": 300.0, "2026-09-30": 300.0, "2026-10-01": 300.0})
    # The shortfall is 10 (1 pp) by July and 20 (2 pp) only after the October curve date.
    source = _stocks({"2026-06-21": 300.0, "2026-06-30": 290.0, "2026-10-01": 290.0, "2026-10-02": 280.0})
    rows, path = rate_path_surface(
        surface, baseline_stocks=baseline, source_stocks=source, holder="Foreign", bp_per_share_point=7.0,
        key_rate_weights=[{"tenor_years": 2.0, "weight": 0.0}, {"tenor_years": 5.0, "weight": 0.5},
                          {"tenor_years": 10.0, "weight": 1.0}],
    )
    shift = {(row["curve_date"], float(row["tenor_years"])): (float(row["nominal_rate"]) - 4.0) * 100.0 for row in rows}
    assert [round(item["shift_10y_bp"], 9) for item in path] == [0.0, 7.0, 7.0]
    assert shift[("2026-07-01", 10.0)] == pytest.approx(7.0)
    assert shift[("2026-07-01", 30.0)] == pytest.approx(7.0)
    assert shift[("2026-07-01", 5.0)] == pytest.approx(3.5)
    assert shift[("2026-07-01", 2.0)] == shift[("2026-07-01", 1.0)] == 0.0
    for row in rows:
        assert float(row["nominal_rate_decimal"]) * 100.0 == pytest.approx(float(row["nominal_rate"]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"holder": "Foreign", "multiplier": 1.2, "absorbers": {"Private": 1.0}},
        {"holder": "Foreign", "multiplier": 0.5, "absorbers": {"Private": 0.5}},
        {"holder": "Foreign", "multiplier": 0.5, "absorbers": {"Foreign": 1.0}},
        {"holder": "Foreign", "multiplier": 0.5, "absorbers": {"Hedge": 1.0}},
    ],
)
def test_invalid_shift_is_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        shifted_holder_rows(BASE, **kwargs)


def _family(retreat_bp: float) -> dict:
    return {
        "schema_version": FAMILY_SPEC_SCHEMA,
        "family_id": "test_family",
        "as_of_date": "2026-10-08",
        "description": "test",
        "boundaries": ["test boundary"],
        "scenarios": [
            {"role": "baseline", "scenario_id": "test_family_baseline_v1", "label": "Baseline"},
            {
                "role": "retreat",
                "scenario_id": "test_family_retreat_v1",
                "label": "Foreign retreat",
                "holder_shift": {"holder": "Foreign", "multiplier": 0.5, "absorbers": {"Private": 1.0}},
                "key_rate_shocks_bp": [{"tenor_years": 2.0, "shock_bp": 0.0}, {"tenor_years": 10.0, "shock_bp": retreat_bp}],
            },
        ],
    }


def test_family_runs_verify_and_export(tmp_path: Path, monkeypatch) -> None:
    """Quantity runs feed the rate-path scenario; every role verifies and exports with its 10-year yield."""

    import tdcsim_cbo.runner as runner_module
    from tdcsim_cbo import CboScenarioSpec, run_cbo_scenario
    from tdcsim_cbo.scenario_family_export import ScenarioFamilyExportError, export_scenario_family
    from tdcsim_cbo.verifier import verify_scenario_run
    from test_tdcsim_cbo_closeout_interface import _runner_baseline_and_scenarios
    from test_trc_routing import _routing

    monkeypatch.setattr(runner_module, "host_available_memory_bytes", lambda: 1 << 50)
    baseline, scenarios = _runner_baseline_and_scenarios(tmp_path)
    simulation = json.loads(Path(scenarios["noop"]).read_text()).get("simulation")
    family = _family(25.0)
    family["export_holder_stocks"] = True
    # The fixture's auctions go entirely to private holders, so the derived path shifts them.
    private_shift = {"holder": "Private", "multiplier": 0.5, "absorbers": {"Banks": 1.0}}
    family["scenarios"] += [
        {"role": "shift", "scenario_id": "test_family_shift_v1", "label": "Holder shift", "holder_shift": private_shift},
        {
            "role": "shift_rates",
            "scenario_id": "test_family_shift_rates_v1",
            "label": "Holder shift with a derived rate path",
            "holder_shift": private_shift,
            "rate_path": {"from_role": "shift", "bp_per_share_point": 7.0,
                          "key_rate_weights": [{"tenor_years": 2.0, "weight": 0.0}, {"tenor_years": 10.0, "weight": 1.0}]},
        },
    ]
    scenario_dir = tmp_path / "scenarios"
    scenario_dir.mkdir()
    written = family_scenarios(baseline, family)
    assert list(written) == ["00_baseline.json", "01_retreat.json", "02_shift.json"]
    retreat = written["01_retreat.json"]
    assert retreat["overrides"]["nominal_yield_curve"]["shocks"][-1]["shock_bp"] == 25.0
    assert retreat["provenance"]["kind"] == "external_source_assumption"
    with pytest.raises(ValueError, match="source runs"):
        family_scenarios(baseline, family, phase="rates")

    routing = tmp_path / "routing.json"
    routing.write_text(json.dumps(_routing(on_rrp_opening=1_000_000.0)))
    runs = {}

    def run_written(items: dict) -> None:
        for name, data in items.items():
            role = name.split("_", 1)[1].removesuffix(".json")
            if simulation:
                data = {**data, "simulation": simulation}
            path = scenario_dir / name
            path.write_text(json.dumps(data))
            run = run_cbo_scenario(baseline, CboScenarioSpec.from_file(path), tmp_path / "runs" / role / "run",
                                   trc_routing_path=routing)
            runs[role] = {
                "run_dir": run.output_dir,
                "scenario_id": data["scenario_id"],
                "scenario_sha256": "0" * 64,
                "verification": verify_scenario_run(run.output_dir),
            }

    run_written(written)
    # The fixture curve has one date before the window; add one inside it so the derived
    # path can respond to the shortfall that builds during the run.
    surface = tmp_path / "runs" / "baseline" / "run" / "compile" / "compiled" / "forecast_inputs" / "tdcsim_yield_curve_surface.csv"
    with surface.open(newline="") as handle:
        reader = csv.DictReader(handle)
        header, curve = reader.fieldnames, list(reader)
    with surface.open("a", newline="") as handle:
        csv.DictWriter(handle, fieldnames=header, lineterminator="\n").writerows(
            {**row, "curve_date": "2026-09-27"} for row in curve)
    rated = family_scenarios(baseline, family, phase="rates", runs_root=tmp_path / "runs", output_dir=scenario_dir)
    assert list(rated) == ["03_shift_rates.json"]
    assert rated["03_shift_rates.json"]["overrides"]["nominal_yield_curve"]["mode"] == "full_surface_file"
    run_written(rated)
    receipt = export_scenario_family(
        family_spec=family, family_spec_sha256="1" * 64, runs=runs,
        output_dir=tmp_path / "export", producer={"repository_commit": "a" * 40},
    )
    with (tmp_path / "export" / "scenario_family_fy.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["scenario_role"] for row in rows} == {"baseline", "retreat", "shift", "shift_rates"}
    assert "holder_target_debt_difference_end_bil" not in rows[0]  # no role runs holder stock targets
    for column in ("cumulative_tdc_change_bil", "cumulative_modeled_financing_cost_bil", "cumulative_trc_bil",
                   "holdings_foreign_end_bil", "foreign_gross_settlement_cash_bil", "nominal_10y_end_pct"):
        assert all(row[column] != "" for row in rows), column
    by = {(row["scenario_role"], row["period_label"]): row for row in rows}
    rate_shifts = []
    for (role, label), row in by.items():
        shift = float(row["nominal_10y_end_pct"]) - float(by[("baseline", label)]["nominal_10y_end_pct"])
        if role == "retreat":
            assert shift == pytest.approx(0.25)
        if role == "shift_rates":
            rate_shifts.append(shift)
    # The derived path is the rule applied to the quantity run's shortfall at each curve date.
    shift_path = json.loads((scenario_dir / "shift_rates_rate_path.json").read_text())["shift_path"]
    assert max(item["shift_10y_bp"] for item in shift_path) > 0.0
    for item in shift_path:
        assert item["shift_10y_bp"] == pytest.approx(7.0 * 100.0 * item["shortfall_share"])
    assert max(rate_shifts) > 0.0
    assert {round(100.0 * s, 9) for s in rate_shifts} <= {round(item["shift_10y_bp"], 9) for item in shift_path}
    assert all(receipt["roles"][role]["verification_status"] == "pass" for role in runs)
    holder_output = receipt["holder_stock_output"]
    with (tmp_path / "export" / holder_output["path"]).open(newline="") as handle:
        holder_rows = list(csv.DictReader(handle))
    assert {r["scenario_role"] for r in holder_rows} == set(runs)
    assert all(float(r["controller_bought_cash_bil"]) == 0.0 for r in holder_rows)
    assert all(float(r["closing_bill_stock_bil"]) <= float(r["closing_controlled_treasury_stock_bil"])
               for r in holder_rows)

    runs["retreat"]["verification"] = {"status": "fail"}
    with pytest.raises(ScenarioFamilyExportError, match="verification"):
        export_scenario_family(
            family_spec=family, family_spec_sha256="1" * 64, runs=runs,
            output_dir=tmp_path / "export2", producer={"repository_commit": "a" * 40},
        )


def test_runner_gives_each_role_its_own_parent(tmp_path: Path, monkeypatch) -> None:
    """The bounded runner claims a run's parent directory, so parallel roles need distinct parents."""

    import argparse

    import run_scenario_family as runner

    family = _family(0.0)
    family["scenarios"].append({"role": "later", "scenario_id": "later", "label": "Not yet written"})
    spec = tmp_path / "family.json"
    spec.write_text(json.dumps(family))
    scenario_dir = tmp_path / "scenarios"
    scenario_dir.mkdir()
    for index, item in enumerate(family["scenarios"][:2]):
        (scenario_dir / f"{index:02d}_{item['role']}.json").write_text("{}")
    launched = []

    class FakeProcess:
        pid = 1

        def wait(self):
            return 0

    def fake_popen(command, **kwargs):
        launched.append(Path(command[command.index("--output-dir") + 1]))
        # Roles run against the package the scenarios were written for, not a fixed path.
        assert command[command.index("--baseline") + 1] == str((tmp_path / "package.zip").resolve())
        return FakeProcess()

    monkeypatch.setattr(runner, "_assert_installed_distribution_import", lambda: None)
    monkeypatch.setattr(runner.subprocess, "Popen", fake_popen)
    args = argparse.Namespace(family_spec=str(spec), scenario_dir=str(scenario_dir),
                              output_root=str(tmp_path / "runs"), trc_routing=str(spec), roles=None,
                              baseline=str(tmp_path / "package.zip"), attestation=str(tmp_path / "attestation.json"))
    from run_open04_reproduction import ReproductionError

    with pytest.raises(ReproductionError, match="missing"):
        runner.stage_run(args)
    args.roles = "baseline,retreat"
    assert runner.stage_run(args) == 0
    parents = [path.parent for path in launched]
    assert len(set(parents)) == len(parents) == 2
    assert all(path.name == "run" and not path.exists() and path.parent.is_dir() for path in launched)



def test_funding_closure_rules() -> None:
    from tdcsim_cbo.open04_campaign import Open04CampaignError, scenario_funding_closure_mode

    # Undeclared scenarios keep the TGA on its operating-cash path; debt-path modes stay selectable.
    assert scenario_funding_closure_mode({}) == "cbo_operating_cash_target_financing_v1"
    floor = "cbo_debt_reference_plus_tga_floor_financing_v1"
    assert scenario_funding_closure_mode({"funding_closure": {"mode": floor}}) == floor
    exact = "cbo_public_debt_target"
    assert scenario_funding_closure_mode({"funding_closure": {"mode": exact}}) == exact
    for bad in ({"funding_closure": {"mode": "plug"}}, {"funding_closure": {"mode": floor, "x": 1}}):
        with pytest.raises(Open04CampaignError):
            scenario_funding_closure_mode(bad)


def test_declared_closure_is_recorded_replayed_and_bound(tmp_path: Path, monkeypatch) -> None:
    """A rate-shock family needs TGA-floor financing; the verifier must replay the declared closure."""

    import tdcsim_cbo.runner as runner_module
    from tdcsim_cbo import CboScenarioSpec, run_cbo_scenario
    from tdcsim_cbo._json import read_json, write_json
    from tdcsim_cbo.verifier import VerificationError, verify_scenario_run
    from test_tdcsim_cbo_closeout_interface import _runner_baseline_and_scenarios

    monkeypatch.setattr(runner_module, "host_available_memory_bytes", lambda: 1 << 50)
    baseline, scenarios = _runner_baseline_and_scenarios(tmp_path)
    simulation = json.loads(Path(scenarios["noop"]).read_text()).get("simulation")
    family = {**_family(25.0), "funding_closure_mode": "cbo_debt_reference_plus_tga_floor_financing_v1"}
    data = family_scenarios(baseline, family)["01_retreat.json"]
    assert data["funding_closure"] == {"mode": "cbo_debt_reference_plus_tga_floor_financing_v1"}
    if simulation:
        data = {**data, "simulation": simulation}
    path = tmp_path / "retreat.json"
    path.write_text(json.dumps(data))
    run = run_cbo_scenario(baseline, CboScenarioSpec.from_file(path), tmp_path / "runs" / "retreat" / "run")
    manifest_path = run.output_dir / "tdcsim_cbo_run_manifest.json"
    manifest = read_json(manifest_path)
    assert manifest["funding_closure_mode"] == "cbo_debt_reference_plus_tga_floor_financing_v1"
    assert verify_scenario_run(run.output_dir)["status"] == "pass"
    manifest["funding_closure_mode"] = "cbo_public_debt_target"
    write_json(manifest_path, manifest)
    with pytest.raises(VerificationError):
        verify_scenario_run(run.output_dir)


def _bill_dollars(shares: dict[str, float], target: float) -> dict[str, float]:
    return {holder: share * target for holder, share in shares.items()}


@pytest.mark.parametrize("change", [0.05, -0.05])
def test_only_the_named_holders_take_up_a_change_in_the_bill_stock(change) -> None:
    # The deposit effect of an issuance change depends on who buys or gives up the bills.
    # Every other holder must keep its baseline bill holdings, or the scenario would
    # mix a holder-composition change into the issuance change.
    base_target = 0.225
    path = bill_share_target_path(
        base_target, [{"date": "2026-06-21", "change": 0.0}, {"date": "2027-06-30", "change": change}]
    )
    rows = bill_holder_rows(BASE["bills"], base_target=base_target, target_path=path, absorbers=["Banks", "Foreign"])

    assert rows[0]["effective_date"] == "2026-06-21"
    assert rows[-1]["effective_date"] == "2027-06-30"
    assert {row["security_type"] for row in rows} == {"bills"}
    final = rows[-1]["shares"]
    baseline = _bill_dollars(BASE["bills"], base_target)
    scenario = _bill_dollars(final, base_target + change)
    assert sum(final.values()) == pytest.approx(1.0)
    assert scenario["Private"] == pytest.approx(baseline["Private"])
    absorbed = {holder: scenario[holder] - baseline[holder] for holder in ("Banks", "Foreign")}
    assert sum(absorbed.values()) == pytest.approx(change)
    # Absorbers split the change in proportion to their baseline bill shares.
    assert absorbed["Banks"] / absorbed["Foreign"] == pytest.approx(0.2 / 0.3)


def test_issuance_menu_writes_each_strategy_against_the_package_opening_share(tmp_path):
    from test_tdcsim_cbo_closeout_interface import _runner_baseline_and_scenarios
    from write_scenario_family import baseline_bill_share

    baseline, _ = _runner_baseline_and_scenarios(tmp_path)
    opening = baseline_bill_share(baseline)
    family = json.loads((PROJECT_ROOT / "scenarios" / "issuance_menu_v1.json").read_text())
    written = family_scenarios(baseline, family, phase="quantity")
    assert list(written) == ["00_baseline.json", "01_A.json", "02_B.json", "03_C.json"]
    assert written["00_baseline.json"]["overrides"] == {}
    for name, delta, kind, fraction in [
        ("01_A", 0.02, None, None), ("02_B", 0, "nominal", 0.3163), ("03_C", -0.02, "nominal", 0.5967),
    ]:
        overrides = written[name + ".json"]["overrides"]
        assert set(overrides) == {"issuance_mix"}
        mix = overrides["issuance_mix"]
        assert mix["mode"] == "bill_share_target_v1"
        if delta:
            assert mix["bill_share_target"] == [
                {"date": "2026-06-21", "bill_share_target": opening},
                {"date": "2027-06-30", "bill_share_target": opening + delta},
            ]
        else:
            assert mix["bill_share_target"] == opening
        if kind is None:
            assert "tenor_transfer" not in mix
        else:
            assert mix["tenor_transfer"] == {
                "kind": kind, "from_tenors": [20, 30] if kind == "nominal" else [13, 17, 26, 52],
                "to_tenor": 2 if kind == "nominal" else 4,
                "path": [{"date": "2026-06-21", "fraction": 0}, {"date": "2027-06-30", "fraction": fraction}],
            }


def test_issuance_menu_v2_writes_eight_issuance_and_rate_strategies(tmp_path):
    from test_tdcsim_cbo_closeout_interface import _runner_baseline_and_scenarios
    from write_scenario_family import baseline_bill_share

    baseline, _ = _runner_baseline_and_scenarios(tmp_path)
    opening = baseline_bill_share(baseline)
    family = json.loads((PROJECT_ROOT / "scenarios" / "issuance_menu_v2.json").read_text())
    written = family_scenarios(baseline, family, phase="quantity")
    strategies = [
        ("bills_five", 0.05, [], 0, 20.6, 9.7, -18.0),
        ("bills_and_twenty", 0.03, [20], 0.50, 12.4, 5.8, -19.6),
        ("bills_and_thirty", 0.02, [30], 0.45, 8.3, 3.9, -23.9),
        ("long_bonds_to_notes", 0, [20, 30], 0.40, 0, 0, -21.9),
        ("thirty_to_notes", 0, [30], 0.65, 0, 0, -24.1),
        ("seven_and_twenty", -0.01, [7, 20], 0.45, -4.1, -1.9, -13.8),
        ("fewer_bills", -0.02, [20, 30], 0.50, -8.3, -3.9, -20.2),
        ("return_to_range", -0.04, [7, 10, 20, 30], 0.35, -16.5, -7.8, -22.1),
    ]
    assert list(written) == ["00_baseline.json"] + [
        f"{i:02d}_{strategy[0]}.json" for i, strategy in enumerate(strategies, 1)
    ]
    assert written["00_baseline.json"]["overrides"] == {}
    for i, (role, delta, donors, fraction, month, quarter, long) in enumerate(strategies, 1):
        overrides = written[f"{i:02d}_{role}.json"]["overrides"]
        assert set(overrides) == {"issuance_mix", "nominal_yield_curve"}
        mix = overrides["issuance_mix"]
        assert mix["mode"] == "bill_share_target_v1"
        if delta:
            assert mix["bill_share_target"] == [
                {"date": "2026-06-21", "bill_share_target": opening},
                {"date": "2027-06-30", "bill_share_target": opening + delta},
            ]
        else:
            assert mix["bill_share_target"] == opening
        if donors:
            assert mix["tenor_transfer"] == {
                "kind": "nominal", "from_tenors": donors, "to_tenor": 2,
                "path": [{"date": "2026-06-21", "fraction": 0}, {"date": "2027-06-30", "fraction": fraction}],
            }
        else:
            assert "tenor_transfer" not in mix
        curve = overrides["nominal_yield_curve"]
        assert (curve["mode"], curve["interpolation"]) == ("key_rate_bp", "log_tenor_linear")
        assert [(point["tenor_years"], point["shock_bp"]) for point in curve["shocks"]] == [
            (1 / 12, month), (0.25, quarter), (1, 0), (2, 0), (10, long), (30, long),
        ]


def test_cost_family_writes_closing_bill_targets_only_for_banks_foreign(tmp_path, monkeypatch) -> None:
    import holder_targets as ht
    import write_scenario_family as writer
    from test_tdcsim_cbo_closeout_interface import _runner_baseline_and_scenarios

    baseline, _ = _runner_baseline_and_scenarios(tmp_path)
    monkeypatch.setattr(writer, "baseline_holder_shares", lambda _: BASE)
    monkeypatch.setattr(writer, "baseline_bill_share", lambda _: 0.225)
    family = json.loads((PROJECT_ROOT / "scenarios" / "cost_tdc_v1.json").read_text())
    quantity = family_scenarios(baseline, family)
    assert list(quantity) == ["00_baseline.json", "01_shorter_mix_only.json", "02_shorter_proportional.json",
                              "04_longer_mix_only.json", "05_longer_proportional.json"]
    for scenario in quantity.values():
        assert "holder_preferences" not in scenario["overrides"]
        assert "holder_position_target" not in scenario["overrides"]

    runs = tmp_path / "runs"
    run = runs / "baseline" / "run"
    (run / "outputs").mkdir(parents=True)
    (run / "scenario.json").write_text(json.dumps(quantity["00_baseline.json"]))
    (run / writer.RUN_MANIFEST).write_text("{}")
    columns = ht.STOCK_COLUMNS["HolderBillStock"]
    with gzip.open(run / writer.RESULTS, "wt", newline="") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=["Date", *columns.values()])
        csv_writer.writeheader()
        csv_writer.writerow({"Date": "2026-06-21", **dict.fromkeys(columns.values(), 20.0)})
    out = tmp_path / "positions"
    out.mkdir()
    positions = family_scenarios(baseline, family, phase="positions", runs_root=runs, output_dir=out)
    assert list(positions) == ["03_shorter_banks_foreign.json", "06_longer_banks_foreign.json"]
    # The longer case declares auction shares only: holding every other route at its baseline
    # bills is infeasible there, so it gets the auction-share change and no position control.
    longer = positions["06_longer_banks_foreign.json"]["overrides"]
    assert longer["holder_preferences"]["mode"] == "dated_static_shares"
    assert "holder_position_target" not in longer
    for scenario in (positions["03_shorter_banks_foreign.json"],):
        overrides = scenario["overrides"]
        assert overrides["holder_preferences"]["mode"] == "dated_static_shares"
        target = overrides["holder_position_target"]
        assert target["mode"] == ht.BILL_TARGET_MODE
        assert [row["weight"] for row in target["bill_change_weights"]] == pytest.approx([0.4, 0.6])
        with (out / target["file"]["relative_path"]).open(newline="") as handle:
            assert len(list(csv.DictReader(handle))) == len(ht.PARTICIPANTS)


def test_a_bill_holder_shift_must_declare_how_it_is_delivered(tmp_path, monkeypatch) -> None:
    import write_scenario_family as writer
    from test_tdcsim_cbo_closeout_interface import _runner_baseline_and_scenarios

    baseline, _ = _runner_baseline_and_scenarios(tmp_path)
    monkeypatch.setattr(writer, "baseline_holder_shares", lambda _: BASE)
    monkeypatch.setattr(writer, "baseline_bill_share", lambda _: 0.225)
    family = json.loads((PROJECT_ROOT / "scenarios" / "cost_tdc_v1.json").read_text())
    for item in family["scenarios"]:
        item.get("bill_holder_shift", {}).pop("stock_control", None)
    with pytest.raises(ValueError, match="stock_control must be one of"):
        family_scenarios(baseline, family, phase="positions", runs_root=tmp_path, output_dir=tmp_path)


def test_bill_holder_shift_rejects_a_cut_larger_than_the_absorbers_hold() -> None:
    path = bill_share_target_path(0.225, [{"date": "2026-06-21", "change": -0.2}])
    with pytest.raises(ValueError, match="hold too few bills"):
        bill_holder_rows(BASE["bills"], base_target=0.225, target_path=path, absorbers=["Banks"])


def test_bill_share_changes_are_relative_to_the_package_opening_share() -> None:
    # The family spec states changes, so the opening share is read from the package rather than restated.
    path = bill_share_target_path(0.2252, [{"date": "2026-06-21", "change": 0.0}, {"date": "2027-06-30", "change": 0.05}])
    assert path == [
        {"date": "2026-06-21", "bill_share_target": 0.2252},
        {"date": "2027-06-30", "bill_share_target": pytest.approx(0.2752)},
    ]
    with pytest.raises(ValueError, match="exactly date and change"):
        bill_share_target_path(0.2252, [{"date": "2026-06-21", "target": 0.3}])


def test_one_buyer_gets_the_same_dollar_holdings_while_others_keep_their_mix() -> None:
    # Buyer comparisons need the same dollar position for every buyer; the other holders
    # give up bills in proportion, so only the named buyer's role changes.
    import pandas as pd

    stock = [(pd.Timestamp("2026-06-21"), 7000.0), (pd.Timestamp("2028-01-01"), 8000.0), (pd.Timestamp("2029-12-31"), 9000.0)]
    rows = bill_buyer_rows(BASE["bills"], holder="Banks", size_bil=500.0, build=["2026-10-01", "2028-09-30"], bill_stock_by_date=stock)
    by_date = {row["effective_date"]: row["shares"] for row in rows}

    assert by_date["2026-10-01"]["Banks"] == pytest.approx(0.2)
    # Halfway through the window, half the shift is in place against the stock then expected.
    halfway = by_date["2027-09-30"]
    assert halfway["Banks"] * 7000.0 - 0.2 * 7000.0 == pytest.approx(500.0 * build_fraction(pd.Timestamp("2027-09-30"), ["2026-10-01", "2028-09-30"]))
    # After the window the dollar amount is held while the bill stock grows.
    for day, stock_level in (("2028-09-30", 8000.0), ("2029-12-31", 9000.0)):
        shares = by_date[day]
        assert shares["Banks"] * stock_level - 0.2 * stock_level == pytest.approx(500.0)
        assert shares["Foreign"] / shares["Private"] == pytest.approx(0.3 / 0.5)
        assert sum(shares.values()) == pytest.approx(1.0)


def test_bill_buyer_rows_reject_the_fed_and_impossible_shifts() -> None:
    import pandas as pd

    stock = [(pd.Timestamp("2026-06-21"), 100.0)]
    with pytest.raises(ValueError, match="public auction holder"):
        bill_buyer_rows(BASE["bills"], holder="CB", size_bil=10.0, build=["2026-10-01", "2028-09-30"], bill_stock_by_date=stock)
    with pytest.raises(ValueError, match="more than every bill"):
        bill_buyer_rows(BASE["bills"], holder="Banks", size_bil=500.0, build=["2026-10-01", "2028-09-30"], bill_stock_by_date=stock)


def test_fed_holdings_change_ramps_over_the_window_and_holds() -> None:
    rows = [
        {"period_end": day, "holder_type": "CB", "cbo_fed_holdings_target_bil": "4000.0"}
        for day in ("2026-06-21", "2026-10-01", "2027-09-30", "2028-09-30", "2036-09-30")
    ]
    runoff = fed_holdings_rows(rows, size_bil=-500.0, build=["2026-10-01", "2028-09-30"])
    values = [float(row["cbo_fed_holdings_target_bil"]) for row in runoff]
    assert values[0] == values[1] == 4000.0
    assert 3700.0 < values[2] < 3800.0
    assert values[3] == values[4] == 3500.0
    with pytest.raises(ValueError, match="turn negative"):
        fed_holdings_rows(rows, size_bil=-5000.0, build=["2026-10-01", "2028-09-30"])


def test_a_money_fund_shift_leaves_domestic_nonbank_bills_at_baseline_dollars() -> None:
    # Money funds paying from deposits or from ON RRP must take the whole added position;
    # if part leaked to the domestic-nonbank route, the money-fund cases would mix two buyers.
    import pandas as pd

    stock = [(pd.Timestamp("2026-06-21"), 8000.0)]
    rows = bill_buyer_rows(
        BASE["bills"], holder="Private", size_bil=500.0, build=["2026-10-01", "2028-09-30"],
        bill_stock_by_date=stock, private_route="mmf_cash_fund_route", baseline_route_share=0.4,
    )
    final = rows[-1]
    private_dollars = final["shares"]["Private"] * 8000.0
    routes = final["private_routes"]
    assert sum(routes.values()) == pytest.approx(1.0)
    assert private_dollars * routes["domestic_nonbank_deposit_funded"] == pytest.approx(0.5 * 8000.0 * 0.6)
    assert private_dollars * routes["mmf_cash_fund_route"] == pytest.approx(0.5 * 8000.0 * 0.4 + 500.0)
    with pytest.raises(ValueError, match="holder Private"):
        bill_buyer_rows(BASE["bills"], holder="Banks", size_bil=10.0, build=["2026-10-01", "2028-09-30"],
                        bill_stock_by_date=stock, private_route="mmf_cash_fund_route", baseline_route_share=0.4)


def test_family_items_reject_unknown_keys_and_mixed_buyer_shifts() -> None:
    # A misspelled key would silently turn a money-fund case into a different scenario.
    family = {"schema_version": FAMILY_SPEC_SCHEMA, "family_id": "f", "as_of_date": "2026-11-15", "scenarios": [
        {"role": "mmf", "scenario_id": "s", "label": "l", "bill_buyer_shift": {"holder": "Private", "privte_route": "x", "size_bil": 1.0, "build": ["2026-10-01", "2028-09-30"]}},
    ]}
    with pytest.raises(ValueError, match="unknown bill_buyer_shift keys"):
        family_scenarios(None, family)
    family["scenarios"][0] = {"role": "r", "scenario_id": "s", "label": "l", "absorber": "Banks"}
    with pytest.raises(ValueError, match="unknown family scenario keys"):
        family_scenarios(None, family)


def test_fed_holdings_ramp_must_start_after_the_opening() -> None:
    rows = [{"period_end": "2026-06-21", "cbo_fed_holdings_target_bil": "4000.0"}]
    with pytest.raises(ValueError, match="after the opening"):
        fed_holdings_rows(rows, size_bil=500.0, build=["2026-06-21", "2028-09-30"])


def test_family_fed_interest_remittance_uses_cash_paid_and_fiscal_coverage():
    import pandas as pd

    from tdcsim_cbo.scenario_family_export import ScenarioFamilyExportError, _fed_interest_remittance_rows

    payments = pd.DataFrame({
        "holder_sector": ["CB", "CB", "CB", "Private", "CB", "CB"],
        "period_end": ["2026-09-30"] * 4 + ["2026-10-01", "2026-06-21"],
        "payment_type": ["fixed_coupon", "bill_discount", "tips_indexation", "fixed_coupon", "frn_interest", "tips_coupon"],
        "amount_bil": [5.0, 2.0, 4.0, 3.0, 7.0, 11.0],
    })
    from fed_income import FED_INCOME_EXPORT_FLOWS, FED_INCOME_EXPORT_LEVELS

    dates = ["2026-06-21", "2026-09-30", "2026-10-01"]
    results = pd.DataFrame(
        {column: [0.0, 1.0, 2.0] for column in (*FED_INCOME_EXPORT_FLOWS, *FED_INCOME_EXPORT_LEVELS)}, index=dates
    )
    # The TGA receives the modeled remittance; Table 4-3 is reported beside it, never mixed in.
    results["CBORemittanceCashEffect"] = [0.0, 0.0, 8.6]
    results["CBOTable43RemittanceInFiscalFlow"] = [0.0, 1.341, 0.03]
    results["CB_DeferredAsset"] = [236.7, 230.0, 0.0]
    coverage = [
        {"coverage_start_exclusive": "2026-06-21", "coverage_end_inclusive": "2026-09-30"},
        {"coverage_start_exclusive": "2026-09-30", "coverage_end_inclusive": "2026-10-01"},
    ]
    rows = _fed_interest_remittance_rows(payments, results, coverage)
    assert {key: rows[0][key] for key in list(rows[0])[:4]} == pytest.approx({
        "treasury_interest_paid_to_fed_bil": 7.0,
        "fed_remittances_to_tga_bil": 0.0,
        "treasury_interest_less_fed_remittances_bil": 7.0,
        "cbo_table_4_3_remittance_in_fiscal_flow_bil": 1.341,
    })
    assert rows[0]["fed_net_income_bil"] == 1.0
    assert rows[0]["fed_deferred_asset_end_bil"] == 230.0
    assert rows[0]["iorb_rate_end_pct"] == 1.0
    assert rows[1]["fed_remittances_to_tga_bil"] == pytest.approx(8.6)
    assert rows[1]["treasury_interest_less_fed_remittances_bil"] == pytest.approx(-1.6)
    assert rows[1]["fed_deferred_asset_end_bil"] == 0.0
    with pytest.raises(ScenarioFamilyExportError, match="lack Fed income columns"):
        _fed_interest_remittance_rows(payments, results.drop(columns="CB_IORBExpense"), coverage)
