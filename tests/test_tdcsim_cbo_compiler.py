import csv
import json
import math
import zipfile
from pathlib import Path

import pytest

from issuance_calibration import CALIBRATION_FILE
from tdc_shared import MMF_DEPOSIT_PASS_THROUGH_STATUS

from evaluated_nominal_curve import (
    NOMINAL_EVALUATED_SHOCK_FILE,
    evaluated_nominal_contract_metadata,
)
from forecast_paths import OPERATING_CASH_COMPARISON_ROLE, OPERATING_CASH_OPENING_STATE_ROLE
from tdcsim_cbo import CboBaselinePackage, CboScenarioCompiler, CboScenarioSpec
from tdcsim_cbo._json import sha256_file, write_json
from tdcsim_cbo._schema import SchemaValidationError
from tdcsim_cbo.compiler import (
    INPUT_FILES,
    OPENING_RUNTIME_STATE_FILE,
    RUNTIME_ASSUMPTIONS_FILE,
    CompilerError,
    HOLDER_PREFERENCE_EVENTS_FILE,
    ISSUANCE_MIX_FILE,
    _compile_holder_preferences,
    _open04_change_perimeter,
    digest_input_tree,
)
import tdcsim_cbo.runner as runner_module
from test_issuance_rule import write_fixture_issuance_calibration
from test_tdcsim_cbo_baseline import RELEASE_SHA, VERIFIER_SHA


def test_noop_compile_materializes_explicit_defaults_without_marking_csv_rows(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    spec = CboScenarioSpec.from_mapping(_scenario_mapping(baseline))

    compiled = CboScenarioCompiler().compile(baseline, spec, tmp_path / "work")

    expected_defaults = (
        ISSUANCE_MIX_FILE,
        OPENING_RUNTIME_STATE_FILE,
        RUNTIME_ASSUMPTIONS_FILE,
    )
    assert compiled.changed_inputs == tuple(sorted(expected_defaults))
    assert compiled.compiled_inputs_digest != compiled.baseline_forecast_inputs_digest
    assert compiled.baseline_forecast_inputs_digest == digest_input_tree(compiled.baseline_dir / "forecast_inputs")
    assert compiled.manifest["materialized_defaults"] == sorted(expected_defaults)
    assert compiled.manifest["materialized_default_count"] == 3
    issuance = json.loads(
        (compiled.forecast_inputs_dir / ISSUANCE_MIX_FILE).read_text(encoding="utf-8")
    )
    runtime = json.loads(
        (compiled.forecast_inputs_dir / RUNTIME_ASSUMPTIONS_FILE).read_text(encoding="utf-8")
    )
    opening = json.loads(
        (compiled.forecast_inputs_dir / OPENING_RUNTIME_STATE_FILE).read_text(
            encoding="utf-8"
        )
    )
    # The default issuance rule comes from the package's auction calibration: the
    # opening bill share as target, bound to the calibration bytes it was read from.
    assert issuance["mode"] == "bill_share_target_v1"
    assert issuance["selection_status"] == "configured_default"
    assert issuance["negative_issuance_action"] == "error"
    assert issuance["bill_share_target_path"] == [{"date": None, "bill_share_target": 0.2}]
    assert issuance["calibration_sha256"] == sha256_file(
        compiled.forecast_inputs_dir / "tdcsim_issuance_calibration.json"
    )
    assert runtime["fiscal_incidence_policy_id"] == "central"
    assert runtime["fiscal_incidence_policy_status"] == "configured_default"
    assert runtime["mmf_deposit_pass_through"] == 1.0
    assert runtime["mmf_deposit_pass_through_status"] == MMF_DEPOSIT_PASS_THROUGH_STATUS
    assert opening["initial_values"] == pytest.approx(
        {"reserves": 3000.0, "tdc_level": 0.0, "tga": 100.0}
    )
    assert opening["initial_value_statuses"] == {
        "reserves": "configured_default",
        "tdc_level": "configured_default",
        "tga": "source_opening_cash",
    }
    assert opening["configured_default_count"] == 2
    header = _csv_header(compiled.forecast_inputs_dir / "tdcsim_yield_curve_surface.csv")
    assert "scenario_transform" not in header
    assert sha256_file(baseline.package_path) == baseline.package_sha256


def test_same_baseline_and_scenario_compile_digest_repeats_across_work_dirs(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["coupling"]["frn_benchmark"] = "derive_from_scenario_nominal_curve"
    scenario["overrides"] = {
        "nominal_yield_curve": {"mode": "parallel_bp", "shock_bp": 100},
        "frn_benchmark": {"mode": "linked_to_nominal_curve", "spread_bp": 10},
    }
    spec = CboScenarioSpec.from_mapping(scenario)

    first = CboScenarioCompiler().compile(baseline, spec, tmp_path / "work-a")
    second = CboScenarioCompiler().compile(baseline, spec, tmp_path / "work-b")

    assert first.compiled_inputs_digest == second.compiled_inputs_digest
    assert first.manifest["input_hashes"] == second.manifest["input_hashes"]


def test_legacy_key_rate_compile_keeps_stored_surface_transform_without_sidecar(
    tmp_path: Path,
) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["coupling"]["tips_real_yield"] = "independent_explicit_path"
    scenario["overrides"] = {
        "nominal_yield_curve": {
            "mode": "key_rate_bp",
            "interpolation": "log_tenor_linear",
            "shocks": [
                {"tenor_years": 0.25, "shock_bp": 10.0},
                {"tenor_years": 10.0, "shock_bp": 20.0},
            ],
        }
    }

    compiled = CboScenarioCompiler().compile(
        baseline,
        CboScenarioSpec.from_mapping(scenario),
        tmp_path / "work",
    )

    surface_name = INPUT_FILES["nominal_yield_curve"]
    baseline_surface = compiled.baseline_dir / "forecast_inputs" / surface_name
    compiled_surface = compiled.forecast_inputs_dir / surface_name
    assert sha256_file(compiled_surface) != sha256_file(baseline_surface)
    assert surface_name in compiled.changed_inputs
    assert NOMINAL_EVALUATED_SHOCK_FILE not in compiled.changed_inputs
    assert not (
        compiled.forecast_inputs_dir / NOMINAL_EVALUATED_SHOCK_FILE
    ).exists()


@pytest.mark.parametrize("shock_bp", [-25.0, 25.0])
def test_open04_evaluated_nominal_compile_preserves_surface_and_binds_sidecar(
    tmp_path: Path,
    shock_bp: float,
) -> None:
    baseline = _compiler_baseline(tmp_path)
    spec = CboScenarioSpec.from_mapping(
        _open04_scenario_mapping(baseline, shock_bp=shock_bp)
    )

    first = CboScenarioCompiler().compile(
        baseline,
        spec,
        tmp_path / "work-first",
    )
    second = CboScenarioCompiler().compile(
        baseline,
        spec,
        tmp_path / "work-second",
    )

    surface_name = "tdcsim_yield_curve_surface.csv"
    baseline_surface = first.baseline_dir / "forecast_inputs" / surface_name
    compiled_surface = first.forecast_inputs_dir / surface_name
    sidecar_path = first.forecast_inputs_dir / NOMINAL_EVALUATED_SHOCK_FILE
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))

    assert sha256_file(compiled_surface) == sha256_file(baseline_surface)
    assert surface_name not in first.changed_inputs
    assert NOMINAL_EVALUATED_SHOCK_FILE in first.changed_inputs
    assert sidecar["key_rates"][0] == {
        "tenor_years": 2.0,
        "shock_bp": 0.0,
    }
    assert math.copysign(1.0, sidecar["key_rates"][0]["shock_bp"]) == 1.0
    assert sidecar["key_rates"][1]["shock_bp"] == shock_bp
    assert first.manifest["evaluated_nominal_curve"] == (
        evaluated_nominal_contract_metadata(sidecar_path, compiled_surface)
    )
    perimeter = first.manifest["open04_change_perimeter"]
    assert perimeter["schema_version"] == "tdcsim_open04_change_perimeter_v3"
    assert perimeter["economic_changed_paths"] == [
        "issuance_mix",
        "nominal_yield_curve_assumption",
    ]
    assert perimeter["physical_changed_inputs"] == [
        ISSUANCE_MIX_FILE,
        NOMINAL_EVALUATED_SHOCK_FILE,
    ]
    assert perimeter["materialized_default_inputs"] == sorted(
        first.manifest["materialized_defaults"]
    )
    assert perimeter["fixed_adapter_inputs"] == []
    assert len(perimeter["fixed_adapter_input_records_sha256"]) == 64
    assert perimeter["baseline_input_count"] == len(
        [
            path
            for path in (first.baseline_dir / "forecast_inputs").rglob("*")
            if path.is_file()
        ]
    )
    assert perimeter["compiled_input_count"] == len(
        first.manifest["input_hashes"]
    )
    baseline_paths = {
        path.relative_to(first.baseline_dir / "forecast_inputs").as_posix()
        for path in (first.baseline_dir / "forecast_inputs").rglob("*")
        if path.is_file()
    }
    compiled_paths = {
        item["path"] for item in first.manifest["input_hashes"]
    }
    assert perimeter["approved_added_input_count"] == len(
        compiled_paths - baseline_paths
    )
    assert len(perimeter["approved_added_input_records_sha256"]) == 64
    assert perimeter["fixed_input_comparison_status"] == "pass"
    assert len(perimeter["fixed_input_records_sha256"]) == 64
    assert first.manifest["open04_change_perimeter"] == (
        second.manifest["open04_change_perimeter"]
    )
    assert any(
        item["path"] == NOMINAL_EVALUATED_SHOCK_FILE
        and item["sha256"] == sha256_file(sidecar_path)
        for item in first.manifest["input_hashes"]
    )
    assert sha256_file(sidecar_path) == sha256_file(
        second.forecast_inputs_dir / NOMINAL_EVALUATED_SHOCK_FILE
    )
    assert first.manifest["evaluated_nominal_curve"] == (
        second.manifest["evaluated_nominal_curve"]
    )


def test_open04_compile_classifies_opening_fed_identity_as_fixed_adapter(
    tmp_path: Path,
) -> None:
    package, attestation = _write_compiler_package(
        tmp_path,
        include_opening_fed_target=False,
    )
    baseline = CboBaselinePackage.open(
        package,
        attestation_path=attestation,
    )
    compiled = CboScenarioCompiler().compile(
        baseline,
        CboScenarioSpec.from_mapping(
            _open04_scenario_mapping(baseline, shock_bp=-25.0)
        ),
        tmp_path / "work",
    )
    repeated = CboScenarioCompiler().compile(
        baseline,
        CboScenarioSpec.from_mapping(
            _open04_scenario_mapping(baseline, shock_bp=-25.0)
        ),
        tmp_path / "work-repeated",
    )

    perimeter = compiled.manifest["open04_change_perimeter"]
    assert perimeter["fixed_adapter_inputs"] == [
        INPUT_FILES["fed_holdings"]
    ]
    assert len(perimeter["fixed_adapter_input_records_sha256"]) == 64
    assert perimeter["physical_changed_inputs"] == [
        ISSUANCE_MIX_FILE,
        NOMINAL_EVALUATED_SHOCK_FILE,
    ]
    assert perimeter["fixed_input_comparison_status"] == "pass"
    assert INPUT_FILES["fed_holdings"] in compiled.changed_inputs
    assert repeated.compiled_inputs_digest == compiled.compiled_inputs_digest
    assert (
        repeated.manifest["open04_change_perimeter"][
            "fixed_adapter_input_records_sha256"
        ]
        == perimeter["fixed_adapter_input_records_sha256"]
    )
    assert sha256_file(
        repeated.forecast_inputs_dir / INPUT_FILES["fed_holdings"]
    ) == sha256_file(
        compiled.forecast_inputs_dir / INPUT_FILES["fed_holdings"]
    )

    with pytest.raises(CompilerError, match="must equal"):
        _open04_change_perimeter(
            compiled.baseline_dir / "forecast_inputs",
            compiled.forecast_inputs_dir,
            scenario_changed=set(perimeter["physical_changed_inputs"]),
            materialized_defaults=set(
                perimeter["materialized_default_inputs"]
            ),
            fixed_adapter_inputs=set(),
            changed_inputs=compiled.changed_inputs,
        )

    with pytest.raises(CompilerError, match="outside its approved perimeter"):
        _open04_change_perimeter(
            compiled.baseline_dir / "forecast_inputs",
            compiled.forecast_inputs_dir,
            scenario_changed=set(perimeter["physical_changed_inputs"]),
            materialized_defaults=set(
                perimeter["materialized_default_inputs"]
            ),
            fixed_adapter_inputs={"unexpected-fixed-adapter.csv"},
            changed_inputs=compiled.changed_inputs,
        )


def test_open04_compile_rejects_shortened_simulation_horizon(
    tmp_path: Path,
) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _open04_scenario_mapping(baseline, shock_bp=-25.0)
    scenario["simulation"] = {
        "frequency": "daily",
        "start_date": "2027-01-01",
        "end_date": "2027-01-01",
    }
    spec = CboScenarioSpec.from_mapping(scenario)

    with pytest.raises(
        CompilerError,
        match="full compiled-input horizon",
    ):
        CboScenarioCompiler().compile(
            baseline,
            spec,
            tmp_path / "work",
        )


@pytest.mark.parametrize("mutation", ["duplicate", "missing", "extra"])
def test_open04_change_perimeter_rejects_changed_inputs_drift(
    tmp_path: Path,
    mutation: str,
) -> None:
    baseline = _compiler_baseline(tmp_path)
    compiled = CboScenarioCompiler().compile(
        baseline,
        CboScenarioSpec.from_mapping(
            _open04_scenario_mapping(baseline, shock_bp=-25.0)
        ),
        tmp_path / "work",
    )
    perimeter = compiled.manifest["open04_change_perimeter"]
    changed_inputs = list(compiled.manifest["changed_inputs"])
    if mutation == "duplicate":
        changed_inputs.append(changed_inputs[0])
        message = "duplicate-free"
    elif mutation == "missing":
        changed_inputs.remove(NOMINAL_EVALUATED_SHOCK_FILE)
        message = "must equal"
    else:
        changed_inputs.append("unexpected-open04-input.csv")
        message = "must equal"

    with pytest.raises(CompilerError, match=message):
        _open04_change_perimeter(
            compiled.baseline_dir / "forecast_inputs",
            compiled.forecast_inputs_dir,
            scenario_changed=set(perimeter["physical_changed_inputs"]),
            materialized_defaults=set(
                perimeter["materialized_default_inputs"]
            ),
            changed_inputs=changed_inputs,
        )


def test_compiler_dag_is_independent_of_override_key_order(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    first = _scenario_mapping(baseline)
    first["coupling"]["frn_benchmark"] = "derive_from_scenario_nominal_curve"
    first["overrides"] = {
        "nominal_yield_curve": {"mode": "parallel_bp", "shock_bp": 100},
        "frn_benchmark": {"mode": "linked_to_nominal_curve", "spread_bp": 10},
        "operating_cash": {"mode": "scale_baseline", "scale": 2.0},
        "cash_reconciliation": {"mode": "track_operating_cash_target"},
    }
    second = _scenario_mapping(baseline)
    second["coupling"]["frn_benchmark"] = "derive_from_scenario_nominal_curve"
    second["overrides"] = {
        "cash_reconciliation": {"mode": "track_operating_cash_target"},
        "operating_cash": {"mode": "scale_baseline", "scale": 2.0},
        "frn_benchmark": {"mode": "linked_to_nominal_curve", "spread_bp": 10},
        "nominal_yield_curve": {"mode": "parallel_bp", "shock_bp": 100},
    }

    compiled_first = CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_mapping(first), tmp_path / "work-first")
    compiled_second = CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_mapping(second), tmp_path / "work-second")

    assert compiled_first.compiled_inputs_digest == compiled_second.compiled_inputs_digest


def test_frn_linked_mode_uses_compiled_nominal_curve_not_baseline(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["coupling"]["frn_benchmark"] = "derive_from_scenario_nominal_curve"
    scenario["overrides"] = {
        "nominal_yield_curve": {"mode": "parallel_bp", "shock_bp": 100},
        "frn_benchmark": {"mode": "linked_to_nominal_curve", "spread_bp": 10},
    }

    compiled = CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_mapping(scenario), tmp_path / "work")

    rows = _read_csv(compiled.forecast_inputs_dir / "tdcsim_frn_rate_path.csv")
    assert float(rows[0]["benchmark_rate_decimal"]) == pytest.approx(0.041)


def test_scenario_cpi_recomputes_tips_real_yield_without_explicit_tips_override(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {
        "inflation_cpi": {"mode": "annualized_inflation_shift_bp", "shock_bp": 100, "terminal_rule": "carry_last_scenario_growth"},
    }

    compiled = CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_mapping(scenario), tmp_path / "work")

    rows = _read_csv(compiled.forecast_inputs_dir / "tdcsim_tips_real_yield_path.csv")
    assert "tdcsim_tips_real_yield_path.csv" in compiled.changed_inputs
    assert float(rows[0]["expected_inflation_decimal"]) == pytest.approx(0.03)
    assert float(rows[0]["real_yield_decimal"]) == pytest.approx(0.0)


def test_operating_cash_constant_real_uses_compiled_scenario_cpi(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["coupling"]["operating_cash_inflation"] = "scenario_cpi"
    scenario["overrides"] = {
        "inflation_cpi": {"mode": "cpi_level_scale", "scale": 1.12},
        "operating_cash": {"mode": "constant_real"},
    }

    compiled = CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_mapping(scenario), tmp_path / "work")

    rows = _read_csv(compiled.forecast_inputs_dir / "tdcsim_operating_cash_path.csv")
    assert float(rows[1]["inflation_index_level"]) == pytest.approx(113.12)
    assert float(rows[1]["operating_cash_target_bil"]) == pytest.approx(100.0)
    assert rows[1]["construction_mode"] == "scenario_constant_real"


def test_cash_residual_tracking_uses_compiled_operating_cash(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {
        "operating_cash": {"mode": "scale_baseline", "scale": 2.0},
        "cash_reconciliation": {"mode": "track_operating_cash_target"},
    }

    compiled = CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_mapping(scenario), tmp_path / "work")

    rows = _read_csv(compiled.forecast_inputs_dir / "tdcsim_cash_reconciliation_residual.csv")
    assert float(rows[0]["cash_reconciliation_residual_bil"]) == pytest.approx(0.0)
    assert float(rows[1]["cash_reconciliation_residual_bil"]) == pytest.approx(20.0)
    assert rows[1]["affects_issuance_size"] == "False"


def test_primary_deficit_fy_anchors_write_period_flows_not_annual_value_per_row(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {
        "primary_deficit": {
            "mode": "fy_endpoint_anchors",
            "anchors": [{"fiscal_year": 2027, "value_bil": 1000.0}, {"fiscal_year": 2028, "value_bil": 2000.0}],
        }
    }

    compiled = CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_mapping(scenario), tmp_path / "work")

    rows = _read_csv(compiled.forecast_inputs_dir / "tdcsim_primary_deficit_path.csv")
    by_year: dict[int, float] = {}
    for row in rows:
        by_year[int(row["source_fiscal_year"])] = by_year.get(int(row["source_fiscal_year"]), 0.0) + float(row["primary_deficit_bil"])
    assert by_year[2027] == pytest.approx(1000.0)
    assert by_year[2028] == pytest.approx(2000.0)
    assert float(rows[0]["annual_or_remaining_primary_deficit_bil"]) == pytest.approx(1000.0)


@pytest.mark.parametrize(
    "override",
    [
        {"nominal_yield_curve": {"mode": "parallel_bp", "shock_bp": 100, "interpolation": "pchip_log_tenor"}},
        {"primary_deficit": {"mode": "scale_path", "scale": 1.0, "additive_bil": 999999}},
    ],
)
def test_compiler_boundary_rejects_mode_inapplicable_controls_before_compile(tmp_path: Path, override: dict) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = override

    with pytest.raises(ValueError, match="mode-inapplicable fields"):
        CboScenarioSpec.from_mapping(scenario)


def test_compiler_rejects_frn_file_mode_with_linked_coupling(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    replacement = tmp_path / "frn.csv"
    _write_csv(
        replacement,
        [
            {"period_start": "2027-01-01", "period_end": "2027-01-02", "benchmark_rate_decimal": 0.05},
            {"period_start": "2027-01-02", "period_end": "2027-01-03", "benchmark_rate_decimal": 0.06},
        ],
    )
    scenario = _scenario_mapping(baseline)
    scenario["coupling"]["frn_benchmark"] = "derive_from_scenario_nominal_curve"
    scenario["overrides"] = {
        "frn_benchmark": {
            "mode": "absolute_path_file",
            "file": {"relative_path": "frn.csv", "sha256": sha256_file(replacement), "media_type": "text/csv"},
        }
    }
    scenario_path = tmp_path / "scenario.json"
    write_json(scenario_path, scenario)
    spec = CboScenarioSpec.from_file(scenario_path)

    with pytest.raises(CompilerError, match="independent FRN"):
        CboScenarioCompiler().compile(baseline, spec, tmp_path / "work")


def test_compiler_rejects_tips_file_mode_with_recompute_coupling(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    replacement = tmp_path / "tips.csv"
    _write_csv(
        replacement,
        [
            {"curve_date": "2027-01-01", "tenor_years": 0.25, "real_yield_decimal": 0.01},
            {"curve_date": "2027-01-02", "tenor_years": 0.25, "real_yield_decimal": 0.02},
        ],
    )
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {
        "tips_real_yield": {
            "mode": "absolute_path_file",
            "file": {"relative_path": "tips.csv", "sha256": sha256_file(replacement), "media_type": "text/csv"},
        }
    }
    scenario_path = tmp_path / "scenario.json"
    write_json(scenario_path, scenario)
    spec = CboScenarioSpec.from_file(scenario_path)

    with pytest.raises(CompilerError, match="independent TIPS"):
        CboScenarioCompiler().compile(baseline, spec, tmp_path / "work")


def test_compiler_rejects_file_reference_on_non_file_mode(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {
        "nominal_yield_curve": {
            "mode": "parallel_bp",
            "shock_bp": 10,
            "file": {"relative_path": "curve.csv", "sha256": "0" * 64, "media_type": "text/csv"},
        }
    }
    with pytest.raises(ValueError, match="mode-inapplicable fields.*file"):
        CboScenarioSpec.from_mapping(scenario)


def test_file_backed_override_sha_mismatch_rejected(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {
        "nominal_yield_curve": {
            "mode": "full_surface_file",
            "file": {"relative_path": "curve.csv", "sha256": "0" * 64, "media_type": "text/csv"},
        }
    }
    scenario_path = tmp_path / "scenario.json"
    _write_csv(tmp_path / "curve.csv", [{"curve_date": "2027-01-01", "tenor_years": 0.25, "nominal_rate_decimal": 0.05}])
    write_json(scenario_path, scenario)
    spec = CboScenarioSpec.from_file(scenario_path)

    with pytest.raises(CompilerError, match="SHA-256 mismatch"):
        CboScenarioCompiler().compile(baseline, spec, tmp_path / "work")


def test_file_backed_override_missing_horizon_coverage_rejected(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    replacement = tmp_path / "curve.csv"
    _write_csv(replacement, [{"curve_date": "2027-01-01", "tenor_years": 0.25, "nominal_rate_decimal": 0.05}])
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {
        "nominal_yield_curve": {
            "mode": "full_surface_file",
            "file": {"relative_path": "curve.csv", "sha256": sha256_file(replacement), "media_type": "text/csv"},
        }
    }
    scenario_path = tmp_path / "scenario.json"
    write_json(scenario_path, scenario)

    with pytest.raises(CompilerError, match="row count must match baseline coverage"):
        CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_file(scenario_path), tmp_path / "work")


def test_file_backed_override_duplicate_keys_rejected_even_when_row_count_matches(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    replacement = tmp_path / "curve.csv"
    _write_csv(
        replacement,
        [
            {"curve_date": "2027-01-01", "tenor_years": 0.25, "nominal_rate_decimal": 0.05},
            {"curve_date": "2027-01-01", "tenor_years": 0.25, "nominal_rate_decimal": 0.06},
        ],
    )
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {
        "nominal_yield_curve": {
            "mode": "full_surface_file",
            "file": {"relative_path": "curve.csv", "sha256": sha256_file(replacement), "media_type": "text/csv"},
        }
    }
    scenario_path = tmp_path / "scenario.json"
    write_json(scenario_path, scenario)

    with pytest.raises(CompilerError, match="duplicate keys"):
        CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_file(scenario_path), tmp_path / "work")


def test_file_backed_fiscal_replacements_overwrite_claim_labels(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    replacement = tmp_path / "primary.csv"
    _write_csv(
        replacement,
        [
            {
                "source_fiscal_year": 2027,
                "primary_deficit_bil": 12.0,
                "source_role": "official_cbo_source",
                "runtime_role": "cash_plug",
                "claim_boundary": "bad",
            },
            {
                "source_fiscal_year": 2028,
                "primary_deficit_bil": 24.0,
                "source_role": "official_cbo_source",
                "runtime_role": "cash_plug",
                "claim_boundary": "bad",
            },
        ],
    )
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {
        "primary_deficit": {
            "mode": "absolute_path_file",
            "file": {"relative_path": "primary.csv", "sha256": sha256_file(replacement), "media_type": "text/csv"},
        }
    }
    scenario_path = tmp_path / "scenario.json"
    write_json(scenario_path, scenario)

    compiled = CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_file(scenario_path), tmp_path / "work")

    rows = _read_csv(compiled.forecast_inputs_dir / "tdcsim_primary_deficit_path.csv")
    assert {row["source_role"] for row in rows} == {"scenario_assumption"}
    assert {row["runtime_role"] for row in rows} == {"hard_target"}
    assert {row["claim_boundary"] for row in rows} == {"primary_deficit_scenario_transform_no_plug"}


def test_file_backed_operating_cash_replacements_assign_faithful_runtime_roles(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    replacement = tmp_path / "cash.csv"
    _write_csv(
        replacement,
        [
            {"period_end": "2027-01-01", "operating_cash_target_bil": 80.0, "source_role": "source", "runtime_role": "plug", "claim_boundary": "bad"},
            {"period_end": "2027-01-02", "operating_cash_target_bil": 90.0, "source_role": "source", "runtime_role": "plug", "claim_boundary": "bad"},
        ],
    )
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {
        "operating_cash": {
            "mode": "aggregate_path_file",
            "file": {"relative_path": "cash.csv", "sha256": sha256_file(replacement), "media_type": "text/csv"},
        }
    }
    scenario_path = tmp_path / "scenario.json"
    write_json(scenario_path, scenario)

    compiled = CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_file(scenario_path), tmp_path / "work")

    rows = _read_csv(compiled.forecast_inputs_dir / "tdcsim_operating_cash_path.csv")
    assert {row["source_role"] for row in rows} == {"scenario_assumption"}
    assert [row["runtime_role"] for row in rows] == [
        OPERATING_CASH_OPENING_STATE_ROLE,
        OPERATING_CASH_COMPARISON_ROLE,
    ]
    assert {row["claim_boundary"] for row in rows} == {"operating_cash_proxy_not_debt_target_or_issuance_supply"}


def test_holder_preferences_reject_cb_auction_share_when_baseline_fed_target_active(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {"holder_preferences": {"mode": "static_shares", "rows": _holder_preference_rows(cb_share=0.10)}}

    with pytest.raises(ValueError, match="CB auction share"):
        CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_mapping(scenario), tmp_path / "work")


def test_holder_preferences_preserve_existing_audit_cells(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {"holder_preferences": {"mode": "static_shares", "rows": _holder_preference_rows(cb_share=0.0)}}

    compiled = CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_mapping(scenario), tmp_path / "work")

    rows = _read_csv(compiled.forecast_inputs_dir / "tdcsim_holder_profile_assumptions.csv")
    existing = {
        row["holder_type"]: row
        for row in rows
        if row["holder_type"] in {"Banks", "Private", "CB"}
    }
    assert {row["source_role"] for row in existing.values()} == {""}
    assert {row["runtime_role"] for row in existing.values()} == {""}
    assert {row["claim_boundary"] for row in existing.values()} == {""}
    assert {row["scenario_transform"] for row in existing.values()} == {""}
    added = [
        row for row in rows if row["holder_type"] not in existing
    ]
    assert {row["source_role"] for row in added} == {"scenario_assumption"}
    assert {row["scenario_transform"] for row in added} == {"static_shares"}


def test_holder_compiler_changes_only_selected_top_level_cells() -> None:
    header = [
        "holder_type",
        "holder_subbucket",
        "source_role",
        "runtime_role",
        "claim_boundary",
        "scenario_transform",
        "bonds_pct",
        "bonds_route_share",
    ]
    baseline = [
        {
            "holder_type": "Banks",
            "holder_subbucket": "",
            "source_role": "baseline_assumption",
            "runtime_role": "memo_only",
            "claim_boundary": "baseline boundary",
            "scenario_transform": "none",
            "bonds_pct": "0.10526315789473685",
            "bonds_route_share": "",
        },
        {
            "holder_type": "Foreign",
            "holder_subbucket": "",
            "source_role": "baseline_assumption",
            "runtime_role": "memo_only",
            "claim_boundary": "baseline boundary",
            "scenario_transform": "none",
            "bonds_pct": "0.2631578947368421",
            "bonds_route_share": "",
        },
        {
            "holder_type": "Private",
            "holder_subbucket": "",
            "source_role": "baseline_assumption",
            "runtime_role": "memo_only",
            "claim_boundary": "baseline boundary",
            "scenario_transform": "none",
            "bonds_pct": "0.631578947368421",
            "bonds_route_share": "",
        },
        {
            "holder_type": "Private",
            "holder_subbucket": "domestic_nonbank_deposit_funded",
            "source_role": "scenario_assumption",
            "runtime_role": "memo_only",
            "claim_boundary": "private route boundary",
            "scenario_transform": "static_routes",
            "bonds_pct": "",
            "bonds_route_share": "0.95",
        },
        {
            "holder_type": "Private",
            "holder_subbucket": "mmf_cash_fund_route",
            "source_role": "scenario_assumption",
            "runtime_role": "memo_only",
            "claim_boundary": "private route boundary",
            "scenario_transform": "static_routes",
            "bonds_pct": "",
            "bonds_route_share": "0.05",
        },
    ]
    override = {
        "mode": "static_shares",
        "rows": [
            {
                "security_type": "bonds",
                "shares": {
                    "Banks": 0.11526315789473685,
                    "CB": 0.0,
                    "FedInternal": 0.0,
                    "Foreign": 0.2631578947368421,
                    "Private": 0.621578947368421,
                    "TrustFunds": 0.0,
                },
            }
        ],
    }

    compiled = _compile_holder_preferences(
        baseline,
        header,
        override,
        fed_stock_target_active=False,
    )

    assert compiled[0]["bonds_pct"] == "0.11526315789473685"
    assert compiled[2]["bonds_pct"] == "0.621578947368421"
    assert compiled[1] == baseline[1]
    assert compiled[3:5] == baseline[3:]
    for index in (0, 2):
        assert {
            key
            for key in header
            if compiled[index].get(key) != baseline[index].get(key)
        } == {"bonds_pct"}


def test_dated_holder_preferences_materialize_engine_event_artifact(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {
        "holder_preferences": {
            "mode": "dated_static_shares",
            "rows": [
                {
                    "effective_date": "2030-01-15",
                    "security_type": "bills",
                    "shares": {"Banks": 1.0, "CB": 0.0, "Foreign": 0.0, "Private": 0.0, "TrustFunds": 0.0, "FedInternal": 0.0},
                }
            ],
        }
    }

    compiled = CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_mapping(scenario), tmp_path / "work")

    artifact = compiled.forecast_inputs_dir / HOLDER_PREFERENCE_EVENTS_FILE
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert artifact.exists()
    assert HOLDER_PREFERENCE_EVENTS_FILE in compiled.changed_inputs
    assert any(item["path"] == HOLDER_PREFERENCE_EVENTS_FILE for item in compiled.manifest["input_hashes"])
    assert payload["scenario_transform"] == "dated_static_shares"
    assert payload["events"][0]["actions"][0]["parameter_path"] == "sector_preferences.Banks.bills_pct"


def test_issuance_mix_override_materializes_hashed_compiled_artifact(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {"issuance_mix": _issuance_mix_override()}

    compiled = CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_mapping(scenario), tmp_path / "work")

    artifact = compiled.forecast_inputs_dir / ISSUANCE_MIX_FILE
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert artifact.exists()
    assert ISSUANCE_MIX_FILE in compiled.changed_inputs
    assert any(item["path"] == ISSUANCE_MIX_FILE for item in compiled.manifest["input_hashes"])
    assert payload["mode"] == "replace_shares"
    assert payload["selection_status"] == "scenario_override"
    assert payload["security_shares"]["tips"] == pytest.approx(0.08)
    assert compiled.manifest["materialized_defaults"] == sorted(
        (OPENING_RUNTIME_STATE_FILE, RUNTIME_ASSUMPTIONS_FILE)
    )
    assert compiled.manifest["materialized_default_count"] == 2


@pytest.mark.parametrize(
    "target, expected_path",
    [
        (0.25, [{"date": None, "bill_share_target": 0.25}]),
        (
            [
                {"date": "2027-01-01", "bill_share_target": 0.2},
                {"date": "2027-06-30", "bill_share_target": 0.3},
            ],
            [
                {"date": "2027-01-01", "bill_share_target": 0.2},
                {"date": "2027-06-30", "bill_share_target": 0.3},
            ],
        ),
    ],
)
def test_bill_share_override_replaces_only_the_target(tmp_path: Path, target, expected_path) -> None:
    """A scenario moves the bill share; the auction-measured term shares stay those of
    the package, so the runtime profile must carry the scenario path over them."""

    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {"issuance_mix": {"mode": "bill_share_target_v1", "bill_share_target": target}}

    compiled = CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_mapping(scenario), tmp_path / "work")

    payload = json.loads((compiled.forecast_inputs_dir / ISSUANCE_MIX_FILE).read_text(encoding="utf-8"))
    assert payload["selection_status"] == "scenario_override"
    assert payload["bill_share_target_path"] == expected_path
    assert ISSUANCE_MIX_FILE not in compiled.manifest["materialized_defaults"]
    profile = runner_module._issuance_profile(compiled.forecast_inputs_dir)
    assert profile["mode"] == "bill_share_target_v1"
    assert profile["bill_share_target_path"] == expected_path
    assert [term["weeks"] for term in profile["bill_terms"]] == [4, 13, 26]


def test_tenor_transfer_compiles_separately_from_historical_calibration(tmp_path: Path) -> None:
    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    compiler = CboScenarioCompiler()

    def compile_inputs(name):
        return compiler.compile(baseline, CboScenarioSpec.from_mapping(scenario), tmp_path / name).forecast_inputs_dir

    original = compile_inputs("base")
    transfer = {
        "kind": "nominal", "from_tenors": [10, 30], "to_tenor": 2,
        "path": [{"date": "2027-01-01", "fraction": 0.65}],
    }
    scenario["overrides"] = {"issuance_mix": {
        "mode": "bill_share_target_v1", "bill_share_target": 0.18, "tenor_transfer": transfer,
    }}
    inputs = compile_inputs("shift")
    profile = runner_module._issuance_profile(inputs)
    assert profile["tenor_transfer"] == transfer
    assert profile["bill_share_target_path"] == [{"date": None, "bill_share_target": 0.18}]
    assert (inputs / CALIBRATION_FILE).read_bytes() == (original / CALIBRATION_FILE).read_bytes()
    artifact = inputs / ISSUANCE_MIX_FILE
    payload = json.loads(artifact.read_text())
    write_json(artifact, {**payload, "selection_status": "configured_default"})
    with pytest.raises(runner_module.RunnerError, match="must be a scenario override"):
        runner_module._issuance_profile(inputs)
    original_profile = runner_module._issuance_profile(original)
    for field in ("mode", "bill_terms", "coupon_terms", "settlement_calendar"):
        assert profile[field] == original_profile[field]
    for index, (field, value, error) in enumerate([
        ("from_tenors", [20, 30], "absent"), ("to_tenor", 10, "distinct"),
        ("path", [{"date": "2027-02-01", "fraction": 0}, {"date": "2027-01-01", "fraction": 0.1}], "increasing"),
    ]):
        scenario["overrides"]["issuance_mix"]["tenor_transfer"] = {**transfer, field: value}
        with pytest.raises(CompilerError, match=error):
            compile_inputs(f"invalid-{index}")
    # A fraction near 1 leaves donor auctions below the issuance tolerance; the spec refuses it.
    for fraction in (1.0, 0.9999999999999999):
        scenario["overrides"]["issuance_mix"]["tenor_transfer"] = {
            **transfer, "path": [{"date": "2027-01-01", "fraction": fraction}],
        }
        with pytest.raises(SchemaValidationError, match="maximum 0.99"):
            CboScenarioSpec.from_mapping(scenario)


def test_hard_debt_path_closure_keeps_the_fixed_share_default(tmp_path: Path) -> None:
    """Runs on cbo_public_debt_target (the RateWall marginal pairs) predate the
    bill-share rule and must keep the fixed-share mix they were built on, also on a
    package without an auction calibration; OPEN-04 does the same."""

    package, attestation = _write_compiler_package(tmp_path, include_issuance_calibration=False)
    baseline = CboBaselinePackage.open(package, attestation_path=attestation)
    scenario = _scenario_mapping(baseline)
    scenario["funding_closure"] = {"mode": "cbo_public_debt_target"}
    compiled = CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_mapping(scenario), tmp_path / "hard")
    payload = json.loads((compiled.forecast_inputs_dir / ISSUANCE_MIX_FILE).read_text(encoding="utf-8"))
    assert payload["mode"] == "default_tdcsim_cbo_runner_profile"
    assert payload["security_shares"] == {"bills": 0.225, "notes": 0.495, "bonds": 0.18, "tips": 0.06, "frn": 0.04}

    # A verifier recompiling a recorded hard-mode run gets the same bytes.
    undeclared = CboScenarioCompiler().compile(
        baseline,
        CboScenarioSpec.from_mapping(_scenario_mapping(baseline)),
        tmp_path / "recompile",
        funding_closure_mode="cbo_public_debt_target",
    )
    assert sha256_file(undeclared.forecast_inputs_dir / ISSUANCE_MIX_FILE) == sha256_file(
        compiled.forecast_inputs_dir / ISSUANCE_MIX_FILE
    )


def test_hard_debt_path_closure_can_opt_into_the_bill_share_rule(tmp_path: Path) -> None:
    """The fixed-share default is a default only; an explicit rule still applies."""

    baseline = _compiler_baseline(tmp_path)
    scenario = _scenario_mapping(baseline)
    scenario["funding_closure"] = {"mode": "cbo_public_debt_target"}
    scenario["overrides"] = {"issuance_mix": {"mode": "bill_share_target_v1", "bill_share_target": 0.25}}
    compiled = CboScenarioCompiler().compile(baseline, CboScenarioSpec.from_mapping(scenario), tmp_path / "work")
    payload = json.loads((compiled.forecast_inputs_dir / ISSUANCE_MIX_FILE).read_text(encoding="utf-8"))
    assert payload["mode"] == "bill_share_target_v1"


def test_bill_share_rule_requires_the_package_calibration(tmp_path: Path) -> None:
    """Without auction data there is no measured mix; compiling must not invent one."""

    package, attestation = _write_compiler_package(tmp_path, include_issuance_calibration=False)
    baseline = CboBaselinePackage.open(package, attestation_path=attestation)

    with pytest.raises(CompilerError, match="issuance calibration is missing"):
        CboScenarioCompiler().compile(
            baseline, CboScenarioSpec.from_mapping(_scenario_mapping(baseline)), tmp_path / "work"
        )


def test_runner_rejects_rule_whose_calibration_bytes_changed(tmp_path: Path) -> None:
    """The compiled rule binds the calibration it was built from."""

    baseline = _compiler_baseline(tmp_path)
    compiled = CboScenarioCompiler().compile(
        baseline, CboScenarioSpec.from_mapping(_scenario_mapping(baseline)), tmp_path / "work"
    )
    calibration = compiled.forecast_inputs_dir / "tdcsim_issuance_calibration.json"
    payload = json.loads(calibration.read_text(encoding="utf-8"))
    payload["bill_share_target"] = 0.9
    calibration.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(runner_module.RunnerError, match="does not match the calibration bytes"):
        runner_module._issuance_profile(compiled.forecast_inputs_dir)


def test_derived_mmf_override_preserves_inherited_fiscal_selector_and_status(
    tmp_path: Path,
) -> None:
    package, attestation = _write_compiler_package(
        tmp_path,
        derived_package=True,
        carry_opening_runtime_state=True,
        carry_runtime_assumptions=True,
    )
    baseline = CboBaselinePackage.open(package, attestation_path=attestation)
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {
        "mmf_deposit_pass_through": {"mode": "fixed_fraction", "value": 0.82}
    }

    compiled = CboScenarioCompiler().compile(
        baseline,
        CboScenarioSpec.from_mapping(scenario),
        tmp_path / "work",
    )
    runtime = json.loads(
        (compiled.forecast_inputs_dir / RUNTIME_ASSUMPTIONS_FILE).read_text(
            encoding="utf-8"
        )
    )

    assert runtime["fiscal_incidence_policy_id"] == "central"
    assert runtime["fiscal_incidence_policy_status"] == "configured_default"
    assert runtime["mmf_deposit_pass_through"] == pytest.approx(0.82)
    assert runtime["mmf_deposit_pass_through_status"] == "scenario_override"


def test_derived_fiscal_override_updates_status_without_resetting_inherited_mmf(
    tmp_path: Path,
) -> None:
    package, attestation = _write_compiler_package(
        tmp_path,
        derived_package=True,
        carry_opening_runtime_state=True,
        carry_runtime_assumptions=True,
    )
    baseline = CboBaselinePackage.open(package, attestation_path=attestation)
    scenario = _scenario_mapping(baseline)
    scenario["overrides"] = {
        "fiscal_incidence": {
            "mode": "static_shares",
            "domestic_ultimate_share": 0.50,
            "rest_of_world_share": 0.25,
            "foreign_official_share": 0.25,
            "other_share": 0.0,
        }
    }

    compiled = CboScenarioCompiler().compile(
        baseline,
        CboScenarioSpec.from_mapping(scenario),
        tmp_path / "work",
    )
    runtime = json.loads(
        (compiled.forecast_inputs_dir / RUNTIME_ASSUMPTIONS_FILE).read_text(
            encoding="utf-8"
        )
    )

    assert runtime["fiscal_incidence_policy_id"] == "central"
    assert runtime["fiscal_incidence_policy_status"] == "scenario_override"
    assert runtime["mmf_deposit_pass_through"] == pytest.approx(0.73)
    assert runtime["mmf_deposit_pass_through_status"] == "scenario_override"


def test_compiler_rejects_directory_baseline_without_package_digest(tmp_path: Path) -> None:
    package, attestation = _write_compiler_package(tmp_path)
    baseline_zip = CboBaselinePackage.open(package, attestation_path=attestation)
    directory = baseline_zip.materialize(tmp_path / "directory-baseline")
    baseline_dir = CboBaselinePackage.open(directory, attestation_path=attestation, verify=False)
    scenario = _scenario_mapping(baseline_zip)
    spec = CboScenarioSpec.from_mapping(scenario)

    with pytest.raises(CompilerError, match="zip baseline"):
        CboScenarioCompiler().compile(baseline_dir, spec, tmp_path / "work")


def test_compiler_rejects_derived_package_missing_carried_opening_state(
    tmp_path: Path,
) -> None:
    package, attestation = _write_compiler_package(
        tmp_path,
        derived_package=True,
    )
    baseline = CboBaselinePackage.open(package, attestation_path=attestation)
    spec = CboScenarioSpec.from_mapping(_scenario_mapping(baseline))

    with pytest.raises(CompilerError, match="requires carried tdcsim_opening_runtime_state.json"):
        CboScenarioCompiler().compile(baseline, spec, tmp_path / "work")


def test_compiler_selects_governed_package_central_policy_id(
    tmp_path: Path,
) -> None:
    scenario_id = "cbo_full_horizon_local_smoke_3m"
    package, attestation = _write_compiler_package(
        tmp_path,
        scenario_id=scenario_id,
        fiscal_policy_ids=(
            f"{scenario_id}_central_99du_1ru",
            f"{scenario_id}_sensitivity_100du_0ru",
            f"{scenario_id}_sensitivity_95du_5ru",
        ),
    )
    baseline = CboBaselinePackage.open(package, attestation_path=attestation)
    compiled = CboScenarioCompiler().compile(
        baseline,
        CboScenarioSpec.from_mapping(_scenario_mapping(baseline)),
        tmp_path / "work",
    )
    runtime = json.loads(
        (compiled.forecast_inputs_dir / RUNTIME_ASSUMPTIONS_FILE).read_text(
            encoding="utf-8"
        )
    )

    assert runtime["fiscal_incidence_policy_id"] == (
        f"{scenario_id}_central_99du_1ru"
    )


def test_compiler_rejects_ambiguous_configured_default_policy(
    tmp_path: Path,
) -> None:
    package, attestation = _write_compiler_package(
        tmp_path,
        fiscal_policy_ids=(
            "first_central_99du_1ru",
            "second_central_99du_1ru",
        ),
    )
    baseline = CboBaselinePackage.open(package, attestation_path=attestation)

    with pytest.raises(
        CompilerError,
        match="exactly one configured-default central policy ID",
    ):
        CboScenarioCompiler().compile(
            baseline,
            CboScenarioSpec.from_mapping(_scenario_mapping(baseline)),
            tmp_path / "work",
        )


def test_compiler_materializes_opening_fed_stock_identity(
    tmp_path: Path,
) -> None:
    package, attestation = _write_compiler_package(
        tmp_path,
        include_opening_fed_target=False,
    )
    baseline = CboBaselinePackage.open(package, attestation_path=attestation)
    compiled = CboScenarioCompiler().compile(
        baseline,
        CboScenarioSpec.from_mapping(_scenario_mapping(baseline)),
        tmp_path / "work",
    )
    fed_rows = _read_csv(
        compiled.forecast_inputs_dir / "tdcsim_fed_holdings_path.csv"
    )
    opening = [
        row for row in fed_rows if row["period_end"] == "2027-01-01"
    ]

    assert len(opening) == 1
    assert float(opening[0]["cbo_fed_holdings_target_bil"]) == pytest.approx(
        100.0
    )
    assert opening[0]["source_status"] == (
        "compiler_materialized_opening_fed_stock_target_identity"
    )
    assert "tdcsim_fed_holdings_path.csv" in compiled.changed_inputs


def _compiler_baseline(tmp_path: Path) -> CboBaselinePackage:
    package, attestation = _write_compiler_package(tmp_path)
    return CboBaselinePackage.open(package, attestation_path=attestation)


def _scenario_mapping(baseline: CboBaselinePackage) -> dict:
    return {
        "schema_version": "tdcsim_cbo_scenario_v1",
        "scenario_id": "compiler_noop_v1",
        "baseline": {
            "package_id": baseline.package_id,
            "package_sha256": baseline.package_sha256,
            "manifest_sha256": baseline.manifest_sha256,
            "release_attestation_sha256": baseline.attestation.sha256,
        },
        "provenance": {"kind": "user_stress_assumption", "label": "Compiler test"},
        "coupling": {
            "frn_benchmark": "independent_explicit_path",
            "tips_real_yield": "recompute_from_nominal_and_scenario_inflation",
            "operating_cash_inflation": "baseline_cpi",
            "primary_deficit_to_debt_target": "independent_no_plug",
        },
        "overrides": {},
        "output": {"profile": "compact", "compression": "gzip"},
    }


def _open04_scenario_mapping(
    baseline: CboBaselinePackage,
    *,
    shock_bp: float,
) -> dict:
    scenario = _scenario_mapping(baseline)
    scenario["scenario_id"] = (
        "open04_low_cost_high_tdc_v1"
        if shock_bp < 0.0
        else "open04_low_tdc_high_cost_v1"
    )
    scenario["coupling"] = {
        "frn_benchmark": "independent_explicit_path",
        "tips_real_yield": "independent_explicit_path",
        "operating_cash_inflation": "baseline_cpi",
        "primary_deficit_to_debt_target": "independent_no_plug",
    }
    scenario["overrides"] = {
        "issuance_mix": _issuance_mix_override(),
        "nominal_yield_curve": {
            "mode": "evaluated_additive_key_rate_bp",
            "application": "post_baseline_evaluation",
            "interpolation": "log_tenor_linear",
            "lower_endpoint": "zero_at_or_below_first_key",
            "upper_endpoint": "flat_at_or_above_last_key",
            "time_profile": "constant_across_curve_dates",
            "compounding": "none",
            "shocks": [
                {"tenor_years": 2.0, "shock_bp": -0.0},
                {"tenor_years": 10.0, "shock_bp": shock_bp},
            ],
        },
    }
    return scenario


def _holder_preference_rows(*, cb_share: float = 0.0) -> list[dict]:
    private_share = 1.0 - cb_share
    return [
        {
            "security_type": security_type,
            "shares": {
                "Banks": 0.0,
                "CB": cb_share,
                "Foreign": 0.0,
                "Private": private_share,
                "TrustFunds": 0.0,
                "FedInternal": 0.0,
            },
        }
        for security_type in ("bills", "notes", "bonds", "tips", "frn")
    ]


def _issuance_mix_override() -> dict:
    return {
        "mode": "replace_shares",
        "tips_share": 0.08,
        "frn_share": 0.04,
        "fixed_remainder_shares": {"bills": 0.30, "notes": 0.50, "bonds": 0.20},
        "maturity_distributions": {
            "bills": [{"maturity_years": 0.5, "share": 1.0}],
            "notes": [{"maturity_years": 5.0, "share": 1.0}],
            "bonds": [{"maturity_years": 20.0, "share": 1.0}],
            "tips": [{"maturity_years": 10.0, "share": 1.0}],
            "frn": [{"maturity_years": 2.0, "share": 1.0}],
        },
        "negative_issuance_action": "retire_shortest_public_marketable",
    }


def _write_compiler_package(
    tmp_path: Path,
    *,
    derived_package: bool = False,
    carry_opening_runtime_state: bool = False,
    carry_runtime_assumptions: bool = False,
    scenario_id: str = "compiler_fixture",
    fiscal_policy_ids: tuple[str, ...] = ("central",),
    include_opening_fed_target: bool = True,
    include_issuance_calibration: bool = True,
) -> tuple[Path, Path]:
    package_dir = tmp_path / "compiler_pkg"
    inputs = package_dir / "forecast_inputs"
    inputs.mkdir(parents=True)
    if include_issuance_calibration:
        write_fixture_issuance_calibration(inputs)
    (package_dir / "requirements.lock.txt").write_text("pandas==0\n", encoding="utf-8")
    lock_sha = sha256_file(package_dir / "requirements.lock.txt")

    _write_csv(
        inputs / "tdcsim_yield_curve_surface.csv",
        [
            {"scenario_id": scenario_id, "curve_date": "2027-01-01", "tenor_years": 0.25, "nominal_rate_decimal": 0.03, "nominal_rate": 3.0},
            {"scenario_id": scenario_id, "curve_date": "2027-01-01", "tenor_years": 2.0, "nominal_rate_decimal": 0.032, "nominal_rate": 3.2},
            {"scenario_id": scenario_id, "curve_date": "2027-01-01", "tenor_years": 10.0, "nominal_rate_decimal": 0.04, "nominal_rate": 4.0},
            {"scenario_id": scenario_id, "curve_date": "2027-01-02", "tenor_years": 0.25, "nominal_rate_decimal": 0.031, "nominal_rate": 3.1},
            {"scenario_id": scenario_id, "curve_date": "2027-01-02", "tenor_years": 2.0, "nominal_rate_decimal": 0.033, "nominal_rate": 3.3},
            {"scenario_id": scenario_id, "curve_date": "2027-01-02", "tenor_years": 10.0, "nominal_rate_decimal": 0.041, "nominal_rate": 4.1},
        ],
    )
    _write_csv(
        inputs / "tdcsim_frn_rate_path.csv",
        [
            {"period_start": "2027-01-01", "period_end": "2027-01-02", "benchmark_rate_decimal": 0.02, "auction_high_rate_decimal": 0.02, "money_market_yield_decimal": 0.02, "affects_issuance_size": True},
            {"period_start": "2027-01-02", "period_end": "2027-01-03", "benchmark_rate_decimal": 0.021, "auction_high_rate_decimal": 0.021, "money_market_yield_decimal": 0.021, "affects_issuance_size": True},
        ],
    )
    _write_csv(
        inputs / "tdcsim_tips_cpi_path.csv",
        [
            {"month": "2027-01-01", "cbo_cpi_u_index": 100.0, "tips_cpi_u_index": 101.0, "terminal_annualized_cpi_growth_decimal": 0.02},
            {"month": "2027-02-01", "cbo_cpi_u_index": 101.0, "tips_cpi_u_index": 102.0, "terminal_annualized_cpi_growth_decimal": 0.02},
        ],
    )
    _write_csv(
        inputs / "tdcsim_tips_real_yield_path.csv",
        [
            {"curve_date": "2027-01-01", "tenor_years": 0.25, "nominal_rate_decimal": 0.03, "expected_inflation_decimal": 0.01, "real_yield_decimal": 0.02},
            {"curve_date": "2027-01-02", "tenor_years": 0.25, "nominal_rate_decimal": 0.031, "expected_inflation_decimal": 0.01, "real_yield_decimal": 0.021},
        ],
    )
    _write_csv(
        inputs / "tdcsim_operating_cash_path.csv",
        [
            {"period_end": "2027-01-01", "operating_cash_target_bil": 100.0, "tga_target_bil": 90.0, "ttl_target_bil": 5.0, "other_operating_cash_target_bil": 5.0, "inflation_index_level": 100.0},
            {"period_end": "2027-01-02", "operating_cash_target_bil": 110.0, "tga_target_bil": 99.0, "ttl_target_bil": 6.0, "other_operating_cash_target_bil": 5.0, "inflation_index_level": 101.0},
        ],
    )
    _write_csv(
        inputs / "tdcsim_cash_reconciliation_residual.csv",
        [
            {"period_end": "2027-01-01", "cash_reconciliation_residual_bil": 0.0, "affects_issuance_size": True},
            {"period_end": "2027-01-02", "cash_reconciliation_residual_bil": 0.0, "affects_issuance_size": True},
        ],
    )
    _write_csv(
        inputs / "tdcsim_primary_deficit_path.csv",
        [
            {"source_fiscal_year": 2027, "primary_deficit_bil": 10.0, "annual_or_remaining_primary_deficit_bil": 100.0},
            {"source_fiscal_year": 2028, "primary_deficit_bil": 20.0, "annual_or_remaining_primary_deficit_bil": 200.0},
        ],
    )
    _write_csv(
        inputs / "tdcsim_debt_stock_path.csv",
        [
            {"period_end": "2027-01-01", "source_fiscal_year": 2027, "cbo_federal_debt_held_public_target_bil": 1000.0, "marketable_treasury_public_target_bil": 900.0},
            {"period_end": "2027-01-02", "source_fiscal_year": 2028, "cbo_federal_debt_held_public_target_bil": 1100.0, "marketable_treasury_public_target_bil": 1000.0},
        ],
    )
    _write_csv(
        inputs / "tdcsim_fed_holdings_path.csv",
        [
            {"period_end": "2027-01-01", "source_fiscal_year": 2027, "holder_type": "CB", "cbo_fed_holdings_target_bil": 100.0},
            {"period_end": "2027-01-02", "source_fiscal_year": 2028, "holder_type": "CB", "cbo_fed_holdings_target_bil": 100.0},
        ][0 if include_opening_fed_target else 1 :],
    )
    _write_csv(
        inputs / "tdcsim_fiscal_incidence_policy.csv",
        [
            {
                "policy_id": policy_id,
                "du_share": 1.0,
                "ru_share": 0.0,
                "foreign_share": 0.0,
                "other_share": 0.0,
            }
            for policy_id in fiscal_policy_ids
        ],
    )
    _write_csv(
        inputs / "tdcsim_holder_profile_assumptions.csv",
        [
            {"holder_type": "Banks", "bills_pct": 0.5, "notes_pct": 0.5, "bonds_pct": 0.5, "tips_pct": 0.5, "frn_pct": 0.5},
            {"holder_type": "Private", "bills_pct": 0.5, "notes_pct": 0.5, "bonds_pct": 0.5, "tips_pct": 0.5, "frn_pct": 0.5},
            {"holder_type": "CB", "bills_pct": 0.0, "notes_pct": 0.0, "bonds_pct": 0.0, "tips_pct": 0.0, "frn_pct": 0.0},
        ],
    )
    _write_csv(
        inputs / "tdcsim_opening_portfolio.csv",
        [
            {
                "BondID": 1,
                "SecurityType": "Fixed",
                "FaceValue": 100.0,
                "AdjustedPrincipal": 0.0,
                "HolderType": "CB",
                "Status": "Active",
            }
        ],
    )
    if carry_opening_runtime_state:
        write_json(
            inputs / OPENING_RUNTIME_STATE_FILE,
            {
                "schema_version": "tdcsim_cbo_opening_runtime_state_v1",
                "opening_state_date": "2027-01-01",
                "initial_values": {
                    "reserves": 2800.0,
                    "tdc_level": 15.0,
                    "tga": 100.0,
                },
                "claim_boundary": "carried_derived_state_fixture",
            },
        )
    if carry_runtime_assumptions:
        write_json(
            inputs / RUNTIME_ASSUMPTIONS_FILE,
            {
                "schema_version": "tdcsim_cbo_runtime_assumptions_v1",
                "fiscal_incidence_policy_id": "central",
                "fiscal_incidence_policy_status": "configured_default",
                "mmf_deposit_pass_through": 0.73,
                "mmf_deposit_pass_through_status": "scenario_override",
                "source_role": "carried_derived_state_fixture",
                "runtime_role": "fiscal_selector_and_deposit_channel_parameters",
                "claim_boundary": "fixture",
            },
        )

    manifest = {
        "schema_version": "tdcsim_cbo_forecast_smoke_manifest_v2",
        "scenario_id": scenario_id,
        "date_range": {
            "opening_state_date": "2027-01-01",
            "actuals_available_as_of": "2027-01-01",
        },
        "trust_anchor": {
            "schema_version": "tdcsim_cbo_package_trust_anchor_v1",
            "code_revision": RELEASE_SHA,
            "dirty_state": False,
            "requirements_lock_sha256": lock_sha,
            "verifier_sha256": VERIFIER_SHA,
        },
    }
    if derived_package:
        manifest["derived_forecast_state"] = {
            "method": "baseline_rollforward_export_v1",
            "opening_state_date": "2027-01-01",
        }
    write_json(package_dir / "manifest.json", manifest)
    write_json(inputs / "source_contract_smoke.json", manifest)

    package = tmp_path / "compiler_pkg.zip"
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(package_dir).as_posix())
    attestation = tmp_path / "compiler_attestation.json"
    write_json(
        attestation,
        {
            "schema_version": "tdcsim_cbo_external_release_attestation_v1",
            "attestation_created_at_utc": "2026-06-24T00:00:00+00:00",
            "release_commit_sha": RELEASE_SHA,
            "release_commit_short": "639c033",
            "branch_state": "detached_release_validation_worktree",
            "worktree_path": "/tmp/tdcsim-cbo-release-639c033",
            "git_status_short": "",
            "dirty_state": False,
            "baseline_package_dir": "output/cbo_forecast_release_bound",
            "baseline_package_zip": "output/cbo_forecast_release_bound_package.zip",
            "baseline_package_zip_sha256": sha256_file(package),
            "baseline_manifest_sha256": sha256_file(package_dir / "manifest.json"),
            "source_contract_sha256": sha256_file(inputs / "source_contract_smoke.json"),
            "verifier_sha256": VERIFIER_SHA,
            "requirements_lock_sha256": lock_sha,
            "manifest_trust_anchor": manifest["trust_anchor"],
            "artifact_hashes_count": 0,
            "required_files_count": 14,
            "scenario_id": "compiler_fixture",
            "run_summaries": [],
            "source_package_used": "test-fixture",
            "validation_grade": "release_reproducible_local_clean_commit",
            "claim_boundary": {"package_role": "test"},
            "unsupported_components": {},
            "commands": [{"name": "unit_fixture", "command": "test", "cwd": str(tmp_path), "exit_code": 0, "stdout_log": "fixture.txt", "stdout_sha256": "0" * 64, "result": "pass"}],
            "attestation_log_hashes": {},
        },
    )
    return package, attestation


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _csv_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        return next(reader)


def _write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
