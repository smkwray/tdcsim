"""Validation helpers for tdcsim.

These checks are intentionally strict enough to prevent silent misconfiguration,
but still lightweight enough to keep the existing simulator structure intact.
"""
from __future__ import annotations

import collections.abc
from typing import Dict, Iterable, List, Sequence, Tuple

from issuance_calibration import active_special_categories, is_rule_profile, validate_rule_profile
from tdc_shared import (
    HOLDER_TYPES,
    MARKETABLE_PREFERENCE_CATEGORIES,
    MATURITY_CATEGORIES,
    PREFERENCE_CATEGORIES,
    PRIVATE_SUBBUCKET_SHARES_KEY,
    PRIVATE_AUCTION_SUBBUCKETS,
    TGA_FLOOR_TOLERANCE,
)

VALID_OVERRIDE_KEYS = frozenset({
    'fiscal_params', 'tga_params', 'yield_curve', 'treasury_issuance_profile',
    'sector_preferences', 'auction_absorption_preferences', 'secondary_target_preferences',
    'events', 'tips_params', 'frn_params', 'nonmarketable_params', 'other_flows',
    'rate_sensitive_demand', 'financing_cost_options',
    'simulation_period', 'yield_curve_surface', 'ratewall_contract', 'ratewall_input_paths',
    'private_mmf_split',
    'funding_rule', 'baseline_input_paths', 'data_vintage', 'operating_cash_policy',
    'public_debt_bridge', 'fiscal_baseline', 'fiscal_incidence_policy', 'budget_interest',
})

VALID_CONFIG_ROOT_KEYS = VALID_OVERRIDE_KEYS | frozenset({
    'initial_values', 'initial_portfolio', 'initial_portfolio_generation',
    'default_issuance_profile', 'policy_issuance_more_notes_fewer_bonds',
    'yield_curve_default', 'yield_curve_lower', 'yield_curve_higher',
    'sector_preferences_default', 'sector_preferences_banks_buy_more',
    'sector_preferences_banks_pref_notes', 'sector_preferences_private_buy_more',
    'scenario_groups', 'scenario_parallel_workers', 'parallel_execution',
    'holder_absorption_calibration',
})

_SHARE_SCHEMA = {
    'du_share': None,
    'ru_share': None,
    'foreign_share': None,
    'other_share': None,
}

CBO_CONFIG_BLOCK_SCHEMAS = {
    'funding_rule': {
        'mode': None,
        'target_scope': None,
        'controlled_scope': None,
        'stock_basis': None,
        'target_enforcement': None,
        'negative_required_issuance_action': None,
        'target_tolerance_bil': None,
        'cash_closure_target_bil': None,
        'validation_floor_bil': None,
        'fed_secondary_sale_buyer_mix': {
            'type': None,
            'basis': None,
        },
    },
    'baseline_input_paths': {
        'source_contract_file': None,
        'source_fixture_file': None,
        'cbo_fiscal_baseline_file': None,
        'current_fy_splice_file': None,
        'debt_stock_path_file': None,
        'primary_deficit_path_file': None,
        'fed_remittance_path_file': None,
        'fed_income_path_file': None,
        'policy_rate_path_file': None,
        'operating_cash_path_file': None,
        'cash_reconciliation_residual_file': None,
        'macro_forecast_path_file': None,
        'yield_curve_surface_file': None,
        'fiscal_incidence_policy_file': None,
        'net_interest_bridge_file': None,
        'holder_absorption_path_file': None,
        'fed_holdings_path_file': None,
        'frn_rate_path_file': None,
        'tips_cpi_path_file': None,
        'tips_real_yield_path_file': None,
    },
    'data_vintage': {
        'forecast_name': None,
        'forecast_publication_date': None,
        'actuals_available_as_of': None,
        'opening_state_date': None,
        'fiscal_actuals_through': None,
        'simulation_start_date': None,
        'simulation_end_date': None,
        'lookahead_policy': None,
        'allow_lookahead': None,
    },
    'operating_cash_policy': {
        'mode': None,
        'fallback_mode': None,
        'operating_cash_definition': None,
        'inflation_index': None,
        'inflation_scalar': None,
        'required_sensitivity_scalars': None,
        'floor_bil': None,
        'enforcement': None,
        'base_balance_bil': None,
        'reserve_settlement_component': None,
    },
    'public_debt_bridge': {
        'mode': None,
        'claim_boundary': None,
        'missing_bridge_action': None,
        'treasury_only_allowed': None,
    },
    'fiscal_baseline': {
        # Existing shipped configs use fiscal_baseline as a YAML anchor for fiscal_params.
        'initial_weekly_spending': None,
        'initial_weekly_taxes': None,
        'spending_growth_qtr': None,
        'tax_growth_qtr': None,
        'du_share_spending': None,
        'du_share_taxes': None,
        # Generic CBO baseline admission keys.
        'primary_deficit_mode': None,
        'net_interest_mode': None,
        'total_deficit_mode': None,
        'current_fy_splice': None,
        'cb_remittance_cash_treatment': None,
    },
    'fiscal_incidence_policy': {
        'mode': None,
        'policy_mode': None,
        'incidence_basis': None,
        'du_share': None,
        'ru_share': None,
        'foreign_share': None,
        'other_share': None,
        'required_sensitivities': _SHARE_SCHEMA,
        'ratewall_compatibility_adapter_allowed': None,
    },
    'budget_interest': {
        'cbo_comparison_role': None,
        'scope_status': None,
        'residual_policy': None,
        'calibration_mode': None,
        'warning_threshold': {'absolute_bil': None, 'percent': None, 'combination': None},
        'red_threshold': {'absolute_bil': None, 'percent': None, 'combination': None},
        'allowed_calibration_modes': None,
        'modeled_interest_affects_cash_and_issuance': None,
        'cbo_reported_interest_affects_cash_and_issuance': None,
    },
}

VALID_NONMARKETABLE_CREDITING_FREQUENCIES = frozenset({'semi-annual', 'annual'})

SUPPORTED_EVENT_PATH_PREFIXES: Tuple[Tuple[str, ...], ...] = (
    ('simulation_period', 'enable_preference_trading'),
    ('fiscal_params',),
    ('tga_params',),
    ('other_flows',),
    ('sector_preferences',),
    ('auction_absorption_preferences',),
    ('secondary_target_preferences',),
    ('yield_curve',),
    ('treasury_issuance_profile',),
    ('tips_params',),
    ('frn_params',),
    ('nonmarketable_params',),
    ('rate_sensitive_demand',),
    ('financing_cost_options',),
)

# Valid leaf keys for each flat parameter block targeted by events.
VALID_EVENT_LEAF_KEYS: Dict[str, frozenset] = {
    'fiscal_params': frozenset({
        'initial_weekly_spending', 'initial_weekly_taxes',
        'spending_growth_qtr', 'tax_growth_qtr',
        'du_share_spending', 'du_share_taxes',
    }),
    'tga_params': frozenset({'target_balance', 'floor'}),
    'other_flows': frozenset({'reserve_transfer', 'cb_net_expense', 'money_minting_transfers'}),
    'tips_params': frozenset({
        'cpi_start_level', 'cpi_annual_inflation', 'ref_cpi_lag_months',
        'default_real_coupon_rate',
    }),
    'frn_params': frozenset({'benchmark_maturity_years', 'default_fixed_spread'}),
    'nonmarketable_params': frozenset({
        'interest_rate_basis_maturities', 'interest_crediting_frequency',
        'initial_holder', 'rate_setting_method',
        'marketable_basket_min_remaining_maturity', 'marketable_basket_types',
        'marketable_basket_weighting',
    }),
}

# Parameter blocks where paths follow holder.category_pct pattern
HOLDER_PREF_BLOCKS: frozenset = frozenset({
    'sector_preferences', 'auction_absorption_preferences', 'secondary_target_preferences',
})

# Parameter blocks with complex nested structure validated elsewhere
COMPLEX_REPLACEMENT_BLOCKS: frozenset = frozenset({
    'yield_curve', 'treasury_issuance_profile', 'rate_sensitive_demand', 'financing_cost_options',
    'private_mmf_split',
})

_VALID_RATE_SENSITIVE_SECTIONS = frozenset({'auction', 'secondary'})
_VALID_RATE_SENSITIVE_LEAF_KEYS = frozenset({'yield_beta', 'spread_beta', 'slope_beta', 'intercept'})
_VALID_RATE_SENSITIVE_TOP_LEVEL_KEYS = frozenset({
    'enabled', 'min_multiplier', 'anchor_maturity_years',
    'slope_short_maturity_years', 'slope_long_maturity_years',
    'auction', 'secondary',
})
_VALID_FINANCING_COST_OPTION_KEYS = frozenset({'include_tips_inflation_accretion'})
VALID_COARSE_FREQUENCY_ACTIONS = frozenset({'allow', 'warn', 'error'})
VALID_SIMULATION_PERIOD_KEYS = frozenset({
    'start_date',
    'end_date',
    'frequency',
    'enable_preference_trading',
    'coarse_frequency_action',
    'mode',
    'insert_control_dates',
    'control_dates',
    'interval_convention',
})

_VALID_PREF_CATEGORIES = frozenset({'bills', 'notes', 'bonds', 'tips', 'frn', 'nonmarketable'})
_HOLDER_TYPES_SET = frozenset(HOLDER_TYPES)


def is_supported_event_path(path_keys: Sequence[str]) -> bool:
    path_tuple = tuple(path_keys)
    return any(path_tuple[:len(prefix)] == prefix for prefix in SUPPORTED_EVENT_PATH_PREFIXES)


def validate_event_path(path_keys: Sequence[str]) -> Tuple[bool, str]:
    """Validate a full event parameter path. Returns (is_valid, error_message)."""
    if not path_keys:
        return False, "Empty parameter path."

    root = path_keys[0]

    # Exact match for simulation_period.enable_preference_trading
    if root == 'simulation_period':
        if tuple(path_keys) == ('simulation_period', 'enable_preference_trading'):
            return True, ""
        return False, "Only 'simulation_period.enable_preference_trading' is supported."

    # Full replacement (len == 1)
    if len(path_keys) == 1:
        if root in VALID_EVENT_LEAF_KEYS or root in HOLDER_PREF_BLOCKS or root in COMPLEX_REPLACEMENT_BLOCKS:
            return True, ""
        return False, f"Unknown parameter block '{root}'."

    # Flat leaf-key blocks
    if root in VALID_EVENT_LEAF_KEYS:
        if len(path_keys) == 2 and path_keys[1] in VALID_EVENT_LEAF_KEYS[root]:
            return True, ""
        return False, (
            f"Invalid leaf key '{'.'.join(path_keys[1:])}' for '{root}'. "
            f"Valid keys: {sorted(VALID_EVENT_LEAF_KEYS[root])}"
        )

    # Holder preference blocks: holder.category_pct, or the private route split
    # <key>.<marketable category>.<private route>
    if root in HOLDER_PREF_BLOCKS:
        if (
            len(path_keys) == 4
            and path_keys[1] == PRIVATE_SUBBUCKET_SHARES_KEY
            and path_keys[2] in MARKETABLE_PREFERENCE_CATEGORIES
            and path_keys[3] in PRIVATE_AUCTION_SUBBUCKETS
        ):
            return True, ""
        if len(path_keys) == 2 and path_keys[1] in _HOLDER_TYPES_SET:
            return True, ""
        if len(path_keys) == 3:
            holder, pref_key = path_keys[1], path_keys[2]
            if holder in _HOLDER_TYPES_SET and pref_key.endswith('_pct'):
                cat = pref_key[:-4]
                if cat in _VALID_PREF_CATEGORIES:
                    return True, ""
        return False, f"Invalid path for '{root}': '{'.'.join(path_keys)}'."

    # Complex nested blocks — structural validation
    if root == 'yield_curve':
        if len(path_keys) == 1:
            return True, ""  # Full replacement
        _VALID_YC_KEYS = frozenset({'years', 'rates', 'use_static'})
        if len(path_keys) == 2 and path_keys[1] in _VALID_YC_KEYS:
            return True, ""
        return False, f"Invalid yield_curve path '{'.'.join(path_keys)}'. Valid sub-keys: {sorted(_VALID_YC_KEYS)}"

    if root == 'treasury_issuance_profile':
        if len(path_keys) == 1:
            return True, ""  # Full replacement
        _VALID_TIP_L1 = frozenset(MATURITY_CATEGORIES) | frozenset({'TIPS', 'FRN', 'NonMarketable', 'remainder_maturity_years'})
        if path_keys[1] not in _VALID_TIP_L1:
            return False, f"Invalid issuance profile category '{path_keys[1]}'"
        if len(path_keys) == 2:
            return True, ""  # Full category replacement
        _VALID_CAT_KEYS = frozenset({'category_cutoff_years', 'target_percentage_of_remainder',
                                     'maturities', 'maturity_distribution', 'target_percentage'})
        if len(path_keys) == 3 and path_keys[2] in _VALID_CAT_KEYS:
            return True, ""
        return False, f"Invalid issuance profile path '{'.'.join(path_keys)}'"

    return False, f"Unsupported parameter block '{root}'."


def _assert_nonnegative(value: float, name: str, errors: List[str]) -> None:
    try:
        if float(value) < -TGA_FLOOR_TOLERANCE:
            errors.append(f"{name} must be non-negative. Found {value}.")
    except Exception:
        errors.append(f"{name} must be numeric. Found {value!r}.")


def validate_yield_curve(yield_curve: dict, label: str = 'yield_curve') -> List[str]:
    errors: List[str] = []
    if not isinstance(yield_curve, collections.abc.Mapping):
        return [f"{label} must be a mapping."]
    years = yield_curve.get('years', [])
    rates = yield_curve.get('rates', [])
    if not isinstance(years, list) or not isinstance(rates, list):
        return [f"{label}.years and {label}.rates must be lists."]
    if len(years) == 0:
        errors.append(f"{label}.years is empty.")
    if len(years) != len(rates):
        errors.append(f"{label}.years and {label}.rates must have the same length.")
        return errors
    prev_year = None
    for idx, (year, rate) in enumerate(zip(years, rates)):
        _assert_nonnegative(year, f"{label}.years[{idx}]", errors)
        try:
            year = float(year)
            if prev_year is not None and year <= prev_year:
                errors.append(f"{label}.years must be strictly increasing. Found {year} after {prev_year}.")
            prev_year = year
        except Exception:
            errors.append(f"{label}.years[{idx}] must be numeric. Found {year!r}.")
        try:
            float(rate)
        except Exception:
            errors.append(f"{label}.rates[{idx}] must be numeric. Found {rate!r}.")
    return errors


def validate_issuance_profile(issuance_profile: dict, label: str = 'treasury_issuance_profile') -> List[str]:
    errors: List[str] = []
    if not isinstance(issuance_profile, collections.abc.Mapping):
        return [f"{label} must be a mapping."]
    if is_rule_profile(issuance_profile):
        return validate_rule_profile(issuance_profile, label=label)
    if 'tenor_transfer' in issuance_profile:
        errors.append(f"{label}.tenor_transfer applies only under the bill_share_target_v1 issuance rule.")

    fixed_remainder_sum = 0.0
    for cat in MATURITY_CATEGORIES:
        cat_cfg = issuance_profile.get(cat, {})
        if not isinstance(cat_cfg, collections.abc.Mapping):
            errors.append(f"{label}.{cat} must be a mapping.")
            continue
        target_pct = cat_cfg.get('target_percentage_of_remainder', 0.0)
        _assert_nonnegative(target_pct, f"{label}.{cat}.target_percentage_of_remainder", errors)
        try:
            target_pct_value = float(target_pct)
            fixed_remainder_sum += target_pct_value
        except Exception:
            target_pct_value = 0.0
        maturities = cat_cfg.get('maturities', [])
        distribution = cat_cfg.get('maturity_distribution', [])
        if target_pct_value > TGA_FLOOR_TOLERANCE and not maturities:
            errors.append(
                f"{label}.{cat} has target_percentage_of_remainder={target_pct_value:.4f} "
                "but no 'maturities' defined."
            )
        if target_pct_value > TGA_FLOOR_TOLERANCE and not distribution:
            errors.append(
                f"{label}.{cat} has target_percentage_of_remainder={target_pct_value:.4f} "
                "but no 'maturity_distribution' defined."
            )
        if maturities or distribution:
            if len(maturities) != len(distribution):
                errors.append(
                    f"{label}.{cat}.maturities and {label}.{cat}.maturity_distribution must have the same length."
                )
            if len(maturities) == 0:
                errors.append(f"{label}.{cat}.maturities cannot be empty when a distribution is provided.")
            dist_sum = 0.0
            for idx, weight in enumerate(distribution):
                _assert_nonnegative(weight, f"{label}.{cat}.maturity_distribution[{idx}]", errors)
                try:
                    dist_sum += float(weight)
                except Exception:
                    pass
            if distribution and dist_sum <= TGA_FLOOR_TOLERANCE:
                errors.append(f"{label}.{cat}.maturity_distribution must sum to a positive value.")

    if abs(fixed_remainder_sum - 1.0) > 1.0e-6:
        errors.append(
            f"{label} fixed-rate remainder shares must sum to 1.0 across bills/notes/bonds. Found {fixed_remainder_sum:.6f}."
        )

    for special_cat in ['TIPS', 'FRN', 'NonMarketable']:
        special_cfg = issuance_profile.get(special_cat, {})
        if isinstance(special_cfg, collections.abc.Mapping):
            target_pct = special_cfg.get('target_percentage', 0.0)
            _assert_nonnegative(target_pct, f"{label}.{special_cat}.target_percentage", errors)
            try:
                pct_val = float(target_pct)
            except (TypeError, ValueError):
                pct_val = 0.0
            if pct_val > TGA_FLOOR_TOLERANCE:
                mats = special_cfg.get('maturities', [])
                dist = special_cfg.get('maturity_distribution', [])
                if not mats:
                    errors.append(
                        f"{label}.{special_cat} has target_percentage={pct_val:.4f} but no 'maturities' defined. "
                        f"Issuance would be silently skipped."
                    )
                elif not dist:
                    errors.append(
                        f"{label}.{special_cat} has target_percentage={pct_val:.4f} but no 'maturity_distribution' defined."
                    )
                elif len(mats) != len(dist):
                    errors.append(
                        f"{label}.{special_cat}.maturities and maturity_distribution must have the same length."
                    )

    special_pct_sum = 0.0
    for special_cat in ['TIPS', 'FRN', 'NonMarketable']:
        special_cfg = issuance_profile.get(special_cat, {})
        if isinstance(special_cfg, collections.abc.Mapping):
            try:
                special_pct_sum += float(special_cfg.get('target_percentage', 0.0))
            except Exception:
                pass
    if special_pct_sum > 1.0 + 1.0e-6:
        errors.append(f"{label} special-security target percentages exceed 1.0 in total ({special_pct_sum:.6f}).")

    return errors


def validate_sector_preferences(
    sector_preferences: dict,
    issuance_profile: dict | None = None,
    label: str = 'sector_preferences',
    enforce_column_sums: bool = True,
) -> List[str]:
    errors: List[str] = []
    if not isinstance(sector_preferences, collections.abc.Mapping):
        return [f"{label} must be a mapping."]

    for holder, holder_cfg in sector_preferences.items():
        if holder == PRIVATE_SUBBUCKET_SHARES_KEY:
            continue
        if holder not in HOLDER_TYPES:
            errors.append(f"{label} contains unknown holder '{holder}'.")
            continue
        if not isinstance(holder_cfg, collections.abc.Mapping):
            errors.append(f"{label}.{holder} must be a mapping.")
            continue
        for pref_key, pref_value in holder_cfg.items():
            if not (pref_key.endswith('_pct') and pref_key[:-4] in _VALID_PREF_CATEGORIES):
                errors.append(
                    f"{label}.{holder} contains unexpected key '{pref_key}'. "
                    f"Valid keys: bills_pct, notes_pct, bonds_pct, tips_pct, frn_pct, nonmarketable_pct"
                )
            _assert_nonnegative(pref_value, f"{label}.{holder}.{pref_key}", errors)

    if not enforce_column_sums:
        return errors

    active_categories = set(PREFERENCE_CATEGORIES)
    if isinstance(issuance_profile, collections.abc.Mapping):
        # Only insist on unit sums for categories that are actually present or can be traded.
        active_categories = {'bills', 'notes', 'bonds'}
        if is_rule_profile(issuance_profile):
            active_categories |= active_special_categories(issuance_profile)
        for special_cat, pref_key in (
            [('NonMarketable', 'nonmarketable')]
            if is_rule_profile(issuance_profile)
            else [('TIPS', 'tips'), ('FRN', 'frn'), ('NonMarketable', 'nonmarketable')]
        ):
            cfg = issuance_profile.get(special_cat, {})
            if isinstance(cfg, collections.abc.Mapping):
                try:
                    if float(cfg.get('target_percentage', 0.0)) > TGA_FLOOR_TOLERANCE:
                        active_categories.add(pref_key)
                except Exception:
                    errors.append(f"{label}: could not parse target percentage for {special_cat}.")

    for pref_cat in sorted(active_categories):
        pref_key = f'{pref_cat}_pct'
        total = 0.0
        contributors = 0
        for holder in HOLDER_TYPES:
            holder_cfg = sector_preferences.get(holder, {})
            if not isinstance(holder_cfg, collections.abc.Mapping):
                continue
            if pref_key in holder_cfg:
                contributors += 1
                try:
                    total += float(holder_cfg.get(pref_key, 0.0))
                except Exception:
                    errors.append(f"{label}.{holder}.{pref_key} must be numeric.")
        if contributors > 0 and abs(total - 1.0) > 1.0e-6:
            errors.append(
                f"{label} column '{pref_key}' must sum to 1.0 across holders. Found {total:.6f}."
            )
        elif contributors == 0 and pref_cat in active_categories:
            # Nonmarketable securities are never traded on the secondary market
            if not (label.startswith('secondary_target') and pref_cat == 'nonmarketable'):
                errors.append(
                    f"{label} column '{pref_key}' has no contributors but category "
                    f"'{pref_cat}' is active. At least one holder must specify a preference."
                )
    return errors


def validate_nonmarketable_params(params: dict, label: str = 'nonmarketable_params') -> List[str]:
    errors: List[str] = []
    if not isinstance(params, collections.abc.Mapping):
        return errors
    freq = params.get('interest_crediting_frequency')
    if freq is not None and freq not in VALID_NONMARKETABLE_CREDITING_FREQUENCIES:
        errors.append(
            f"{label}.interest_crediting_frequency '{freq}' is not supported. "
            f"Valid values: {sorted(VALID_NONMARKETABLE_CREDITING_FREQUENCIES)}"
        )
    return errors


def is_coarse_frequency(freq) -> bool:
    import pandas as _pd
    if freq is None:
        return False
    try:
        offset = _pd.tseries.frequencies.to_offset(freq)
    except Exception:
        return False
    coarse_classes = {
        'MonthBegin', 'MonthEnd', 'BusinessMonthBegin', 'BusinessMonthEnd',
        'QuarterBegin', 'QuarterEnd', 'BQuarterBegin', 'BQuarterEnd',
        'YearBegin', 'YearEnd', 'BYearBegin', 'BYearEnd',
    }
    if offset.__class__.__name__ in coarse_classes:
        return True
    try:
        return offset.nanos >= _pd.Timedelta(days=28).value
    except Exception:
        return False


def validate_simulation_period(params: dict, label: str = 'simulation_period') -> List[str]:
    import pandas as _pd
    errors: List[str] = []
    if params is None:
        return errors
    if not isinstance(params, collections.abc.Mapping):
        return [f"{label} must be a mapping."]

    unknown_keys = set(params.keys()) - VALID_SIMULATION_PERIOD_KEYS
    if unknown_keys:
        errors.append(
            f"{label} contains unexpected key(s): {sorted(unknown_keys)}. "
            f"Valid keys: {sorted(VALID_SIMULATION_PERIOD_KEYS)}"
        )

    for date_key in ['start_date', 'end_date']:
        if date_key in params:
            try:
                _pd.to_datetime(params.get(date_key))
            except Exception:
                errors.append(f"{label}.{date_key} must be a valid date. Found {params.get(date_key)!r}.")

    freq = params.get('frequency')
    if freq is not None:
        try:
            _pd.tseries.frequencies.to_offset(freq)
        except Exception:
            errors.append(f"{label}.frequency must be a valid pandas offset alias. Found {freq!r}.")

    action = params.get('coarse_frequency_action', 'warn')
    if action not in VALID_COARSE_FREQUENCY_ACTIONS:
        errors.append(
            f"{label}.coarse_frequency_action '{action}' is not supported. "
            f"Valid values: {sorted(VALID_COARSE_FREQUENCY_ACTIONS)}"
        )
    elif freq is not None and is_coarse_frequency(freq) and action == 'error':
        errors.append(
            f"{label}.frequency '{freq}' is coarse relative to coupon timing. "
            f"Set coarse_frequency_action to 'allow' or 'warn' to proceed."
        )
    return errors


def validate_rate_sensitive_demand(params: dict, label: str = 'rate_sensitive_demand') -> List[str]:
    errors: List[str] = []
    if params is None:
        return errors
    if not isinstance(params, collections.abc.Mapping):
        return [f"{label} must be a mapping."]

    for key in params.keys():
        if key not in _VALID_RATE_SENSITIVE_TOP_LEVEL_KEYS:
            errors.append(
                f"{label} contains unexpected key '{key}'. "
                f"Valid keys: {sorted(_VALID_RATE_SENSITIVE_TOP_LEVEL_KEYS)}"
            )

    for numeric_key in ['min_multiplier', 'anchor_maturity_years', 'slope_short_maturity_years', 'slope_long_maturity_years']:
        if numeric_key in params:
            _assert_nonnegative(params.get(numeric_key), f"{label}.{numeric_key}", errors)

    for section in _VALID_RATE_SENSITIVE_SECTIONS:
        section_cfg = params.get(section, {})
        if section_cfg in ({}, None):
            continue
        if not isinstance(section_cfg, collections.abc.Mapping):
            errors.append(f"{label}.{section} must be a mapping.")
            continue
        for holder, holder_cfg in section_cfg.items():
            if holder not in HOLDER_TYPES:
                errors.append(f"{label}.{section} contains unknown holder '{holder}'.")
                continue
            if not isinstance(holder_cfg, collections.abc.Mapping):
                errors.append(f"{label}.{section}.{holder} must be a mapping.")
                continue
            for category, category_cfg in holder_cfg.items():
                if category not in _VALID_PREF_CATEGORIES:
                    errors.append(f"{label}.{section}.{holder} contains unknown category '{category}'.")
                    continue
                if not isinstance(category_cfg, collections.abc.Mapping):
                    errors.append(f"{label}.{section}.{holder}.{category} must be a mapping.")
                    continue
                for coeff_key, coeff_val in category_cfg.items():
                    if coeff_key not in _VALID_RATE_SENSITIVE_LEAF_KEYS:
                        errors.append(
                            f"{label}.{section}.{holder}.{category} contains unexpected key '{coeff_key}'. "
                            f"Valid keys: {sorted(_VALID_RATE_SENSITIVE_LEAF_KEYS)}"
                        )
                        continue
                    try:
                        float(coeff_val)
                    except Exception:
                        errors.append(
                            f"{label}.{section}.{holder}.{category}.{coeff_key} must be numeric. "
                            f"Found {coeff_val!r}."
                        )
    return errors


def validate_financing_cost_options(params: dict, label: str = 'financing_cost_options') -> List[str]:
    errors: List[str] = []
    if params is None:
        return errors
    if not isinstance(params, collections.abc.Mapping):
        return [f"{label} must be a mapping."]
    for key in params.keys():
        if key not in _VALID_FINANCING_COST_OPTION_KEYS:
            errors.append(
                f"{label} contains unexpected key '{key}'. "
                f"Valid keys: {sorted(_VALID_FINANCING_COST_OPTION_KEYS)}"
            )
    if params.get('include_tips_inflation_accretion', True) is not True:
        errors.append(
            f"{label}.include_tips_inflation_accretion must be true: financing cost always "
            "accrues TIPS principal growth."
        )
    return errors


def _validate_mapping_keys(value, schema, label: str) -> List[str]:
    errors: List[str] = []
    if not isinstance(value, collections.abc.Mapping):
        return [f"{label} must be a mapping."]

    valid_keys = frozenset(schema.keys())
    unknown_keys = set(value.keys()) - valid_keys
    if unknown_keys:
        errors.append(
            f"{label} contains unexpected key(s): {sorted(unknown_keys)}. "
            f"Valid keys: {sorted(valid_keys)}"
        )

    for key, child_schema in schema.items():
        if key not in value or child_schema is None:
            continue
        child_value = value.get(key)
        child_label = f"{label}.{key}"
        if isinstance(child_value, list):
            for idx, item in enumerate(child_value):
                errors.extend(_validate_mapping_keys(item, child_schema, f"{child_label}[{idx}]"))
        elif isinstance(child_value, collections.abc.Mapping):
            errors.extend(_validate_mapping_keys(child_value, child_schema, child_label))
        else:
            errors.append(f"{child_label} must be a mapping or list of mappings.")
    return errors


def validate_cbo_config_blocks(params: dict, label: str = 'config') -> List[str]:
    errors: List[str] = []
    if params is None:
        return errors
    if not isinstance(params, collections.abc.Mapping):
        return [f"{label} must be a mapping."]
    for block_name, schema in CBO_CONFIG_BLOCK_SCHEMAS.items():
        if block_name not in params:
            continue
        block = params.get(block_name)
        block_label = block_name if label == 'config' else f"{label}.{block_name}"
        errors.extend(_validate_mapping_keys(block, schema, block_label))
    return errors


def validate_events(events: Iterable[dict], label: str = 'events') -> List[str]:
    import pandas as _pd
    errors: List[str] = []
    if events is None:
        return errors
    if not isinstance(events, list):
        return [f"{label} must be a list."]
    for idx, event_def in enumerate(events):
        if not isinstance(event_def, collections.abc.Mapping):
            errors.append(f"{label}[{idx}] must be a mapping.")
            continue
        date_str = event_def.get('date')
        if not date_str:
            errors.append(f"{label}[{idx}] is missing 'date'.")
        else:
            try:
                _pd.to_datetime(date_str)
            except Exception:
                errors.append(f"{label}[{idx}] has unparseable date '{date_str}'.")
        actions = event_def.get('actions')
        if not isinstance(actions, list) or not actions:
            errors.append(f"{label}[{idx}] must contain a non-empty 'actions' list.")
            continue
        for action_idx, action in enumerate(actions):
            if not isinstance(action, collections.abc.Mapping):
                errors.append(f"{label}[{idx}].actions[{action_idx}] must be a mapping.")
                continue
            parameter_path = action.get('parameter_path')
            if not parameter_path:
                errors.append(f"{label}[{idx}].actions[{action_idx}] is missing 'parameter_path'.")
                continue
            if 'new_value' not in action:
                errors.append(f"{label}[{idx}].actions[{action_idx}] is missing 'new_value'.")
            path_keys = str(parameter_path).split('.')
            is_valid, err_msg = validate_event_path(path_keys)
            if not is_valid:
                errors.append(
                    f"{label}[{idx}].actions[{action_idx}]: {err_msg} "
                    f"(parameter_path='{parameter_path}')"
                )
    return errors


def validate_config(base_config: dict) -> List[str]:
    errors: List[str] = []
    if not isinstance(base_config, collections.abc.Mapping):
        return ['Configuration root must be a mapping.']

    unknown_root_keys = set(base_config.keys()) - VALID_CONFIG_ROOT_KEYS
    if unknown_root_keys:
        errors.append(
            f"Configuration root contains unknown keys: {sorted(unknown_root_keys)}. "
            f"Valid keys: {sorted(VALID_CONFIG_ROOT_KEYS)}"
        )
    errors.extend(validate_cbo_config_blocks(base_config))

    if 'nonmarketable_params' in base_config:
        errors.extend(validate_nonmarketable_params(base_config.get('nonmarketable_params', {})))
    if 'simulation_period' in base_config:
        errors.extend(validate_simulation_period(base_config.get('simulation_period', {})))
    if 'rate_sensitive_demand' in base_config:
        errors.extend(validate_rate_sensitive_demand(base_config.get('rate_sensitive_demand', {})))
    if 'financing_cost_options' in base_config:
        errors.extend(validate_financing_cost_options(base_config.get('financing_cost_options', {})))
    if 'yield_curve' in base_config and base_config.get('yield_curve'):
        errors.extend(validate_yield_curve(base_config.get('yield_curve', {})))
    if 'treasury_issuance_profile' in base_config and base_config.get('treasury_issuance_profile'):
        errors.extend(validate_issuance_profile(base_config.get('treasury_issuance_profile', {})))
    if 'sector_preferences' in base_config and base_config.get('sector_preferences'):
        errors.extend(
            validate_sector_preferences(
                base_config.get('sector_preferences', {}),
                issuance_profile=base_config.get('treasury_issuance_profile', {}),
            )
        )
    if 'auction_absorption_preferences' in base_config:
        errors.extend(
            validate_sector_preferences(
                base_config.get('auction_absorption_preferences', {}),
                issuance_profile=base_config.get('treasury_issuance_profile', {}),
                label='auction_absorption_preferences',
            )
        )
    if 'secondary_target_preferences' in base_config:
        errors.extend(
            validate_sector_preferences(
                base_config.get('secondary_target_preferences', {}),
                issuance_profile=base_config.get('treasury_issuance_profile', {}),
                label='secondary_target_preferences',
            )
        )
    errors.extend(validate_events(base_config.get('events', [])))

    scenario_groups = base_config.get('scenario_groups', [])
    if isinstance(scenario_groups, list):
        for group_idx, group in enumerate(scenario_groups):
            if not isinstance(group, collections.abc.Mapping):
                errors.append(f"scenario_groups[{group_idx}] must be a mapping.")
                continue
            group_overrides = group.get('overrides', {})
            if group_overrides:
                if not isinstance(group_overrides, collections.abc.Mapping):
                    errors.append(f"scenario_groups[{group_idx}].overrides must be a mapping.")
                else:
                    unknown_group_keys = set(group_overrides.keys()) - VALID_OVERRIDE_KEYS
                    if unknown_group_keys:
                        group_name = group.get('group_name', group_idx)
                        errors.append(
                            f"Group '{group_name}' has unknown override keys: {sorted(unknown_group_keys)}. "
                            f"Valid keys: {sorted(VALID_OVERRIDE_KEYS)}"
                        )
                    errors.extend(
                        validate_cbo_config_blocks(
                            group_overrides,
                            label=f"scenario_groups[{group_idx}].overrides",
                        )
                    )
            for scen_idx, scenario in enumerate(group.get('scenarios', [])):
                if not isinstance(scenario, collections.abc.Mapping):
                    errors.append(f"scenario_groups[{group_idx}].scenarios[{scen_idx}] must be a mapping.")
                    continue
                overrides = scenario.get('overrides', {})
                if not isinstance(overrides, collections.abc.Mapping):
                    errors.append(f"Scenario '{scenario.get('name', scen_idx)}' overrides must be a mapping.")
                    continue
                unknown_keys = set(overrides.keys()) - VALID_OVERRIDE_KEYS
                if unknown_keys:
                    scen_name = scenario.get('name', scen_idx)
                    errors.append(
                        f"Scenario '{scen_name}' has unknown override keys: {sorted(unknown_keys)}. "
                        f"Valid keys: {sorted(VALID_OVERRIDE_KEYS)}"
                    )
                if 'yield_curve' in overrides:
                    errors.extend(validate_yield_curve(overrides['yield_curve'], label=f"scenario_groups[{group_idx}].scenarios[{scen_idx}].overrides.yield_curve"))
                if 'treasury_issuance_profile' in overrides:
                    errors.extend(validate_issuance_profile(overrides['treasury_issuance_profile'], label=f"scenario_groups[{group_idx}].scenarios[{scen_idx}].overrides.treasury_issuance_profile"))
                if 'sector_preferences' in overrides:
                    profile_for_prefs = overrides.get('treasury_issuance_profile', base_config.get('treasury_issuance_profile', {}))
                    errors.extend(
                        validate_sector_preferences(
                            overrides['sector_preferences'],
                            issuance_profile=profile_for_prefs,
                            label=f"scenario_groups[{group_idx}].scenarios[{scen_idx}].overrides.sector_preferences",
                        )
                    )
                for pref_block in ['auction_absorption_preferences', 'secondary_target_preferences']:
                    if pref_block in overrides:
                        profile_for_prefs = overrides.get('treasury_issuance_profile', base_config.get('treasury_issuance_profile', {}))
                        errors.extend(
                            validate_sector_preferences(
                                overrides[pref_block],
                                issuance_profile=profile_for_prefs,
                                label=f"scenario_groups[{group_idx}].scenarios[{scen_idx}].overrides.{pref_block}",
                            )
                        )
                if 'rate_sensitive_demand' in overrides:
                    errors.extend(
                        validate_rate_sensitive_demand(
                            overrides['rate_sensitive_demand'],
                            label=f"scenario_groups[{group_idx}].scenarios[{scen_idx}].overrides.rate_sensitive_demand",
                        )
                    )
                if 'financing_cost_options' in overrides:
                    errors.extend(
                        validate_financing_cost_options(
                            overrides['financing_cost_options'],
                            label=f"scenario_groups[{group_idx}].scenarios[{scen_idx}].overrides.financing_cost_options",
                        )
                    )
                errors.extend(
                    validate_cbo_config_blocks(
                        overrides,
                        label=f"scenario_groups[{group_idx}].scenarios[{scen_idx}].overrides",
                    )
                )
                if 'events' in overrides:
                    errors.extend(validate_events(overrides['events'], label=f"scenario_groups[{group_idx}].scenarios[{scen_idx}].overrides.events"))
    return errors
