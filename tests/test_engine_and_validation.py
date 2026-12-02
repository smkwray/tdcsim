"""Tests for Federal bucket split, factorial scenarios, and original-maturity categorization."""
import copy
from pathlib import Path

import pandas as pd
import pytest
import yaml

from csv_gen import generate_initial_portfolio
from sim_engine import (
    _build_issuance_supply_schedule,
    _issuance_pricing_context,
    _handoff_append_holder_stocks,
    _handoff_maturity_bucket,
)
from simulation_core import (
    _process_loaded_initial_portfolio,
    execute_preference_trades,
    get_security_category_for_prefs,
    run_simulation,
)
from tdc_shared import (
    BOND_PORTFOLIO_COLS,
    HOLDER_TYPES,
    INTRAGOV_HOLDERS,
    PORTFOLIO_DTYPES,
    PREFERENCE_CATEGORIES,
)
from tdc_validation import (
    validate_config,
    validate_issuance_profile,
    validate_nonmarketable_params,
    validate_simulation_period,
    validate_sector_preferences,
)


# ---------------------------------------------------------------------------
# Helpers (shared with test_config_and_trading.py style)
# ---------------------------------------------------------------------------

def empty_portfolio_df() -> pd.DataFrame:
    return pd.DataFrame(columns=BOND_PORTFOLIO_COLS).astype(PORTFOLIO_DTYPES)


def base_issuance_profile():
    return {
        'bills': {
            'category_cutoff_years': 1.0,
            'target_percentage_of_remainder': 1.0,
            'maturities': [1.0],
            'maturity_distribution': [1.0],
        },
        'notes': {
            'category_cutoff_years': 10.0,
            'target_percentage_of_remainder': 0.0,
            'maturities': [2.0],
            'maturity_distribution': [1.0],
        },
        'bonds': {
            'category_cutoff_years': 999.0,
            'target_percentage_of_remainder': 0.0,
            'maturities': [20.0],
            'maturity_distribution': [1.0],
        },
        'remainder_maturity_years': 1.0,
    }


def full_holder_prefs(private_bill_weight=1.0):
    return {
        'Banks': {'bills_pct': 0.0, 'notes_pct': 0.0, 'bonds_pct': 0.0},
        'Private': {'bills_pct': private_bill_weight, 'notes_pct': 1.0, 'bonds_pct': 1.0},
        'CB': {'bills_pct': 0.0, 'notes_pct': 0.0, 'bonds_pct': 0.0},
        'Foreign': {'bills_pct': 0.0, 'notes_pct': 0.0, 'bonds_pct': 0.0},
    }


def minimal_params() -> dict:
    return {
        'initial_values': {'reserves': 1000.0, 'tdc_level': 0.0, 'tga': 50.0},
        'tga_params': {'target_balance': 100.0, 'floor': 0.0},
        'fiscal_params': {
            'initial_weekly_spending': 0.0,
            'initial_weekly_taxes': 0.0,
            'spending_growth_qtr': 0.0,
            'tax_growth_qtr': 0.0,
        },
        'other_flows': {'reserve_transfer': 0.0, 'cb_net_expense': 0.0, 'money_minting_transfers': 0.0},
        'treasury_issuance_profile': base_issuance_profile(),
        'yield_curve': {
            'use_static': True,
            'years': [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0],
            'rates': [0.04, 0.045, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
        },
        'sector_preferences': full_holder_prefs(),
        'simulation_period': {'enable_preference_trading': False},
        'initial_bonds_df': empty_portfolio_df(),
        'events': [],
    }


def make_bond_row(**overrides):
    row = {col: pd.NA for col in BOND_PORTFOLIO_COLS}
    defaults = {
        'BondID': 1,
        'SecurityType': 'Fixed',
        'IssueDate': pd.Timestamp('2025-01-01'),
        'MaturityDate': pd.Timestamp('2027-01-01'),
        'OriginalMaturityYears': 2.0,
        'FaceValue': 100.0,
        'CouponRate': 0.04,
        'HolderType': 'Banks',
        'Status': 'Active',
        'MaturityCategory': 'notes',
        'OriginalPrincipal': 100.0,
        'AdjustedPrincipal': 100.0,
        'ReferenceCPI_Issue': 0.0,
        'IndexRatio': 1.0,
        'FixedSpread': 0.0,
        'AccruedInterest_FRN': 0.0,
        'BenchmarkRate_FRN': 0.0,
        'LastAccrualDate': pd.Timestamp('2025-03-01'),
        'IssuePriceRatio': 1.0,
        'IssueProceeds': 100.0,
        'IssueYieldAtIssue': 0.04,
        'TimeToMaturity': pd.NA,
        'DiscountYield': pd.NA,
        'CleanPrice': pd.NA,
        'AccruedInterest': pd.NA,
        'DirtyValue': pd.NA,
        'DirtyPriceRatio': pd.NA,
    }
    defaults.update(overrides)
    row.update(defaults)
    return row


def test_binding_tga_floor_after_secondary_trading_raises():
    params = minimal_params()
    params['initial_values']['tga'] = 100.0
    params['tga_params']['target_balance'] = 100.0
    params['tga_params']['floor'] = 100.0
    params['simulation_period']['enable_preference_trading'] = True
    params['initial_bonds_df'] = pd.DataFrame(
        [
            make_bond_row(BondID=301, HolderType='Private', MaturityCategory='notes'),
            make_bond_row(
                BondID=302,
                HolderType='FedInternal',
                CouponRate=0.0,
                MaturityDate=pd.Timestamp('2025-07-01'),
                OriginalMaturityYears=0.5,
                MaturityCategory='bills',
                IssuePriceRatio=0.98,
                IssueProceeds=98.0,
            ),
        ],
        columns=BOND_PORTFOLIO_COLS,
    ).astype(PORTFOLIO_DTYPES, errors='ignore')
    params['secondary_target_preferences'] = {
        holder: {'bills_pct': 0.0, 'notes_pct': 0.0, 'bonds_pct': 0.0, 'tips_pct': 0.0, 'frn_pct': 0.0}
        for holder in HOLDER_TYPES
    }
    params['secondary_target_preferences']['FedInternal']['bills_pct'] = 1.0
    params['secondary_target_preferences']['FedInternal']['notes_pct'] = 1.0
    params['secondary_target_preferences']['Banks']['bonds_pct'] = 1.0

    with pytest.raises(RuntimeError, match='TGA floor would bind without explicit financing'):
        run_simulation(
            params,
            '2025-01-01',
            '2025-01-19',
            freq='W',
            scenario_name='binding_tga_floor_test',
        )


# ===================================================================
# 1. Federal Bucket Split Tests
# ===================================================================

class TestFederalBucketSplit:
    """Tests for the FedInternal / TrustFunds holder split."""

    def test_holder_types_contains_split_holders(self):
        """HOLDER_TYPES has FedInternal and TrustFunds, not Federal."""
        assert 'FedInternal' in HOLDER_TYPES
        assert 'TrustFunds' in HOLDER_TYPES
        assert 'Federal' not in HOLDER_TYPES

    def test_intragov_holders_constant(self):
        """INTRAGOV_HOLDERS contains exactly FedInternal and TrustFunds."""
        assert INTRAGOV_HOLDERS == frozenset({'FedInternal', 'TrustFunds'})

    def test_config_validates_with_split_holders(self):
        """Shipped config passes validation with the new holder types."""
        cfg_path = Path(__file__).resolve().parent.parent / 'tdc_config.yaml'
        with cfg_path.open('r') as f:
            cfg = yaml.safe_load(f)
        errors = validate_config(cfg)
        assert errors == [], f"Validation errors: {errors}"

    def test_generated_portfolio_uses_split_holders(self):
        """Generated portfolio produces FedInternal and TrustFunds, not Federal."""
        df = generate_initial_portfolio(
            {
                'target_public_marketable_wam': 3.0,
                'wam_targeting_iterations': 1,
                'random_seed': 99,
                'target_face_values_billions': {
                    'Banks': 0.05,
                    'Private_Marketable': 0.05,
                    'Private_NonMarketable': 0.0,
                    'CB': 0.0,
                    'Foreign': 0.0,
                    'FedInternal': 0.05,
                    'TrustFunds_NonMarketable': 0.10,
                },
            },
            '2025-01-01',
        )
        holder_types_in_df = set(df['HolderType'].unique())
        assert 'FedInternal' in holder_types_in_df
        assert 'TrustFunds' in holder_types_in_df
        assert 'Federal' not in holder_types_in_df

        # TrustFunds should only hold NonMarketable
        tf_types = set(df.loc[df['HolderType'] == 'TrustFunds', 'SecurityType'].unique())
        assert tf_types == {'NonMarketable'}

        # FedInternal should hold marketable securities
        fi_types = set(df.loc[df['HolderType'] == 'FedInternal', 'SecurityType'].unique())
        assert 'NonMarketable' not in fi_types
        assert len(fi_types) > 0

    def test_simulation_outputs_split_holder_columns(self):
        """Simulation results contain DebtHeld_FedInternal and DebtHeld_TrustFunds."""
        params = minimal_params()
        results, _ = run_simulation(
            params, '2025-01-01', '2025-01-19', freq='W',
            scenario_name='split_holder_cols',
        )
        assert 'DebtHeld_FedInternal' in results.columns
        assert 'DebtHeld_TrustFunds' in results.columns
        # Old column should NOT exist (even before rename)
        assert 'DebtHeld_Federal' not in results.columns
        assert 'DebtHeld_FederalOrInternal' not in results.columns

    def test_intragov_debt_service_is_tga_wash(self, monkeypatch):
        """P&I to FedInternal/TrustFunds should not drain TGA (intragovernmental wash).

        Strategy: create a portfolio with a maturing bond held by TrustFunds.
        Since the maturity is a TGA wash, less new debt should be issued to
        maintain TGA compared to when Private holds the same bond (where the
        maturity drains TGA and requires issuance to refill). Disable handoff
        table traversal so this test isolates the simulation economics.
        """
        for function_name in (
            '_handoff_append_holder_stocks',
            '_handoff_append_issuance',
            '_handoff_append_payment',
            '_handoff_append_principal',
        ):
            monkeypatch.setattr(f'sim_engine.{function_name}', lambda *args, **kwargs: None)

        # TrustFunds holds a maturing bond
        bond_tf = make_bond_row(
            BondID=201,
            SecurityType='NonMarketable',
            HolderType='TrustFunds',
            FaceValue=50.0,
            CouponRate=0.0,
            MaturityDate=pd.Timestamp('2025-01-10'),
            OriginalMaturityYears=5.0,
            MaturityCategory=None,
            OriginalPrincipal=50.0,
            AdjustedPrincipal=50.0,
            IssueProceeds=50.0,
            IssueYieldAtIssue=0.0,
        )
        params_tf = minimal_params()
        params_tf['initial_values']['tga'] = 200.0
        params_tf['tga_params']['target_balance'] = 200.0
        portfolio_tf = pd.DataFrame([bond_tf], columns=BOND_PORTFOLIO_COLS).astype(
            PORTFOLIO_DTYPES, errors='ignore'
        )
        params_tf['initial_bonds_df'] = portfolio_tf
        results_tf, _ = run_simulation(
            params_tf, '2025-01-01', '2025-01-19', freq='W',
            scenario_name='tf_maturity',
        )

        # Private holds the same maturing bond
        bond_priv = bond_tf.copy()
        bond_priv['HolderType'] = 'Private'
        bond_priv['SecurityType'] = 'Fixed'
        params_priv = minimal_params()
        params_priv['initial_values']['tga'] = 200.0
        params_priv['tga_params']['target_balance'] = 200.0
        portfolio_priv = pd.DataFrame([bond_priv], columns=BOND_PORTFOLIO_COLS).astype(
            PORTFOLIO_DTYPES, errors='ignore'
        )
        params_priv['initial_bonds_df'] = portfolio_priv
        results_priv, _ = run_simulation(
            params_priv, '2025-01-01', '2025-01-19', freq='W',
            scenario_name='priv_maturity',
        )

        # TGA targeting refills to 200 in both cases, but the Private case
        # requires more new issuance to compensate for the TGA drain.
        tf_issued = results_tf.iloc[1]['NewDebtIssued']
        priv_issued = results_priv.iloc[1]['NewDebtIssued']
        assert priv_issued > tf_issued + 1.0, (
            f"Private maturity issuance ({priv_issued:.2f}) should exceed "
            f"TrustFunds maturity issuance ({tf_issued:.2f}) by at least the "
            "principal amount, because intragovernmental maturity is a TGA wash "
            "that doesn't require additional issuance to refill."
        )

    def test_intragov_excluded_from_reserves(self):
        """P&I to FedInternal/TrustFunds should not increase reserves."""
        bond_tf = make_bond_row(
            BondID=301,
            SecurityType='NonMarketable',
            HolderType='TrustFunds',
            FaceValue=50.0,
            CouponRate=0.0,
            MaturityDate=pd.Timestamp('2025-01-10'),
            OriginalMaturityYears=5.0,
            MaturityCategory=None,
            OriginalPrincipal=50.0,
            AdjustedPrincipal=50.0,
            IssueProceeds=50.0,
            IssueYieldAtIssue=0.0,
        )
        params = minimal_params()
        params['initial_values']['tga'] = 200.0
        params['tga_params']['target_balance'] = 200.0
        portfolio = pd.DataFrame([bond_tf], columns=BOND_PORTFOLIO_COLS).astype(
            PORTFOLIO_DTYPES, errors='ignore'
        )
        params['initial_bonds_df'] = portfolio
        results, _ = run_simulation(
            params, '2025-01-01', '2025-01-19', freq='W',
            scenario_name='tf_reserves_test',
        )
        # With no fiscal spending/taxes and TrustFunds maturity being a wash,
        # reserves should not increase from debt service.
        # The only reserve change should come from issuance (if any).
        # Check that the reserve change in period 1 does not include the $50 principal.
        reserve_change = results.iloc[1]['ReserveChange']
        # Reserve change should be negative or zero (from issuance drain),
        # not positive from TrustFunds maturity.
        assert reserve_change <= 0.0 + 1e-6, (
            f"Reserve change ({reserve_change}) should not be positive from "
            "intragovernmental debt maturity"
        )


class TestRateWallHandoffMaturityBucket:
    """Exact-export maturity buckets must be canonical or maturity-derived."""

    @pytest.mark.parametrize(
        ('maturity_category', 'maturity_years', 'expected'),
        [
            (pd.NA, 0.25, 'bills'),
            (None, 5.0, 'notes'),
            ('', 20.0, 'bonds'),
            ('   ', 1.0, 'bills'),
            (float('nan'), 10.0, 'notes'),
        ],
    )
    def test_missing_fixed_category_falls_back_to_maturity(
        self, maturity_category, maturity_years, expected
    ):
        assert _handoff_maturity_bucket(
            'Fixed', maturity_years, maturity_category
        ) == expected

    @pytest.mark.parametrize('maturity_category', PREFERENCE_CATEGORIES)
    def test_canonical_fixed_category_is_preserved(self, maturity_category):
        assert _handoff_maturity_bucket(
            'Fixed', 20.0, maturity_category
        ) == maturity_category

    @pytest.mark.parametrize('maturity_category', ['typo', 'nan', '<NA>', 'None'])
    def test_noncanonical_fixed_category_raises(self, maturity_category):
        with pytest.raises(ValueError, match='Non-canonical maturity category'):
            _handoff_maturity_bucket('Fixed', 5.0, maturity_category)

    def test_holder_stock_handoff_uses_canonical_validation(self):
        active_bonds = pd.DataFrame(
            [make_bond_row(MaturityCategory='typo')], columns=BOND_PORTFOLIO_COLS
        ).astype(PORTFOLIO_DTYPES, errors='ignore')
        handoff_tables = {
            'tdcsim_holder_stocks': [],
            'tdcsim_tdc_principal_route_stocks': [],
        }

        with pytest.raises(ValueError, match='Non-canonical maturity category'):
            _handoff_append_holder_stocks(
                handoff_tables, active_bonds, pd.Timestamp('2025-01-01')
            )


# ===================================================================
# 2. Factorial Scenario Tests
# ===================================================================

class TestFactorialScenarios:
    """Tests for the orthogonal factorial scenario design."""

    @pytest.fixture(scope='class')
    def config(self):
        cfg_path = Path(__file__).resolve().parent.parent / 'tdc_config.yaml'
        with cfg_path.open('r') as f:
            return yaml.safe_load(f)

    def test_factorial_group_exists(self, config):
        """Config contains the One-Factor Isolation scenario group."""
        group_names = [g['group_name'] for g in config['scenario_groups']]
        assert 'One-Factor Isolation' in group_names

    def test_factorial_has_five_scenarios(self, config):
        """Factorial group has exactly 5 scenarios."""
        factorial_group = next(
            g for g in config['scenario_groups'] if g['group_name'] == 'One-Factor Isolation'
        )
        assert len(factorial_group['scenarios']) == 5

    def test_factorial_baseline_matches_compound_baseline(self, config):
        """Factorial_Baseline overrides match the compound Baseline exactly."""
        compound_group = next(
            g for g in config['scenario_groups'] if g['group_name'] == 'Treasury Market Scenarios'
        )
        factorial_group = next(
            g for g in config['scenario_groups'] if g['group_name'] == 'One-Factor Isolation'
        )
        compound_baseline = next(
            s for s in compound_group['scenarios'] if s['name'] == 'Baseline'
        )
        factorial_baseline = next(
            s for s in factorial_group['scenarios'] if s['name'] == 'Factorial_Baseline'
        )
        # Both baselines should have the same overrides
        assert compound_baseline['overrides'] == factorial_baseline['overrides']

    def test_factorial_issuance_only_changes_issuance(self, config):
        """Factorial_IssuanceOnly changes only treasury_issuance_profile."""
        factorial_group = next(
            g for g in config['scenario_groups'] if g['group_name'] == 'One-Factor Isolation'
        )
        baseline = next(
            s for s in factorial_group['scenarios'] if s['name'] == 'Factorial_Baseline'
        )
        issuance_only = next(
            s for s in factorial_group['scenarios'] if s['name'] == 'Factorial_IssuanceOnly'
        )
        bo = baseline['overrides']
        io = issuance_only['overrides']
        # Same fiscal, sector prefs, yield curve
        assert io['fiscal_params'] == bo['fiscal_params']
        assert io['sector_preferences'] == bo['sector_preferences']
        assert io['yield_curve'] == bo['yield_curve']
        # Different issuance profile
        assert io['treasury_issuance_profile'] != bo['treasury_issuance_profile']

    def test_factorial_holder_only_changes_prefs(self, config):
        """Factorial_HolderOnly changes only sector_preferences."""
        factorial_group = next(
            g for g in config['scenario_groups'] if g['group_name'] == 'One-Factor Isolation'
        )
        baseline = next(
            s for s in factorial_group['scenarios'] if s['name'] == 'Factorial_Baseline'
        )
        holder_only = next(
            s for s in factorial_group['scenarios'] if s['name'] == 'Factorial_HolderOnly'
        )
        bo = baseline['overrides']
        ho = holder_only['overrides']
        assert ho['fiscal_params'] == bo['fiscal_params']
        assert ho['treasury_issuance_profile'] == bo['treasury_issuance_profile']
        assert ho['yield_curve'] == bo['yield_curve']
        assert ho['sector_preferences'] != bo['sector_preferences']

    def test_factorial_rate_only_changes_curve(self, config):
        """Factorial_RateOnly changes only yield_curve."""
        factorial_group = next(
            g for g in config['scenario_groups'] if g['group_name'] == 'One-Factor Isolation'
        )
        baseline = next(
            s for s in factorial_group['scenarios'] if s['name'] == 'Factorial_Baseline'
        )
        rate_only = next(
            s for s in factorial_group['scenarios'] if s['name'] == 'Factorial_RateOnly'
        )
        bo = baseline['overrides']
        ro = rate_only['overrides']
        assert ro['fiscal_params'] == bo['fiscal_params']
        assert ro['treasury_issuance_profile'] == bo['treasury_issuance_profile']
        assert ro['sector_preferences'] == bo['sector_preferences']
        assert ro['yield_curve'] != bo['yield_curve']

    def test_factorial_holder_notes_pref_changes_only_prefs(self, config):
        """Factorial_HolderOnly_NotesPref changes only sector_preferences (to banks_pref_notes)."""
        factorial_group = next(
            g for g in config['scenario_groups'] if g['group_name'] == 'One-Factor Isolation'
        )
        baseline = next(
            s for s in factorial_group['scenarios'] if s['name'] == 'Factorial_Baseline'
        )
        notes_pref = next(
            s for s in factorial_group['scenarios'] if s['name'] == 'Factorial_HolderOnly_NotesPref'
        )
        bo = baseline['overrides']
        np_o = notes_pref['overrides']
        assert np_o['fiscal_params'] == bo['fiscal_params']
        assert np_o['treasury_issuance_profile'] == bo['treasury_issuance_profile']
        assert np_o['yield_curve'] == bo['yield_curve']
        assert np_o['sector_preferences'] != bo['sector_preferences']


# ===================================================================
# 3. Original-Maturity Categorization Tests
# ===================================================================

class TestOriginalMaturityCategorization:
    """Verify secondary trading uses OriginalMaturityYears, not remaining maturity."""

    def test_aged_note_stays_note_category(self):
        """A 2y note with 0.5y remaining should still categorize as 'notes', not 'bills'."""
        profile = base_issuance_profile()
        # OriginalMaturityYears = 2.0 → notes (between 1.0 and 10.0)
        cat = get_security_category_for_prefs('Fixed', 2.0, profile)
        assert cat == 'notes'

    def test_aged_bond_stays_bond_category(self):
        """A 20y bond with 3y remaining should still categorize as 'bonds', not 'notes'."""
        profile = base_issuance_profile()
        cat = get_security_category_for_prefs('Fixed', 20.0, profile)
        assert cat == 'bonds'

    def test_bill_categorized_as_bill(self):
        """A 1y bill stays 'bills'."""
        profile = base_issuance_profile()
        cat = get_security_category_for_prefs('Fixed', 1.0, profile)
        assert cat == 'bills'

    def test_secondary_trade_uses_original_maturity(self):
        """When an aged note (OriginalMaturity=5y, remaining=0.5y) exists in a
        portfolio, the trade engine should treat it as a 'notes' category bond,
        not reclassify it as a 'bill'.

        Setup: Banks holds an aged 5y note (0.5y remaining) plus a bill.
        Private holds only a bill and wants notes.
        Banks has a surplus in 'notes' (the aged note) and Private has a deficit.
        The trade should move bond 501 from Banks to Private as a 'notes' trade.
        If remaining maturity were used, bond 501 would be a 'bill' and no
        notes trade would occur.
        """
        # Banks hold an aged 5y note that matures in ~6 months
        aged_note = make_bond_row(
            BondID=501,
            SecurityType='Fixed',
            HolderType='Banks',
            FaceValue=100.0,
            CouponRate=0.04,
            IssueDate=pd.Timestamp('2020-07-01'),
            MaturityDate=pd.Timestamp('2025-07-01'),  # ~6 months remaining
            OriginalMaturityYears=5.0,
            MaturityCategory='notes',
        )
        # Banks also hold a bill (so Banks has both bills and notes)
        banks_bill = make_bond_row(
            BondID=502,
            SecurityType='Fixed',
            HolderType='Banks',
            FaceValue=100.0,
            CouponRate=0.0,
            IssueDate=pd.Timestamp('2024-07-01'),
            MaturityDate=pd.Timestamp('2025-07-01'),
            OriginalMaturityYears=1.0,
            MaturityCategory='bills',
            IssueYieldAtIssue=0.04,
            IssuePriceRatio=0.96,
            IssueProceeds=96.0,
        )
        # Private holds a bill — wants notes instead
        priv_bill = make_bond_row(
            BondID=503,
            SecurityType='Fixed',
            HolderType='Private',
            FaceValue=100.0,
            CouponRate=0.0,
            IssueDate=pd.Timestamp('2024-07-01'),
            MaturityDate=pd.Timestamp('2025-07-01'),
            OriginalMaturityYears=1.0,
            MaturityCategory='bills',
            IssueYieldAtIssue=0.04,
            IssuePriceRatio=0.96,
            IssueProceeds=96.0,
        )

        portfolio = pd.DataFrame(
            [aged_note, banks_bill, priv_bill], columns=BOND_PORTFOLIO_COLS
        ).astype(PORTFOLIO_DTYPES, errors='ignore')

        # Banks wants 100% bills, Private wants 100% notes.
        # Banks has a notes surplus (bond 501), Private has a notes deficit.
        prefs = {
            'Banks': {'bills_pct': 0.5, 'notes_pct': 0.0, 'bonds_pct': 0.0,
                       'tips_pct': 0.0, 'frn_pct': 0.0},
            'Private': {'bills_pct': 0.0, 'notes_pct': 0.5, 'bonds_pct': 0.0,
                         'tips_pct': 0.0, 'frn_pct': 0.0},
            'CB': {'bills_pct': 0.0, 'notes_pct': 0.0, 'bonds_pct': 0.0,
                    'tips_pct': 0.0, 'frn_pct': 0.0},
            'Foreign': {'bills_pct': 0.0, 'notes_pct': 0.0, 'bonds_pct': 0.0,
                         'tips_pct': 0.0, 'frn_pct': 0.0},
            'FedInternal': {'bills_pct': 0.0, 'notes_pct': 0.0, 'bonds_pct': 0.0,
                             'tips_pct': 0.0, 'frn_pct': 0.0},
            'TrustFunds': {'bills_pct': 0.0, 'notes_pct': 0.0, 'bonds_pct': 0.0,
                            'tips_pct': 0.0, 'frn_pct': 0.0},
        }

        traded, impact = execute_preference_trades(
            portfolio,
            pd.Timestamp('2025-01-15'),
            [0.25, 0.5, 1.0, 2.0, 5.0],
            [0.04, 0.041, 0.042, 0.043, 0.045],
            prefs,
            base_issuance_profile(),
            'orig_maturity_test',
        )

        # If categorization used remaining maturity (0.5y), the aged note would
        # be classified as 'bills' and Banks would have no 'notes' surplus to sell.
        # With original maturity (5y), it's 'notes' and Banks has a surplus.
        # Check that bond 501 was traded (Private now holds some of it).
        priv_501 = traded[(traded['BondID'] == 501) & (traded['HolderType'] == 'Private')]
        assert not priv_501.empty, (
            "Bond 501 (5y original, 0.5y remaining) should have been traded as 'notes'. "
            "If this fails, categorization may be using remaining maturity."
        )


# ===================================================================
# 4. Nonmarketable Interest Capitalization Tests
# ===================================================================

class TestNonMarketableInterestCapitalization:
    """Capitalized nonmarketable interest must appear in FinancingCost."""

    def test_nonmkt_interest_appears_in_financing_cost(self):
        """When nonmarketable interest credits, FinancingCost_Period includes it."""
        bond_nm = make_bond_row(
            BondID=701,
            SecurityType='NonMarketable',
            HolderType='TrustFunds',
            FaceValue=1000.0,
            CouponRate=0.0,
            IssueDate=pd.Timestamp('2024-01-01'),
            MaturityDate=pd.Timestamp('2035-01-01'),
            OriginalMaturityYears=11.0,
            MaturityCategory=None,
            OriginalPrincipal=1000.0,
            AdjustedPrincipal=1000.0,
            IssueProceeds=1000.0,
            IssueYieldAtIssue=0.0,
        )
        params = minimal_params()
        params['initial_values']['tga'] = 500.0
        params['tga_params']['target_balance'] = 500.0
        params['nonmarketable_params'] = {
            'interest_rate_basis_maturities': [5.0, 10.0],
            'interest_crediting_frequency': 'semi-annual',
            'initial_holder': 'TrustFunds',
            'rate_setting_method': 'yield_curve_points',
        }
        portfolio = pd.DataFrame([bond_nm], columns=BOND_PORTFOLIO_COLS).astype(
            PORTFOLIO_DTYPES, errors='ignore'
        )
        params['initial_bonds_df'] = portfolio
        # Run through a June 30 crediting date
        results, _ = run_simulation(
            params, '2025-01-01', '2025-07-15', freq='W',
            scenario_name='nonmkt_interest_test',
        )
        # Nonmarketable interest should have been capitalized on the Jun 30 boundary
        total_cap = results['NonMarketableInterestCapitalized_Period'].sum()
        assert total_cap > 0, "Nonmarketable interest should have been capitalized"
        # FinancingCost_Cumulative at end must include capitalized interest
        final_financing = results.iloc[-1]['FinancingCost_Cumulative']
        final_cap = results.iloc[-1]['NonMarketableInterestCapitalized_Cumulative']
        assert final_cap > 0, "Cumulative capitalized interest should be positive"
        assert final_financing >= final_cap - 1e-6, (
            f"FinancingCost_Cumulative ({final_financing:.4f}) must include "
            f"NonMarketableInterestCapitalized_Cumulative ({final_cap:.4f})"
        )


class TestOptionalEnhancements:
    """Tests for optional additive functionality that preserves legacy defaults."""

    def test_rate_sensitive_auction_demand_reweights_holder_absorption(self):
        baseline = minimal_params()
        baseline.pop('sector_preferences', None)
        baseline['auction_absorption_preferences'] = {
            'Banks': {'bills_pct': 0.5, 'notes_pct': 0.0, 'bonds_pct': 0.0},
            'Private': {'bills_pct': 0.5, 'notes_pct': 1.0, 'bonds_pct': 1.0},
            'CB': {'bills_pct': 0.0, 'notes_pct': 0.0, 'bonds_pct': 0.0},
            'Foreign': {'bills_pct': 0.0, 'notes_pct': 0.0, 'bonds_pct': 0.0},
            'FedInternal': {'bills_pct': 0.0, 'notes_pct': 0.0, 'bonds_pct': 0.0},
            'TrustFunds': {'bills_pct': 0.0, 'notes_pct': 0.0, 'bonds_pct': 0.0},
        }
        baseline['secondary_target_preferences'] = copy.deepcopy(baseline['auction_absorption_preferences'])

        shocked = copy.deepcopy(baseline)
        shocked['rate_sensitive_demand'] = {
            'enabled': True,
            'min_multiplier': 0.01,
            'auction': {
                'Banks': {'bills': {'yield_beta': 40.0}},
                'Private': {'bills': {'yield_beta': -40.0}},
            },
        }

        baseline_results, _ = run_simulation(
            baseline, '2025-01-01', '2025-01-19', freq='W',
            scenario_name='rate_sensitive_baseline',
        )
        shocked_results, _ = run_simulation(
            shocked, '2025-01-01', '2025-01-19', freq='W',
            scenario_name='rate_sensitive_shocked',
        )

        baseline_period = baseline_results.iloc[1]
        shocked_period = shocked_results.iloc[1]
        assert baseline_period['DebtHeld_Banks'] == pytest.approx(baseline_period['DebtHeld_DomesticNonBanks'], rel=1e-6)
        assert shocked_period['DebtHeld_Banks'] > shocked_period['DebtHeld_DomesticNonBanks']
        assert shocked_results.attrs['run_metadata']['rate_sensitive_demand_enabled'] is True

    def test_tips_accretion_enters_financing_cost_with_legacy_config(self):
        tips_bond = make_bond_row(
            BondID=901,
            SecurityType='TIPS',
            HolderType='Private',
            FaceValue=100.0,
            CouponRate=0.0,
            IssueDate=pd.Timestamp('2024-01-01'),
            MaturityDate=pd.Timestamp('2030-01-01'),
            OriginalMaturityYears=6.0,
            MaturityCategory='notes',
            OriginalPrincipal=100.0,
            AdjustedPrincipal=100.0,
            ReferenceCPI_Issue=100.0,
            IndexRatio=1.0,
            IssueYieldAtIssue=0.01,
        )
        portfolio = pd.DataFrame([tips_bond], columns=BOND_PORTFOLIO_COLS).astype(PORTFOLIO_DTYPES, errors='ignore')

        baseline = minimal_params()
        baseline['initial_bonds_df'] = portfolio
        baseline['tips_params'] = {
            'cpi_start_level': 100.0,
            'cpi_annual_inflation': 0.12,
            'ref_cpi_lag_months': 0,
            'default_real_coupon_rate': 0.0,
        }
        baseline['initial_values']['tga'] = 500.0
        baseline['tga_params']['target_balance'] = 500.0

        enhanced = copy.deepcopy(baseline)
        enhanced['financing_cost_options'] = {'include_tips_inflation_accretion': True}

        baseline_results, _ = run_simulation(
            baseline, '2025-01-01', '2025-02-15', freq='W',
            scenario_name='tips_accretion_off',
        )
        enhanced_results, _ = run_simulation(
            enhanced, '2025-01-01', '2025-02-15', freq='W',
            scenario_name='tips_accretion_on',
        )

        assert enhanced_results['TIPSInflationAccretion_Period'].sum() > 0
        pd.testing.assert_series_equal(baseline_results['FinancingCost_Period'], enhanced_results['FinancingCost_Period'])
        enhanced_data = enhanced_results.iloc[1:]
        component_sum = (
            enhanced_data['InterestOutlay_Period']
            + enhanced_data['IssueDiscountCost_Period']
            + enhanced_data['FinancingAccrualAdjustment_Period']
            + enhanced_data['NonMarketableInterestCapitalized_Period']
            + enhanced_data['TIPSInflationAccretion_Period']
        )
        assert (enhanced_data['FinancingCost_Period'] - component_sum).abs().max() < 1e-6


# ===================================================================
# 5. Tranche Split Proration Tests
# ===================================================================

class TestTrancheSplitProration:
    """Quantity-linked fields must be prorated when a tranche is partially traded."""

    def test_tips_split_prorates_original_principal(self):
        """A partial TIPS trade should prorate OriginalPrincipal, not copy it whole."""
        # TIPS bond held by Banks
        tips_bond = make_bond_row(
            BondID=801,
            SecurityType='TIPS',
            HolderType='Banks',
            FaceValue=200.0,
            CouponRate=0.005,
            IssueDate=pd.Timestamp('2023-01-01'),
            MaturityDate=pd.Timestamp('2033-01-01'),
            OriginalMaturityYears=10.0,
            MaturityCategory='notes',
            OriginalPrincipal=200.0,
            AdjustedPrincipal=210.0,
            ReferenceCPI_Issue=100.0,
            IndexRatio=1.05,
            IssueProceeds=200.0,
        )
        # Private holds a bill — wants TIPS instead
        priv_bill = make_bond_row(
            BondID=802,
            SecurityType='Fixed',
            HolderType='Private',
            FaceValue=200.0,
            CouponRate=0.0,
            IssueDate=pd.Timestamp('2024-07-01'),
            MaturityDate=pd.Timestamp('2025-07-01'),
            OriginalMaturityYears=1.0,
            MaturityCategory='bills',
            IssueProceeds=192.0,
            IssuePriceRatio=0.96,
        )
        portfolio = pd.DataFrame(
            [tips_bond, priv_bill], columns=BOND_PORTFOLIO_COLS
        ).astype(PORTFOLIO_DTYPES, errors='ignore')

        # Banks wants bills, Private wants TIPS
        prefs = {h: {} for h in HOLDER_TYPES}
        prefs['Banks'] = {'bills_pct': 0.5, 'notes_pct': 0.0, 'bonds_pct': 0.0,
                          'tips_pct': 0.0, 'frn_pct': 0.0}
        prefs['Private'] = {'bills_pct': 0.0, 'notes_pct': 0.0, 'bonds_pct': 0.0,
                            'tips_pct': 0.5, 'frn_pct': 0.0}
        for h in ['CB', 'Foreign', 'FedInternal', 'TrustFunds']:
            prefs[h] = {'bills_pct': 0.0, 'notes_pct': 0.0, 'bonds_pct': 0.0,
                        'tips_pct': 0.0, 'frn_pct': 0.0}

        traded, _ = execute_preference_trades(
            portfolio, pd.Timestamp('2025-01-15'),
            [0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
            [0.04, 0.041, 0.042, 0.043, 0.045, 0.05],
            prefs, base_issuance_profile(), 'tips_split_test',
            tips_real_curve_years=[0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
            tips_real_curve_rates=[0.015, 0.016, 0.017, 0.018, 0.02, 0.022],
        )

        # Check that OriginalPrincipal is conserved across split pieces
        tips_rows = traded[traded['BondID'] == 801]
        total_orig_principal = tips_rows['OriginalPrincipal'].sum()
        assert abs(total_orig_principal - 200.0) < 1.0, (
            f"Total OriginalPrincipal across split TIPS tranches should be ~200, "
            f"got {total_orig_principal:.2f}"
        )
        # Also check AdjustedPrincipal is conserved
        total_adj_principal = tips_rows['AdjustedPrincipal'].sum()
        assert abs(total_adj_principal - 210.0) < 1.0, (
            f"Total AdjustedPrincipal across split TIPS tranches should be ~210, "
            f"got {total_adj_principal:.2f}"
        )
        # And IssueProceeds
        total_proceeds = tips_rows['IssueProceeds'].sum()
        assert abs(total_proceeds - 200.0) < 1.0, (
            f"Total IssueProceeds across split TIPS tranches should be ~200, "
            f"got {total_proceeds:.2f}"
        )


# ===================================================================
# 6. Mid-Quarter Fiscal Re-Anchor Tests
# ===================================================================

class TestMidQuarterFiscalReAnchor:
    """Fiscal events mid-quarter must recompute interpolation endpoints."""

    def test_mid_quarter_spending_shock(self):
        """A mid-quarter spending event should immediately affect GovSpending."""
        params = minimal_params()
        params['fiscal_params'] = {
            'initial_weekly_spending': 100.0,
            'initial_weekly_taxes': 100.0,
            'spending_growth_qtr': 0.0,
            'tax_growth_qtr': 0.0,
        }
        params['initial_values']['tga'] = 500.0
        params['tga_params']['target_balance'] = 500.0
        # Event fires mid-February (mid Q1)
        params['events'] = [{
            'date': '2025-02-15',
            'actions': [{
                'parameter_path': 'fiscal_params.initial_weekly_spending',
                'new_value': 200.0,
            }],
        }]
        results, _ = run_simulation(
            params, '2025-01-01', '2025-04-01', freq='W',
            scenario_name='mid_qtr_fiscal_test',
        )
        # After the event, spending should be near 200, not blending toward old target
        post_event = results.loc[results.index > pd.Timestamp('2025-02-15')]
        assert not post_event.empty
        # The first post-event spending should be closer to 200 than to 100
        first_post = post_event.iloc[0]['GovSpending']
        assert first_post > 150.0, (
            f"Post-event spending {first_post:.2f} should be closer to 200 than 100"
        )


# ===================================================================
# 7. Preference Coverage Validation Tests
# ===================================================================

class TestPreferenceCoverageValidation:
    """Active categories with zero preference coverage should error."""

    def test_zero_coverage_active_tips_raises_error(self):
        """If TIPS has nonzero target_percentage but no holder has tips_pct, validation should fail."""
        from tdc_validation import validate_sector_preferences
        prefs = {
            'Banks': {'bills_pct': 0.25, 'notes_pct': 0.25, 'bonds_pct': 0.25},
            'Private': {'bills_pct': 0.25, 'notes_pct': 0.25, 'bonds_pct': 0.25},
            'CB': {'bills_pct': 0.25, 'notes_pct': 0.25, 'bonds_pct': 0.25},
            'Foreign': {'bills_pct': 0.25, 'notes_pct': 0.25, 'bonds_pct': 0.25},
        }
        profile_with_tips = base_issuance_profile()
        profile_with_tips['TIPS'] = {'target_percentage': 0.10}
        errors = validate_sector_preferences(prefs, issuance_profile=profile_with_tips)
        assert any('tips_pct' in e for e in errors), (
            f"Expected error about missing tips_pct contributors. Got: {errors}"
        )

    def test_zero_coverage_inactive_category_ok(self):
        """If TIPS has 0 target_percentage, no tips_pct is fine."""
        from tdc_validation import validate_sector_preferences
        prefs = {
            'Banks': {'bills_pct': 0.25, 'notes_pct': 0.25, 'bonds_pct': 0.25},
            'Private': {'bills_pct': 0.25, 'notes_pct': 0.25, 'bonds_pct': 0.25},
            'CB': {'bills_pct': 0.25, 'notes_pct': 0.25, 'bonds_pct': 0.25},
            'Foreign': {'bills_pct': 0.25, 'notes_pct': 0.25, 'bonds_pct': 0.25},
        }
        profile_no_tips = base_issuance_profile()
        errors = validate_sector_preferences(prefs, issuance_profile=profile_no_tips)
        tips_errors = [e for e in errors if 'tips_pct' in e]
        assert len(tips_errors) == 0, f"Should not error on inactive TIPS: {tips_errors}"


# ===================================================================
# 8. TIPS Adjusted Principal in Debt Aggregates Tests
# ===================================================================

class TestTIPSDebtAggregates:
    """TIPS should use AdjustedPrincipal in debt aggregates."""

    def test_tips_debt_uses_adjusted_principal(self):
        """TotalDebt_Agg should reflect TIPS AdjustedPrincipal, not raw FaceValue."""
        tips_bond = make_bond_row(
            BondID=901,
            SecurityType='TIPS',
            HolderType='Private',
            FaceValue=100.0,
            CouponRate=0.005,
            IssueDate=pd.Timestamp('2024-01-01'),
            MaturityDate=pd.Timestamp('2034-01-01'),
            OriginalMaturityYears=10.0,
            MaturityCategory='notes',
            OriginalPrincipal=100.0,
            AdjustedPrincipal=110.0,
            ReferenceCPI_Issue=100.0,
            IndexRatio=1.1,
            IssueProceeds=100.0,
        )
        params = minimal_params()
        params['tips_params'] = {
            'cpi_start_level': 110.0,
            'cpi_annual_inflation': 0.03,
            'ref_cpi_lag_months': 3,
            'default_real_coupon_rate': 0.005,
        }
        portfolio = pd.DataFrame([tips_bond], columns=BOND_PORTFOLIO_COLS).astype(
            PORTFOLIO_DTYPES, errors='ignore'
        )
        params['initial_bonds_df'] = portfolio
        results, _ = run_simulation(
            params, '2025-01-01', '2025-02-01', freq='W',
            scenario_name='tips_agg_test',
        )
        # At t=0, TotalDebt_Agg should be ~110 (AdjustedPrincipal), not 100 (FaceValue)
        t0_debt = results.iloc[0]['TotalDebt_Agg']
        assert t0_debt > 105.0, (
            f"TotalDebt_Agg at t=0 should reflect AdjustedPrincipal (~110), got {t0_debt}"
        )
        # DebtHeldByType_TIPS should also reflect adjusted principal
        t0_tips_debt = results.iloc[0]['DebtHeldByType_TIPS']
        assert t0_tips_debt > 105.0, (
            f"DebtHeldByType_TIPS at t=0 should reflect AdjustedPrincipal (~110), got {t0_tips_debt}"
        )

    def test_tips_deflation_uses_unfloored_interim_principal_and_maturity_par_floor(self):
        active_tips = make_bond_row(
            BondID=902,
            SecurityType='TIPS',
            HolderType='Private',
            FaceValue=100.0,
            CouponRate=0.0,
            IssueDate=pd.Timestamp('2024-01-01'),
            MaturityDate=pd.Timestamp('2034-01-01'),
            OriginalMaturityYears=10.0,
            MaturityCategory='tips',
            OriginalPrincipal=100.0,
            AdjustedPrincipal=100.0,
            ReferenceCPI_Issue=100.0,
            IndexRatio=1.0,
        )
        maturing_tips = make_bond_row(
            BondID=903,
            SecurityType='TIPS',
            HolderType='Private',
            FaceValue=100.0,
            CouponRate=0.0,
            IssueDate=pd.Timestamp('2024-01-01'),
            MaturityDate=pd.Timestamp('2025-01-10'),
            OriginalMaturityYears=5.0,
            MaturityCategory='tips',
            OriginalPrincipal=100.0,
            AdjustedPrincipal=100.0,
            ReferenceCPI_Issue=100.0,
            IndexRatio=1.0,
        )
        params = minimal_params()
        params['initial_values']['tga'] = 500.0
        params['tga_params']['target_balance'] = 500.0
        params['tips_params'] = {
            'cpi_start_level': 100.0,
            'cpi_annual_inflation': -0.12,
            'ref_cpi_lag_months': 0,
            'default_real_coupon_rate': 0.0,
        }
        params['initial_bonds_df'] = pd.DataFrame(
            [active_tips, maturing_tips],
            columns=BOND_PORTFOLIO_COLS,
        ).astype(PORTFOLIO_DTYPES, errors='ignore')

        results, final_portfolio = run_simulation(
            params,
            '2025-01-01',
            '2025-02-01',
            freq='W',
            scenario_name='tips_deflation_test',
        )

        active_final = final_portfolio[final_portfolio['BondID'] == 902].iloc[0]
        assert active_final['AdjustedPrincipal'] < active_final['OriginalPrincipal']
        assert results.iloc[-1]['DebtHeldByType_TIPS'] < 100.0
        assert results['PrincipalPaid_Bonds'].sum() == pytest.approx(100.0, rel=1e-6)
        assert results['TDC_TIPSInflationCompensationToDU'].sum() == pytest.approx(0.0, abs=1e-12)


# ===================================================================
# 9. Schema-Strict Event Validation Tests
# ===================================================================

class TestSchemaStrictEventValidation:
    """Event validation must reject typos in leaf keys, bad dates, and missing new_value."""

    def test_typoed_leaf_path_rejected(self):
        """A typo in a leaf key should be caught by validation."""
        from tdc_validation import validate_events
        events = [{
            'date': '2025-06-01',
            'actions': [{'parameter_path': 'fiscal_params.initial_weekly_spedning', 'new_value': 200.0}],
        }]
        errors = validate_events(events)
        assert len(errors) > 0, "Typoed leaf key should produce validation error"
        assert any('spedning' in e or 'Invalid leaf' in e for e in errors)

    def test_valid_leaf_path_accepted(self):
        """A correct leaf key should pass validation."""
        from tdc_validation import validate_events
        events = [{
            'date': '2025-06-01',
            'actions': [{'parameter_path': 'fiscal_params.initial_weekly_spending', 'new_value': 200.0}],
        }]
        errors = validate_events(events)
        assert len(errors) == 0, f"Valid event should not produce errors: {errors}"

    def test_missing_new_value_rejected(self):
        """An action without new_value should be caught."""
        from tdc_validation import validate_events
        events = [{
            'date': '2025-06-01',
            'actions': [{'parameter_path': 'fiscal_params.initial_weekly_spending'}],
        }]
        errors = validate_events(events)
        assert any('new_value' in e for e in errors)

    def test_bad_date_rejected(self):
        """An unparseable date should be caught."""
        from tdc_validation import validate_events
        events = [{
            'date': 'not-a-date',
            'actions': [{'parameter_path': 'fiscal_params.initial_weekly_spending', 'new_value': 200.0}],
        }]
        errors = validate_events(events)
        assert any('unparseable' in e for e in errors)

    def test_set_nested_value_rejects_new_key(self):
        """_set_nested_value should refuse to create a new leaf key."""
        from simulation_core import _set_nested_value
        d = {'initial_weekly_spending': 100.0, 'initial_weekly_taxes': 80.0}
        result = _set_nested_value(d, ['typo_key'], 999.0)
        assert result is False, "_set_nested_value should return False for nonexistent key"
        assert 'typo_key' not in d

    def test_holder_pref_path_accepted(self):
        """A valid holder preference path should pass validation."""
        from tdc_validation import validate_events
        events = [{
            'date': '2025-06-01',
            'actions': [{'parameter_path': 'sector_preferences.Banks.bills_pct', 'new_value': 0.5}],
        }]
        errors = validate_events(events)
        assert len(errors) == 0, f"Valid holder pref path should not error: {errors}"

    def test_invalid_holder_pref_path_rejected(self):
        """A holder preference path with bad category should be rejected."""
        from tdc_validation import validate_events
        events = [{
            'date': '2025-06-01',
            'actions': [{'parameter_path': 'sector_preferences.Banks.stocks_pct', 'new_value': 0.5}],
        }]
        errors = validate_events(events)
        assert len(errors) > 0, "Invalid pref category 'stocks_pct' should be rejected"


# ===================================================================
# 9. Preference Key Validation Tests
# ===================================================================

class TestPreferenceKeyValidation:
    """Validate that typos in preference key names are caught."""

    def test_validate_sector_prefs_rejects_typo_key(self):
        """A preference key like 'billz_pct' should be rejected."""
        bad_prefs = {
            'Banks': {'billz_pct': 0.15, 'notes_pct': 0.20, 'bonds_pct': 0.10},
            'Private': {'bills_pct': 0.45, 'notes_pct': 0.50, 'bonds_pct': 0.60},
            'CB': {'bills_pct': 0.15, 'notes_pct': 0.05, 'bonds_pct': 0.05},
            'Foreign': {'bills_pct': 0.25, 'notes_pct': 0.25, 'bonds_pct': 0.25},
        }
        errors = validate_sector_preferences(bad_prefs, enforce_column_sums=False)
        assert any("unexpected key" in e and "billz_pct" in e for e in errors), (
            f"Expected error about 'billz_pct', got: {errors}"
        )


# ===================================================================
# 10. Config / Override Validation Tests
# ===================================================================

class TestConfigValidation:
    """Tests for config-level validation of required blocks and override keys."""

    def test_validate_run_params_rejects_missing_fiscal_params(self):
        """Missing 'fiscal_params' should be flagged as a required block."""
        from simulation_core import validate_run_params
        params = minimal_params()
        del params['fiscal_params']
        with pytest.raises(ValueError, match="Required parameter block 'fiscal_params'"):
            validate_run_params(params, scenario_name='missing_fiscal')

    def test_validate_run_params_accepts_valid_config(self):
        """A minimal valid config should pass validation without errors."""
        from simulation_core import validate_run_params
        params = minimal_params()
        # Should not raise
        validate_run_params(params, scenario_name='valid_config')

    def test_override_unknown_key_warns(self, capsys):
        """Unknown scenario override keys should produce a warning."""
        from simulation_core import VALID_OVERRIDE_KEYS
        overrides = {'fiscal_param': {'initial_weekly_spending': 100.0}}  # typo: missing 's'
        unknown = set(overrides.keys()) - VALID_OVERRIDE_KEYS
        assert unknown == {'fiscal_param'}, "Should detect the typo key"


# ===================================================================
# 11. Complex Event Path Validation Tests
# ===================================================================

class TestComplexEventPathValidation:
    """Tests for structural validation of yield_curve and issuance_profile event paths."""

    def test_event_path_yield_curve_typo_rejected(self):
        """yield_curve.yeers (typo) should be rejected by event validation."""
        from tdc_validation import validate_events
        events = [{
            'date': '2025-06-01',
            'actions': [{'parameter_path': 'yield_curve.yeers', 'new_value': [1, 2, 3]}],
        }]
        errors = validate_events(events)
        assert len(errors) > 0, "yield_curve.yeers should be rejected"
        assert any("yield_curve" in e for e in errors)

    def test_event_path_yield_curve_valid(self):
        """yield_curve.rates should be accepted."""
        from tdc_validation import validate_events
        events = [{
            'date': '2025-06-01',
            'actions': [{'parameter_path': 'yield_curve.rates', 'new_value': [0.04, 0.05]}],
        }]
        errors = validate_events(events)
        assert len(errors) == 0, f"yield_curve.rates should be valid: {errors}"

    def test_event_path_issuance_profile_valid(self):
        """treasury_issuance_profile.bills.target_percentage_of_remainder should be accepted."""
        from tdc_validation import validate_events
        events = [{
            'date': '2025-06-01',
            'actions': [{'parameter_path': 'treasury_issuance_profile.bills.target_percentage_of_remainder', 'new_value': 0.25}],
        }]
        errors = validate_events(events)
        assert len(errors) == 0, f"Valid issuance profile path should pass: {errors}"

    def test_event_path_issuance_profile_typo_rejected(self):
        """treasury_issuance_profile.bills.typo_key should be rejected."""
        from tdc_validation import validate_events
        events = [{
            'date': '2025-06-01',
            'actions': [{'parameter_path': 'treasury_issuance_profile.bills.typo_key', 'new_value': 0.25}],
        }]
        errors = validate_events(events)
        assert len(errors) > 0, "typo_key should be rejected"


# ===================================================================
# 12. Accounting Identity Tests
# ===================================================================

class TestAccountingIdentities:
    """Row-wise verification of the core accounting identities."""

    def test_tdc_decomposition_identity(self):
        """TDC_Change must equal sum of 5 decomposition components row-wise."""
        params = minimal_params()
        params['fiscal_params']['initial_weekly_spending'] = 120.0
        params['fiscal_params']['initial_weekly_taxes'] = 100.0
        params['initial_values']['tga'] = 500.0
        params['tga_params']['target_balance'] = 500.0
        results, _ = run_simulation(
            params, '2025-01-01', '2025-06-01', freq='W',
            scenario_name='identity_tdc',
        )
        data = results.iloc[1:]  # skip t0
        decomp_sum = (
            data['TDC_FiscalFlow']
            + data['TDC_DebtService']
            + data['TDC_AuctionAbsorption']
            + data['TDC_SecondaryTrades']
            + data['TDC_Other']
        )
        diff = (data['TDC_Change'] - decomp_sum).abs()
        assert diff.max() < 1e-6, f"TDC identity violated, max deviation: {diff.max()}"

    def test_default_fiscal_incidence_shares_preserve_results(self):
        baseline = minimal_params()
        baseline['fiscal_params']['initial_weekly_spending'] = 120.0
        baseline['fiscal_params']['initial_weekly_taxes'] = 100.0
        baseline['initial_values']['tga'] = 500.0
        baseline['tga_params']['target_balance'] = 500.0
        explicit = copy.deepcopy(baseline)
        explicit['fiscal_params']['du_share_spending'] = 1.0
        explicit['fiscal_params']['du_share_taxes'] = 1.0

        baseline_results, _ = run_simulation(
            baseline, '2025-01-01', '2025-03-01', freq='W',
            scenario_name='fiscal_incidence_default',
        )
        explicit_results, _ = run_simulation(
            explicit, '2025-01-01', '2025-03-01', freq='W',
            scenario_name='fiscal_incidence_explicit_default',
        )

        pd.testing.assert_frame_equal(baseline_results, explicit_results, check_dtype=False)

    def test_fiscal_incidence_du_share_satisfies_tdc_identity(self):
        params = minimal_params()
        params['fiscal_params']['initial_weekly_spending'] = 120.0
        params['fiscal_params']['initial_weekly_taxes'] = 100.0
        params['fiscal_params']['du_share_spending'] = 0.8
        params['fiscal_params']['du_share_taxes'] = 0.8
        params['initial_values']['tga'] = 500.0
        params['tga_params']['target_balance'] = 500.0

        results, _ = run_simulation(
            params, '2025-01-01', '2025-03-01', freq='W',
            scenario_name='fiscal_incidence_du_share',
        )
        data = results.iloc[1:]

        assert (data['TDC_FiscalFlow'] - data['PrimaryDeficit'] * 0.8).abs().max() < 1e-6
        decomp_sum = (
            data['TDC_FiscalFlow']
            + data['TDC_DebtService']
            + data['TDC_AuctionAbsorption']
            + data['TDC_SecondaryTrades']
            + data['TDC_Other']
        )
        assert (data['TDC_Change'] - decomp_sum).abs().max() < 1e-6

    def test_financing_cost_identity(self):
        """FinancingCost_Period must equal sum of its accrual components row-wise."""
        params = minimal_params()
        params['fiscal_params']['initial_weekly_spending'] = 120.0
        params['fiscal_params']['initial_weekly_taxes'] = 100.0
        params['initial_values']['tga'] = 500.0
        params['tga_params']['target_balance'] = 500.0
        results, _ = run_simulation(
            params, '2025-01-01', '2025-06-01', freq='W',
            scenario_name='identity_financing',
        )
        data = results.iloc[1:]
        component_sum = (
            data['InterestOutlay_Period']
            + data['IssueDiscountCost_Period']
            + data['FinancingAccrualAdjustment_Period']
            + data['NonMarketableInterestCapitalized_Period']
        )
        diff = (data['FinancingCost_Period'] - component_sum).abs()
        assert diff.max() < 1e-6, f"Financing cost identity violated, max deviation: {diff.max()}"


# ---------------------------------------------------------------------------
# Validation hardening tests
# ---------------------------------------------------------------------------

class TestStrictConfigValidation:
    """Tests for strict config and override validation rules."""

    def test_generic_cbo_config_blocks_are_admitted(self):
        """Phase 0 CBO root blocks should validate with generic TDCSim names."""
        config = {
            'funding_rule': {
                'mode': 'cbo_public_debt_target',
                'target_scope': 'cbo_public_debt',
                'controlled_scope': 'marketable_treasury_public',
                'target_tolerance_bil': 0.000001,
            },
            'baseline_input_paths': {
                'source_contract_file': 'source-contract.md',
                'source_fixture_file': 'tdcsim_cbo_source_fixtures.csv',
                'cbo_fiscal_baseline_file': 'tdcsim_cbo_fiscal_baseline.csv',
                'debt_stock_path_file': 'tdcsim_debt_stock_path.csv',
                'primary_deficit_path_file': 'tdcsim_primary_deficit_path.csv',
                'operating_cash_path_file': 'tdcsim_operating_cash_path.csv',
                'fiscal_incidence_policy_file': 'tdcsim_fiscal_incidence_policy.csv',
                'net_interest_bridge_file': 'tdcsim_net_interest_bridge.csv',
                'fed_holdings_path_file': 'tdcsim_fed_holdings_path.csv',
            },
            'data_vintage': {
                'forecast_name': 'cbo_2026_02_baseline',
                'forecast_publication_date': '2026-02-11',
                'actuals_available_as_of': '2026-06-12',
                'opening_state_date': '2026-06-12',
                'fiscal_actuals_through': '2026-05-31',
                'simulation_start_date': '2026-06-30',
                'simulation_end_date': '2036-09-30',
                'lookahead_policy': 'production_no_lookahead',
                'allow_lookahead': False,
            },
            'operating_cash_policy': {
                'mode': 'path',
                'fallback_mode': 'fail_closed',
                'operating_cash_definition': 'tga_only',
                'reserve_settlement_component': 'tga',
                'inflation_scalar': 1.0,
                'required_sensitivity_scalars': [0.0, 1.0],
            },
            'public_debt_bridge': {
                'mode': 'cbo_public_to_marketable_treasury_public',
                'claim_boundary': 'federal_public_debt_bridge',
                'missing_bridge_action': 'error',
                'treasury_only_allowed': False,
            },
            'fiscal_baseline': {
                'primary_deficit_mode': 'hard_input',
                'net_interest_mode': 'check_only',
                'total_deficit_mode': 'identity_check',
                'current_fy_splice': 'strict',
                'cb_remittance_cash_treatment': 'memo_only',
            },
            'fiscal_incidence_policy': {
                'mode': 'required',
                'policy_mode': 'explicit_scenario_assumption',
                'incidence_basis': 'signed_net_primary_proxy',
                'du_share': 0.99,
                'ru_share': 0.01,
                'required_sensitivities': [
                    {'du_share': 1.0, 'ru_share': 0.0},
                    {'du_share': 0.95, 'ru_share': 0.05},
                ],
            },
            'budget_interest': {
                'cbo_comparison_role': 'nonbinding_check',
                'scope_status': 'partial',
                'residual_policy': 'diagnostic',
                'calibration_mode': 'none',
                'warning_threshold': {'absolute_bil': 10.0, 'percent': 1.0},
                'red_threshold': {'absolute_bil': 25.0, 'percent': 2.5},
            },
        }

        assert validate_config(config) == []

    def test_generic_cbo_root_key_typo_rejected(self):
        """Root key typos should fail loudly instead of being ignored."""
        errors = validate_config({
            'funding_rules': {'mode': 'cbo_public_debt_target'},
        })

        assert any('unknown keys' in e.lower() and 'funding_rules' in e for e in errors)

    def test_generic_cbo_nested_key_typo_rejected(self):
        """Nested key typos inside admitted CBO blocks should fail loudly."""
        errors = validate_config({
            'funding_rule': {
                'mode': 'cbo_public_debt_target',
                'debt_target_tolrance_bil': 0.000001,
            },
        })

        assert any('funding_rule' in e and 'debt_target_tolrance_bil' in e for e in errors)

    def test_generic_cbo_block_accepted_in_scenario_override(self):
        """Scenario overrides may use admitted CBO blocks while typos still reject."""
        config = {
            'scenario_groups': [
                {
                    'group_name': 'CBO overrides',
                    'scenarios': [
                        {
                            'name': 'CBO debt target',
                            'overrides': {
                                'funding_rule': {
                                    'mode': 'cbo_public_debt_target',
                                    'target_tolerance_bil': 0.000001,
                                },
                            },
                        }
                    ],
                }
            ],
        }

        assert validate_config(config) == []

    def test_unknown_override_key_rejected_by_validate_config(self):
        """Unknown scenario override keys should produce validation errors."""
        config = {
            'yield_curve': {
                'use_static': True,
                'years': [1.0, 5.0, 10.0],
                'rates': [0.04, 0.045, 0.05],
            },
            'treasury_issuance_profile': {
                'bills': {
                    'category_cutoff_years': 1.0,
                    'target_percentage_of_remainder': 0.20,
                    'maturities': [0.25, 0.5, 1.0],
                    'maturity_distribution': [0.333, 0.333, 0.334],
                },
                'notes': {
                    'category_cutoff_years': 10.0,
                    'target_percentage_of_remainder': 0.60,
                    'maturities': [2.0, 5.0, 10.0],
                    'maturity_distribution': [0.333, 0.333, 0.334],
                },
                'bonds': {
                    'category_cutoff_years': 999.0,
                    'target_percentage_of_remainder': 0.20,
                    'maturities': [20.0, 30.0],
                    'maturity_distribution': [0.5, 0.5],
                },
                'remainder_maturity_years': 0.5,
            },
            'scenario_groups': [
                {
                    'group_name': 'Test',
                    'scenarios': [
                        {
                            'name': 'BadOverride',
                            'overrides': {
                                'fiscal_param': {},  # typo: missing 's'
                            },
                        }
                    ],
                }
            ],
        }
        errors = validate_config(config)
        assert any('unknown override keys' in e.lower() for e in errors), (
            f"Expected unknown override key error, got: {errors}"
        )

    def test_bad_crediting_frequency_rejected(self):
        """Typo 'semiannual' (without hyphen) should be rejected."""
        errors = validate_nonmarketable_params({
            'interest_crediting_frequency': 'semiannual',
        })
        assert len(errors) == 1
        assert 'semiannual' in errors[0]
        assert 'semi-annual' in errors[0]

    def test_valid_crediting_frequency_accepted(self):
        """Valid values 'semi-annual' and 'annual' should pass."""
        assert validate_nonmarketable_params({'interest_crediting_frequency': 'semi-annual'}) == []
        assert validate_nonmarketable_params({'interest_crediting_frequency': 'annual'}) == []

    def test_coarse_frequency_error_policy_rejected_by_validation(self):
        errors = validate_simulation_period({
            'start_date': '2025-01-01',
            'end_date': '2025-12-31',
            'frequency': 'ME',
            'coarse_frequency_action': 'error',
        })
        assert errors
        assert any('coarse relative to coupon timing' in e for e in errors)

    def test_coarse_frequency_warn_policy_allowed(self):
        errors = validate_simulation_period({
            'start_date': '2025-01-01',
            'end_date': '2025-12-31',
            'frequency': 'ME',
            'coarse_frequency_action': 'warn',
        })
        assert errors == []

    def test_run_metadata_records_coarse_frequency_warning(self):
        params = minimal_params()
        params['simulation_period'] = {
            'enable_preference_trading': False,
            'frequency': 'ME',
            'coarse_frequency_action': 'warn',
        }
        results, _ = run_simulation(
            params, '2025-01-01', '2025-04-01', freq='ME',
            scenario_name='monthly_warn',
        )
        assert results.attrs['run_metadata']['coarse_frequency_warning'] is not None

    def test_tips_target_without_maturities_rejected(self):
        """TIPS with target_percentage > 0 but no maturities should be rejected."""
        profile = {
            'bills': {
                'category_cutoff_years': 1.0,
                'target_percentage_of_remainder': 0.20,
                'maturities': [1.0],
                'maturity_distribution': [1.0],
            },
            'notes': {
                'category_cutoff_years': 10.0,
                'target_percentage_of_remainder': 0.60,
                'maturities': [5.0],
                'maturity_distribution': [1.0],
            },
            'bonds': {
                'category_cutoff_years': 999.0,
                'target_percentage_of_remainder': 0.20,
                'maturities': [30.0],
                'maturity_distribution': [1.0],
            },
            'remainder_maturity_years': 0.5,
            'TIPS': {
                'target_percentage': 0.10,
                # no maturities or maturity_distribution
            },
        }
        errors = validate_issuance_profile(profile)
        assert any('silently skipped' in e.lower() for e in errors), (
            f"Expected TIPS maturities error, got: {errors}"
        )

    def test_tips_target_zero_without_maturities_accepted(self):
        """TIPS with target_percentage = 0 should pass without maturities."""
        profile = {
            'bills': {
                'category_cutoff_years': 1.0,
                'target_percentage_of_remainder': 0.20,
                'maturities': [1.0],
                'maturity_distribution': [1.0],
            },
            'notes': {
                'category_cutoff_years': 10.0,
                'target_percentage_of_remainder': 0.60,
                'maturities': [5.0],
                'maturity_distribution': [1.0],
            },
            'bonds': {
                'category_cutoff_years': 999.0,
                'target_percentage_of_remainder': 0.20,
                'maturities': [30.0],
                'maturity_distribution': [1.0],
            },
            'remainder_maturity_years': 0.5,
            'TIPS': {
                'target_percentage': 0.0,
            },
        }
        errors = validate_issuance_profile(profile)
        assert not any('TIPS' in e and 'maturities' in e for e in errors)

    def test_positive_fixed_category_without_terms_is_rejected(self):
        profile = base_issuance_profile()
        profile['bills'] = {'target_percentage_of_remainder': 1.0}

        errors = validate_issuance_profile(profile)

        assert any('bills' in error and 'maturities' in error for error in errors)
        assert any(
            'bills' in error and 'maturity_distribution' in error
            for error in errors
        )

    def test_frn_issuance_uses_declared_maturity_distribution(self):
        profile = base_issuance_profile()
        profile['FRN'] = {
            'target_percentage': 1.0,
            'maturities': [3.0, 5.0],
            'maturity_distribution': [0.25, 0.75],
        }

        schedule = _build_issuance_supply_schedule(
            100.0,
            face_target_mode=True,
            issuance_leg='test',
            issuance_profile=profile,
            current_date=pd.Timestamp('2025-01-01'),
            pricing=_issuance_pricing_context(
                tips_real_curve_years=[],
                tips_real_curve_rates=[],
                current_yield_curve_years=[1.0, 10.0],
                current_yield_curve_rates=[0.04, 0.05],
                yield_interpolation_method='linear',
                yield_floor_zero=True,
                evaluated_nominal_shock=None,
                tips_real_coupon=0.0,
                frn_spread=0.001,
                cbo_funding_mode=False,
                cbo_inputs={},
                cbo_scenario_id='test',
            ),
        )

        frn_rows = [row for row in schedule if row['type'] == 'FRN']
        assert [row['maturity'] for row in frn_rows] == [3.0, 5.0]
        assert [row['face_amount'] for row in frn_rows] == pytest.approx([25.0, 75.0])


def test_loaded_initial_portfolio_rejects_missing_malformed_and_unknown_values():
    valid = pd.DataFrame([make_bond_row()], columns=BOND_PORTFOLIO_COLS)

    with pytest.raises(ValueError, match='missing required columns'):
        _process_loaded_initial_portfolio(valid.drop(columns=['FaceValue']), {})

    malformed = valid.copy()
    malformed['FaceValue'] = malformed['FaceValue'].astype(object)
    malformed.loc[0, 'FaceValue'] = 'not-a-number'
    with pytest.raises(ValueError, match='FaceValue.*malformed numerics'):
        _process_loaded_initial_portfolio(malformed, {})

    unknown = valid.copy()
    unknown.loc[0, 'SecurityType'] = 'MysteryBond'
    with pytest.raises(ValueError, match='unknown SecurityType'):
        _process_loaded_initial_portfolio(unknown, {})


def test_validation_rejects_options_the_engine_would_ignore():
    from tdc_validation import validate_financing_cost_options, validate_issuance_profile

    assert validate_financing_cost_options({'include_tips_inflation_accretion': True}) == []
    assert any('must be true' in e for e in validate_financing_cost_options({'include_tips_inflation_accretion': False}))
    profile = {'bills': {'share': 1.0}, 'tenor_transfer': {'kind': 'nominal', 'from_tenors': [30], 'to_tenor': 2,
                                                          'path': [{'date': '2026-06-21', 'fraction': 0.5}]}}
    assert any('bill_share_target_v1' in e for e in validate_issuance_profile(profile))
