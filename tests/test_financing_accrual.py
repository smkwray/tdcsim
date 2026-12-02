"""Treasury interest expense on the outstanding issue book."""

from hashlib import sha256
from io import StringIO

import pandas as pd
import pytest

from fed_income import accrued_interest
from sim_engine import _issue_amortization, run_simulation
from test_engine_and_validation import make_bond_row, minimal_params
from test_treasury_calendar import _params, _portfolio_row
from test_trc_routing import _routing


def single_security(start, end, freq, *, inflation=0.0, **terms):
    params = minimal_params()
    params['initial_values']['tga'] = 1000.0
    params['tga_params']['target_balance'] = 0.0
    params['yield_curve']['rates'] = [0.04] * len(params['yield_curve']['years'])
    params['tips_params'] = {'cpi_start_level': 100.0, 'reference_cpi_start_level': 100.0,
                             'cpi_annual_inflation': inflation, 'ref_cpi_lag_months': 0}
    params['initial_bonds_df'] = pd.DataFrame([make_bond_row(**terms)])
    result, _ = run_simulation(params, start, end, freq=freq)
    assert result['NewDebtIssued'].sum() == 0.0
    return result


def test_equal_borrowing_and_half_year_yield_give_equal_daily_bill_and_coupon_cost():
    # Both raise 100 on January 1 and pay 102 on July 1, a 2% half-year return.
    terms = dict(IssueDate=pd.Timestamp('2025-01-01'), MaturityDate=pd.Timestamp('2025-07-01'),
                 OriginalMaturityYears=0.5, IssueYieldAtIssue=0.04, IssueProceeds=100.0)
    for face, coupon in [(102.0, 0.0), (100.0, 0.04)]:
        kwargs = dict(**terms, FaceValue=face, CouponRate=coupon)
        partial = single_security('2025-01-01', '2025-01-08', 'D', **kwargs)
        assert partial.FinancingCost_Period.iloc[1:].to_numpy() == pytest.approx([2/181] * 7)
        assert partial.FinancingCost_Cumulative.iloc[-1] == pytest.approx(2*7/181)
        assert partial.InterestOutlay_Period.sum() == 0
        life = single_security('2025-01-01', '2025-07-01', 'MS', **kwargs)
        assert life.FinancingCost_Cumulative.iloc[-1] == pytest.approx(2)
        assert life.DebtServiceOutlay_Period.sum() - 100 == pytest.approx(2)


@pytest.mark.parametrize('dirty_price', [98.0, 104.0])
def test_reopening_cost_from_sale_to_maturity(dirty_price):
    issue = pd.Timestamp('2025-04-01')
    terms = dict(IssueDate=issue, DatedDate=pd.Timestamp('2025-01-01'), MaturityDate=pd.Timestamp('2025-07-01'),
                 FirstInterestPaymentDate=pd.Timestamp('2025-07-01'), CouponRate=0.04, IssueProceeds=dirty_price)
    row = pd.DataFrame([make_bond_row(**terms)])
    received = accrued_interest(row, issue)['coupon']
    assert received.iloc[0] == pytest.approx(2*90/181)
    daily_discount = _issue_amortization(row, row.FaceValue, received).iloc[0]
    assert daily_discount == pytest.approx((100 - (dirty_price - received.iloc[0])) / 91)
    result = single_security(issue, '2025-07-01', 'MS', IssueAmortizationPerDay=daily_discount, **terms)
    assert result.FinancingCost_Period.iloc[1] == pytest.approx(30 * (2/181 + daily_discount))
    assert result.FinancingCost_Cumulative.iloc[-1] == pytest.approx(102-dirty_price)
    assert result.DebtServiceOutlay_Period.sum() == pytest.approx(102)


@pytest.mark.parametrize('security,inflation', [('FRN', 0), ('TIPS', 0.05), ('TIPS', -0.05)])
def test_indexed_security_lifetime_cost_matches_cash(security, inflation):
    start, end = pd.Timestamp('2025-01-01'), pd.Timestamp('2025-07-01')
    result = single_security(start, end, 'MS', inflation=inflation, SecurityType=security,
                             IssueDate=start, DatedDate=start, MaturityDate=end, LastAccrualDate=start,
                             ReferenceCPI_Issue=100., CouponRate=0.02 if security=='TIPS' else 0.,
                             FixedSpread=0.002, BenchmarkRate_FRN=0.04)
    if security=='FRN':
        assert result.FinancingCost_Period.iloc[1] == pytest.approx(100 * .042 * 31 / 360)
    assert result.FinancingCost_Cumulative.iloc[-1] == pytest.approx(result.DebtServiceOutlay_Period.sum() - 100)


def test_nonmarketable_interest_is_earned_before_credit_and_capitalized_once():
    result = single_security('2024-12-31', '2025-06-30', 'ME', SecurityType='NonMarketable',
                             HolderType='TrustFunds', IssueDate=pd.Timestamp('2024-12-31'),
                             MaturityDate=pd.Timestamp('2025-06-30'), CouponRate=0.)
    assert result.FinancingCost_Cumulative.iloc[1] == pytest.approx(2 * 31/181)
    assert result.NonMarketableInterestCapitalized_Period.iloc[1] == 0
    assert result.NonMarketableInterestCapitalized_Period.sum() == pytest.approx(2)
    assert result.FinancingCost_Cumulative.iloc[-1] == pytest.approx(result.PrincipalPaid_Bonds.sum()-100)


def test_cash_and_positions_match_the_pre_accrual_run(tmp_path):
    # Frozen before the cost change. Includes weekends, principal and coupon settlements,
    # issuance and reopenings. Compare all pre-existing non-cost result and position fields.
    params = _params(tmp_path, [_portfolio_row(1010, security_type='Fixed', years=2.,
                                                maturity='2026-07-05', face=15)])
    params['trc_routing'] = _routing()
    result, lots = run_simulation(params, '2026-06-30', '2026-07-31', freq='D', scenario_name='baseline')
    assert result.NewDebtIssued.sum() > 0
    for frame, digest in [
        (result.drop(columns=['FinancingCost_Period','FinancingCost_Cumulative','FinancingAccrualAdjustment_Period']),
         'bb76cfd92a2c879e8f5918d356aec1b0077c29eb325d856764bdd5abe7981b55'),
        (lots.drop(columns='IssueAmortizationPerDay'),
         '754da3b4135d71ff0f68e96bf67e9ac3c242afe16f53e6cb6ba9b430804de9fe'),
        (result.attrs['trc_results'], '4506d589d9f8299d3e685091150b0dbc1900a7f062aea62766e341091201ea09'),
    ]:
        exported = pd.read_csv(StringIO(frame.to_csv()), index_col=0)
        assert sha256(exported.to_csv(float_format='%.8f', lineterminator='\n').encode()).hexdigest() == digest
