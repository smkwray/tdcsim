"""Treasury interest expense on the outstanding issue book."""

import json
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest

import sim_engine
from fed_income import accrued_interest
from sim_engine import _issue_amortization, run_simulation
from tips_indexation import value_opening_tips
from test_engine_and_validation import make_bond_row, minimal_params
from test_treasury_calendar import _params, _portfolio_row
from test_trc_routing import _routing


def single_security(start, end, freq, *, inflation=0.0, events=(), **terms):
    params = minimal_params()
    params['events'] = list(events)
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


def test_opening_reopening_stated_at_its_clean_price_costs_its_net_cash():
    # An opening book states the auction price, before the 0.994 of accrued interest the
    # buyer adds; Treasury receives 104 and pays 102, a net cost of -2.
    issue = pd.Timestamp('2025-04-01')
    received = 2*90/181
    terms = dict(IssueDate=issue, DatedDate=pd.Timestamp('2025-01-01'), MaturityDate=pd.Timestamp('2025-07-01'),
                 FirstInterestPaymentDate=pd.Timestamp('2025-07-01'), CouponRate=0.04,
                 IssuePriceRatio=(104 - received) / 100, IssueProceeds=104 - received)
    result = single_security(issue, '2025-07-01', 'MS', **terms)
    assert result.FinancingCost_Cumulative.iloc[-1] == pytest.approx(-2)


def test_carried_opening_state_must_carry_issue_amortization(tmp_path):
    # A carried lot's proceeds include the buyer's accrued interest, so its clean discount
    # cannot be recovered from proceeds and face.
    start = '2026-06-21'
    (tmp_path / 'source_contract_smoke.json').write_text(json.dumps({
        'date_range': {'opening_state_date': start}, 'opening_portfolio_construction': {},
        'derived_forecast_state': {'opening_state_date': start}}))
    book = pd.DataFrame([make_bond_row(IssueProceeds=104.0, IssueAmortizationPerDay=-0.033)])
    assert value_opening_tips(book, tmp_path, simulation_start_date=start) is book
    with pytest.raises(ValueError, match='IssueAmortizationPerDay'):
        value_opening_tips(book.assign(IssueAmortizationPerDay=float('nan')), tmp_path, simulation_start_date=start)


def test_nonmarketable_rate_cut_applies_from_its_date_without_restating_earlier_interest():
    cut = {'date': '2025-04-01', 'actions': [{'parameter_path': 'yield_curve.rates', 'new_value': [0.02] * 8}]}
    result = single_security('2024-12-31', '2025-04-05', 'D', SecurityType='NonMarketable', HolderType='TrustFunds',
                             IssueDate=pd.Timestamp('2024-12-31'), MaturityDate=pd.Timestamp('2025-12-31'),
                             CouponRate=0., events=[cut])
    daily = result.FinancingCost_Period.iloc[1:]
    assert daily.loc[:'2025-03-31'].to_numpy() == pytest.approx([100 * .04 / 2 / 181] * 90)
    assert daily.loc['2025-04-01':].to_numpy() == pytest.approx([100 * .02 / 2 / 181] * 5)


@pytest.mark.parametrize('end', ['2025-04-06', '2025-04-02'])
def test_weekly_nonmarketable_accrual_dates_a_rate_cut_as_the_daily_run_does(end):
    # The 2% rate takes effect April 1. The weekly closes are Sundays, March 30 and April 6:
    # the April 6 close must keep March 31 at 4%, and a run ending Thursday, April 2, after
    # the last close must give April 1 and 2 the 2% rate. Both match the daily run.
    cut = {'date': '2025-04-01', 'actions': [{'parameter_path': 'yield_curve.rates', 'new_value': [0.02] * 8}]}
    terms = dict(SecurityType='NonMarketable', HolderType='TrustFunds', IssueDate=pd.Timestamp('2024-12-31'),
                 MaturityDate=pd.Timestamp('2025-12-31'), CouponRate=0., events=[cut])
    cost = {freq: single_security('2025-01-05', end, freq, **terms).FinancingCost_Cumulative.iloc[-1]
            for freq in ('D', 'W')}
    after_cut = (pd.Timestamp(end) - pd.Timestamp('2025-03-31')).days
    expected = 100 / 2 / 181 * (85 * .04 + after_cut * .02)
    assert cost['D'] == pytest.approx(expected)
    assert cost['W'] == pytest.approx(cost['D'], rel=1e-12)


def test_tips_coupon_awaiting_payment_keeps_its_due_date_index(tmp_path, monkeypatch):
    # The coupon due Saturday, August 15, is paid Monday at Saturday's index. Reference CPI
    # rises 0.05% a day. Without the coupon, cash through Sunday and principal are the same,
    # so the cost difference is the coupon interest earned in its new 184-day period.
    monkeypatch.setattr(sim_engine, 'build_projected_cpi_lookup_from_macro',
                        lambda macro, dates, **_: {d: 300 * 1.0005 ** (d - dates[0]).days for d in dates})
    costs = []
    for coupon in (0.10, 0.):
        row = _portfolio_row(1020, security_type='Fixed', years=5., maturity='2030-08-15', face=1000)
        row.update(SecurityType='TIPS', CouponRate=coupon, ReferenceCPI_Issue=300.)
        params = _params(tmp_path / str(coupon), [row])
        result, _ = run_simulation(params, '2026-06-30', '2026-08-18', freq='D', scenario_name='baseline')
        costs.append(result.FinancingCost_Period)
    earned = costs[0] - costs[1]

    def principal(day):
        return 1000 * 1.0005 ** (pd.Timestamp(day) - pd.Timestamp('2026-06-30')).days

    assert earned['2026-08-16'] == pytest.approx(principal('2026-08-16') * .05 / 184)
    assert earned['2026-08-17'] == pytest.approx((2 * principal('2026-08-17') - principal('2026-08-16')) * .05 / 184)


@pytest.mark.parametrize('maturity,cost', [('2025-06-30', 9 * 2/181), ('2025-01-13', 8/14 * 2)])
def test_weekly_run_accrues_through_the_requested_end(maturity, cost):
    # The weekly closes are Sundays, January 5 and 12; the run is requested through Tuesday,
    # January 14, nine days of interest. The coupon due Monday on the second note, for its
    # 14-day period, is still owed.
    result = single_security('2025-01-01', '2025-01-14', 'W', IssueDate=pd.Timestamp('2024-12-30'),
                             MaturityDate=pd.Timestamp(maturity))
    assert list(result.index) == [pd.Timestamp('2025-01-05'), pd.Timestamp('2025-01-12')]
    assert result.FinancingCost_Cumulative.iloc[-1] == pytest.approx(cost)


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
    # tests/fixtures/pre_accrual_cash holds this run's results, final lots and TRC table from
    # the code before the cost change (equal there to 8 decimals). The month includes weekends,
    # principal and coupon settlements, issuance and reopenings. Every pre-existing non-cost
    # field must still match; the tolerance only absorbs floating-point differences between
    # platforms.
    params = _params(tmp_path, [_portfolio_row(1010, security_type='Fixed', years=2.,
                                                maturity='2026-07-05', face=15)])
    params['trc_routing'] = _routing()
    result, lots = run_simulation(params, '2026-06-30', '2026-07-31', freq='D', scenario_name='baseline')
    assert result.NewDebtIssued.sum() > 0
    frozen = Path(__file__).parent / 'fixtures' / 'pre_accrual_cash'
    for name, frame in [
        ('results', result.drop(columns=['FinancingCost_Period', 'FinancingCost_Cumulative',
                                         'FinancingAccrualAdjustment_Period'])),
        ('lots', lots.drop(columns='IssueAmortizationPerDay')),
        ('trc', result.attrs['trc_results']),
    ]:
        exported = pd.read_csv(StringIO(frame.to_csv()), index_col=0)
        expected = pd.read_csv(frozen / f'{name}.csv', index_col=0)
        pd.testing.assert_frame_equal(exported, expected, check_dtype=False, check_exact=False,
                                      rtol=1e-9, atol=1e-7)


def test_basket_rate_accrual_does_not_depend_on_how_often_it_is_evaluated():
    # The only basket security is four years from maturity on January 4, 2025, and leaves the
    # four-year basket the next day, so January 2-4 earn 4% and January 5-8 earn nothing. One
    # evaluation over the week must give what seven daily evaluations give.
    book = pd.DataFrame({
        'SecurityType': ['NonMarketable', 'Fixed'], 'Status': ['Active', 'Active'], 'FaceValue': [100.0, 50.0],
        'IssueDate': pd.to_datetime(['2024-12-31', '2024-01-04']),
        'MaturityDate': pd.to_datetime([None, '2029-01-04']),
    })
    params = {'rate_setting_method': 'avg_outstanding_marketable_yield', 'marketable_basket_min_remaining_maturity': 4.0}

    def inputs_on(day):
        return 'flat', (params, [1.0, 30.0], [0.04, 0.04])

    def earned(since, day):
        return sim_engine._nonmarketable_earned(book, pd.Timestamp(since), pd.Timestamp(day), 'semi-annual',
                                                inputs_on, 'linear', False, None)

    days = pd.date_range('2025-01-01', '2025-01-08')
    by_day = sum(earned(a, b) for a, b in zip(days[:-1], days[1:]))
    assert by_day == pytest.approx(100 * .04 / 2 / 181 * 3)
    assert earned('2025-01-01', '2025-01-08') == pytest.approx(by_day)
