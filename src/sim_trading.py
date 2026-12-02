
"""Portfolio valuation and secondary-market preference trading."""

import traceback

import numpy as np
import pandas as pd

from mmf_eligibility import mmf_may_acquire

from tdc_shared import (
    BOND_PORTFOLIO_COLS,
    DAYS_PER_YEAR_ACTUAL,
    HOLDER_TYPES,
    INTRAGOV_HOLDERS,
    MARKETABLE_PREFERENCE_CATEGORIES,
    PORTFOLIO_DTYPES,
    PRIVATE_SUBBUCKET_DOMESTIC_NONBANK,
    PRIVATE_SUBBUCKET_MMF,
    PRIVATE_SUBBUCKETS,
    SECURITY_TYPES,
    TGA_FLOOR_TOLERANCE,
)
from fed_income import accrued_interest as lot_accrued_interest
from sim_pricing import (
    calculate_bond_market_price,
    get_security_category_for_prefs,
    get_yield_for_maturity,
    value_treasury_security,
)


def _private_subbucket(row_or_value) -> str:
    value = row_or_value.get('HolderSubBucket', '') if hasattr(row_or_value, 'get') else row_or_value
    value = '' if pd.isna(value) else str(value)
    return value if value in PRIVATE_SUBBUCKETS else PRIVATE_SUBBUCKET_DOMESTIC_NONBANK


def _zero_private_routes() -> dict[str, float]:
    return {route: 0.0 for route in PRIVATE_SUBBUCKETS}


def calculate_portfolio_value_and_composition(
    portfolio_df,
    current_date,
    yield_curve_years,
    yield_curve_rates,
    *,
    tips_real_curve_years=None,
    tips_real_curve_rates=None,
):
    """
    Calculates total dirty market value and composition by holder and security type.
    """
    if portfolio_df is None or portfolio_df.empty:
        empty_val = {h: 0.0 for h in HOLDER_TYPES}
        empty_comp = {h: {st: 0.0 for st in SECURITY_TYPES} for h in HOLDER_TYPES}
        empty_type = {st: 0.0 for st in SECURITY_TYPES}
        return (empty_val, empty_comp, empty_type)
    active_portfolio = portfolio_df[portfolio_df['Status'] == 'Active'].copy()
    if active_portfolio.empty:
        empty_val = {h: 0.0 for h in HOLDER_TYPES}
        empty_comp = {h: {st: 0.0 for st in SECURITY_TYPES} for h in HOLDER_TYPES}
        empty_type = {st: 0.0 for st in SECURITY_TYPES}
        return (empty_val, empty_comp, empty_type)
    required_cols = ['TimeToMaturity', 'DiscountYield', 'CleanPrice', 'AccruedInterest', 'DirtyValue', 'DirtyPriceRatio']
    recalculate_pricing = False
    for col in required_cols:
        if col not in active_portfolio.columns or active_portfolio[col].isnull().any():
            recalculate_pricing = True
            break
    if recalculate_pricing:
        active_portfolio['TimeToMaturity'] = (active_portfolio['MaturityDate'] - current_date).dt.total_seconds() / (DAYS_PER_YEAR_ACTUAL * 24 * 60 * 60)
        active_portfolio['TimeToMaturity'] = active_portfolio['TimeToMaturity'].clip(lower=0.0)
        active_portfolio['DiscountYield'] = active_portfolio['TimeToMaturity'].apply(lambda ttm: get_yield_for_maturity(ttm, yield_curve_years, yield_curve_rates, method='pchip') if ttm > TGA_FLOOR_TOLERANCE else np.nan)

        def calculate_row_prices(row):
            security_type = row['SecurityType']
            frequency = 4 if security_type == 'FRN' else 2
            if (
                security_type == 'TIPS'
                and tips_real_curve_years
                and tips_real_curve_rates
            ):
                real_yield = get_yield_for_maturity(
                    row['TimeToMaturity'],
                    tips_real_curve_years,
                    tips_real_curve_rates,
                    method='pchip',
                    floor_zero=False,
                )
                priced = value_treasury_security(
                    settlement_date=current_date,
                    maturity_date=row['MaturityDate'],
                    coupon_rate=row['CouponRate'],
                    discount_yield=real_yield,
                    security_type='TIPS',
                    face_value=row['FaceValue'],
                    adjusted_principal=row.get('AdjustedPrincipal'),
                    original_principal=row.get('OriginalPrincipal'),
                    issue_date=row.get('IssueDate'),
                    first_interest_payment_date=row.get('FirstInterestPaymentDate'),
                    frequency=frequency,
                    projected_adjusted_principal_at_maturity=row.get('AdjustedPrincipal'),
                    nominal_discount_yield=row['DiscountYield'],
                )
                return pd.Series(
                    [
                        priced['clean'],
                        priced['accrued'],
                        priced['dirty'],
                        priced['dirty'] / row['FaceValue'],
                    ]
                )
            discounted_cash_flow_value = calculate_bond_market_price(
                row['FaceValue'],
                row['CouponRate'],
                row['MaturityDate'],
                current_date,
                row['DiscountYield'],
                security_type,
                row.get('AdjustedPrincipal'),
                row.get('OriginalPrincipal'),
                row.get('AccruedInterest_FRN'),
                frequency,
            )
            # Accrued from Treasury's dated date on the maturity-anchored schedule, as every trade
            # and the Fed's book accrue it.
            accrued_interest = float(lot_accrued_interest(pd.DataFrame([row]), current_date).to_numpy().sum())
            coupon_rate = row['CouponRate']
            # The legacy pricing kernel returns a dirty discounted-cash-flow value for
            # coupon-bearing Fixed/TIPS, but a clean par value for FRNs/nonmarketables.
            is_coupon_bearing_discounted_security = (
                security_type in ('Fixed', 'TIPS')
                and not pd.isna(coupon_rate)
                and float(coupon_rate) > TGA_FLOOR_TOLERANCE
            )
            if is_coupon_bearing_discounted_security:
                dirty_value = discounted_cash_flow_value
                clean_price = dirty_value - accrued_interest
            else:
                clean_price = discounted_cash_flow_value
                dirty_value = clean_price + accrued_interest
            dirty_price_ratio = dirty_value / row['FaceValue'] if row['FaceValue'] > TGA_FLOOR_TOLERANCE else 1.0
            return pd.Series([clean_price, accrued_interest, dirty_value, dirty_price_ratio])
        price_results = active_portfolio.apply(calculate_row_prices, axis=1)
        price_results.columns = ['CleanPrice', 'AccruedInterest', 'DirtyValue', 'DirtyPriceRatio']
        active_portfolio[['CleanPrice', 'AccruedInterest', 'DirtyValue', 'DirtyPriceRatio']] = price_results
        active_portfolio['CleanPrice'] = active_portfolio['CleanPrice'].fillna(0.0)
        active_portfolio['AccruedInterest'] = active_portfolio['AccruedInterest'].fillna(0.0)
        active_portfolio['DirtyValue'] = active_portfolio['DirtyValue'].fillna(0.0)
        active_portfolio['DirtyPriceRatio'] = active_portfolio['DirtyPriceRatio'].fillna(1.0).replace([np.inf, -np.inf], 1.0)
    active_portfolio['DirtyValue'] = active_portfolio['DirtyValue'].clip(lower=0.0)
    value_by_holder = active_portfolio.groupby('HolderType')['DirtyValue'].sum().to_dict()
    value_by_type = active_portfolio.groupby('SecurityType')['DirtyValue'].sum().to_dict()
    composition_by_holder = {}
    for holder in HOLDER_TYPES:
        holder_total_value = value_by_holder.get(holder, 0.0)
        composition = {}
        if holder_total_value > TGA_FLOOR_TOLERANCE:
            holder_portfolio = active_portfolio[active_portfolio['HolderType'] == holder]
            type_values = holder_portfolio.groupby('SecurityType')['DirtyValue'].sum()
            for sec_type in SECURITY_TYPES:
                composition[sec_type] = type_values.get(sec_type, 0.0) / holder_total_value
        else:
            for sec_type in SECURITY_TYPES:
                composition[sec_type] = 0.0
        composition_by_holder[holder] = composition
    for holder in HOLDER_TYPES:
        value_by_holder.setdefault(holder, 0.0)
    for sec_type in SECURITY_TYPES:
        value_by_type.setdefault(sec_type, 0.0)
    try:
        if portfolio_df.index.equals(active_portfolio.index):
            cols_to_update_cache = ['TimeToMaturity', 'DiscountYield', 'CleanPrice', 'AccruedInterest', 'DirtyValue', 'DirtyPriceRatio']
            portfolio_df.update(active_portfolio[cols_to_update_cache])
    except Exception:
        pass
    return (value_by_holder, composition_by_holder, value_by_type)

def execute_preference_trades(
    bond_portfolio,
    current_date,
    yield_curve_years,
    yield_curve_rates,
    sector_target_prefs,
    issuance_profile,
    scenario_name,
    *,
    tips_real_curve_years=None,
    tips_real_curve_rates=None,
    trc_ledger=None,
    record_mmf_acquisition=None,
):
    """
    Executes secondary market trades between holders based on deviations from their target portfolio preferences.
    Uses CURRENT sector_target_prefs passed in.
    """
    tradeable_mask = (bond_portfolio['SecurityType'] != 'NonMarketable') & (bond_portfolio['Status'] == 'Active')
    if not tradeable_mask.any():
        return (bond_portfolio, {'reserve_change': 0.0, 'deposit_change': 0.0, 'tga_change': 0.0, 'tga_drain': 0.0, 'deposit_change_private_deposit_funded': 0.0, 'deposit_change_private_mmf': 0.0})
    if (
        (tradeable_mask & bond_portfolio['SecurityType'].eq('TIPS')).any()
        and (not tips_real_curve_years or not tips_real_curve_rates)
    ):
        raise ValueError('TIPS preference trading requires an explicit real yield curve.')
    try:
        bond_portfolio = bond_portfolio.astype(PORTFOLIO_DTYPES, errors='ignore')
    except Exception:
        return (bond_portfolio, {'reserve_change': 0.0, 'deposit_change': 0.0, 'tga_change': 0.0, 'tga_drain': 0.0, 'deposit_change_private_deposit_funded': 0.0, 'deposit_change_private_mmf': 0.0})
    if 'HolderSubBucket' not in bond_portfolio.columns:
        bond_portfolio['HolderSubBucket'] = ''
    private_mask = bond_portfolio['HolderType'] == 'Private'
    bond_portfolio.loc[private_mask, 'HolderSubBucket'] = bond_portfolio.loc[private_mask, 'HolderSubBucket'].apply(_private_subbucket)
    bond_portfolio.loc[~private_mask, 'HolderSubBucket'] = ''
    tradeable_portfolio = bond_portfolio[tradeable_mask].copy()
    calculate_portfolio_value_and_composition(
        tradeable_portfolio,
        current_date,
        yield_curve_years,
        yield_curve_rates,
        tips_real_curve_years=tips_real_curve_years,
        tips_real_curve_rates=tips_real_curve_rates,
    )
    if 'DirtyValue' not in tradeable_portfolio.columns or tradeable_portfolio['DirtyValue'].isnull().any():
        return (bond_portfolio, {'reserve_change': 0.0, 'deposit_change': 0.0, 'tga_change': 0.0, 'tga_drain': 0.0, 'deposit_change_private_deposit_funded': 0.0, 'deposit_change_private_mmf': 0.0})
    value_by_holder_tradeable = tradeable_portfolio.groupby('HolderType')['DirtyValue'].sum().to_dict()
    imbalance_values = {}
    for holder in HOLDER_TYPES:
        holder_total_value = value_by_holder_tradeable.get(holder, 0.0)
        holder_portfolio_subset = tradeable_portfolio[tradeable_portfolio['HolderType'] == holder]
        holder_imbalances = {}
        target_prefs = sector_target_prefs.get(holder, {})
        target_bills_pct = target_prefs.get('bills_pct', 0.0)
        target_notes_pct = target_prefs.get('notes_pct', 0.0)
        target_bonds_pct = target_prefs.get('bonds_pct', 0.0)
        target_tips_pct = target_prefs.get('tips_pct', 0.0)
        target_frn_pct = target_prefs.get('frn_pct', 0.0)
        actual_values_by_cat = {
            cat: 0.0 for cat in MARKETABLE_PREFERENCE_CATEGORIES
        }
        for _, row in holder_portfolio_subset.iterrows():
            cat_key = get_security_category_for_prefs(row['SecurityType'], row['OriginalMaturityYears'], issuance_profile)
            if cat_key in actual_values_by_cat:
                actual_values_by_cat[cat_key] += row['DirtyValue']
        actual_bills_value = actual_values_by_cat['bills']
        actual_notes_value = actual_values_by_cat['notes']
        actual_bonds_value = actual_values_by_cat['bonds']
        actual_tips_value = actual_values_by_cat['tips']
        actual_frn_value = actual_values_by_cat['frn']
        if holder_total_value > TGA_FLOOR_TOLERANCE:
            holder_imbalances['bills'] = actual_bills_value - holder_total_value * target_bills_pct
            holder_imbalances['notes'] = actual_notes_value - holder_total_value * target_notes_pct
            holder_imbalances['bonds'] = actual_bonds_value - holder_total_value * target_bonds_pct
            holder_imbalances['tips'] = actual_tips_value - holder_total_value * target_tips_pct
            holder_imbalances['frn'] = actual_frn_value - holder_total_value * target_frn_pct
        else:
            for cat in MARKETABLE_PREFERENCE_CATEGORIES:
                holder_imbalances[cat] = 0.0
        imbalance_values[holder] = holder_imbalances
    potential_trades = []
    for seller, seller_imbalances in imbalance_values.items():
        for buyer, buyer_imbalances in imbalance_values.items():
            if seller == buyer:
                continue
            for category, seller_surplus in seller_imbalances.items():
                buyer_deficit = buyer_imbalances.get(category, 0.0)
                if seller_surplus > TGA_FLOOR_TOLERANCE and buyer_deficit < -TGA_FLOOR_TOLERANCE:
                    trade_magnitude = min(seller_surplus, abs(buyer_deficit))
                    potential_trades.append({'seller': seller, 'buyer': buyer, 'category': category, 'magnitude_value': trade_magnitude})
    potential_trades.sort(key=lambda x: x['magnitude_value'], reverse=True)
    net_reserve_change = 0.0
    net_deposit_change = 0.0
    net_deposit_change_by_private_route = _zero_private_routes()
    net_tga_change_inflow = 0.0
    net_tga_drain_outflow = 0.0
    max_trades_per_round = 250
    trade_count = 0
    modified_portfolio = bond_portfolio.copy()
    tradeable_portfolio_indexed = tradeable_portfolio.reset_index(drop=True)
    for trade_info in potential_trades:
        if trade_count >= max_trades_per_round:
            break
        seller = trade_info['seller']
        buyer = trade_info['buyer']
        category = trade_info['category']
        current_seller_surplus = imbalance_values.get(seller, {}).get(category, 0.0)
        current_buyer_deficit = imbalance_values.get(buyer, {}).get(category, 0.0)
        if not (current_seller_surplus > TGA_FLOOR_TOLERANCE and current_buyer_deficit < -TGA_FLOOR_TOLERANCE):
            continue
        seller_bonds_mask = tradeable_portfolio_indexed['HolderType'] == seller

        def check_cat(row):
            return get_security_category_for_prefs(row['SecurityType'], row['OriginalMaturityYears'], issuance_profile) == category
        if category in ['bills', 'notes', 'bonds']:
            seller_bonds_mask &= tradeable_portfolio_indexed.apply(check_cat, axis=1)
        elif category == 'tips':
            seller_bonds_mask &= tradeable_portfolio_indexed['SecurityType'] == 'TIPS'
        elif category == 'frn':
            seller_bonds_mask &= tradeable_portfolio_indexed['SecurityType'] == 'FRN'
        else:
            continue
        candidate_bonds_priced = tradeable_portfolio_indexed[seller_bonds_mask].sort_values(['DirtyValue', 'TimeToMaturity'], ascending=[False, False])
        if candidate_bonds_priced.empty:
            continue
        bond_to_trade_priced = candidate_bonds_priced.iloc[0]
        bond_id_to_trade = bond_to_trade_priced['BondID']
        dirty_price_ratio = bond_to_trade_priced.get('DirtyPriceRatio', 1.0)
        if pd.isna(dirty_price_ratio) or dirty_price_ratio < TGA_FLOOR_TOLERANCE:
            continue
        original_tranche_mask = (modified_portfolio['BondID'] == bond_id_to_trade) & (modified_portfolio['HolderType'] == seller) & (modified_portfolio['Status'] == 'Active')
        original_indices = modified_portfolio[original_tranche_mask].index
        if original_indices.empty:
            continue
        original_tranche_idx = original_indices[0]
        seller_private_route = _private_subbucket(modified_portfolio.loc[original_tranche_idx])
        seller_tranche_face_value = modified_portfolio.loc[original_tranche_idx, 'FaceValue']
        if seller_tranche_face_value < TGA_FLOOR_TOLERANCE:
            continue
        seller_frn_accrued_before_trade = 0.0
        if modified_portfolio.loc[original_tranche_idx, 'SecurityType'] == 'FRN':
            seller_frn_accrued_before_trade = modified_portfolio.loc[original_tranche_idx, 'AccruedInterest_FRN']
            seller_frn_accrued_before_trade = 0.0 if pd.isna(seller_frn_accrued_before_trade) else float(seller_frn_accrued_before_trade)
        value_to_trade = min(current_seller_surplus, abs(current_buyer_deficit), bond_to_trade_priced['DirtyValue'])
        if value_to_trade < TGA_FLOOR_TOLERANCE:
            continue
        face_value_to_trade = min(value_to_trade / dirty_price_ratio, seller_tranche_face_value)
        if face_value_to_trade < TGA_FLOOR_TOLERANCE:
            continue
        actual_dirty_value_traded = face_value_to_trade * dirty_price_ratio
        if actual_dirty_value_traded < TGA_FLOOR_TOLERANCE:
            continue
        frn_accrued_to_transfer = 0.0
        if modified_portfolio.loc[original_tranche_idx, 'SecurityType'] == 'FRN' and seller_tranche_face_value > TGA_FLOOR_TOLERANCE:
            frn_accrued_to_transfer = seller_frn_accrued_before_trade * (face_value_to_trade / seller_tranche_face_value)
        _proportional_fields = ['OriginalPrincipal', 'AdjustedPrincipal', 'IssueProceeds']
        if 'IssueAmortizationPerDay' in modified_portfolio:
            _proportional_fields.append('IssueAmortizationPerDay')
        _seller_orig_vals = {}
        for _fld in _proportional_fields:
            _v = modified_portfolio.loc[original_tranche_idx, _fld]
            _seller_orig_vals[_fld] = 0.0 if pd.isna(_v) else float(_v)
        buyer_tranche_mask = (modified_portfolio['BondID'] == bond_id_to_trade) & (modified_portfolio['HolderType'] == buyer) & (modified_portfolio['Status'] == 'Active')
        existing_buyer_tranche = modified_portfolio[buyer_tranche_mask]
        buyer_private_route = PRIVATE_SUBBUCKET_DOMESTIC_NONBANK
        if buyer == 'Private' and not existing_buyer_tranche.empty:
            buyer_private_route = _private_subbucket(existing_buyer_tranche.iloc[0])
        if buyer_private_route == PRIVATE_SUBBUCKET_MMF and not mmf_may_acquire(
            bond_to_trade_priced['SecurityType'], bond_to_trade_priced['MaturityDate'], current_date
        ):
            continue
        _transfer_ratio = face_value_to_trade / seller_tranche_face_value
        try:
            modified_portfolio.loc[original_tranche_idx, 'FaceValue'] -= face_value_to_trade
            new_seller_fv = modified_portfolio.loc[original_tranche_idx, 'FaceValue']
            if modified_portfolio.loc[original_tranche_idx, 'SecurityType'] == 'FRN':
                modified_portfolio.loc[original_tranche_idx, 'AccruedInterest_FRN'] = max(0.0, seller_frn_accrued_before_trade - frn_accrued_to_transfer)
            for _fld in _proportional_fields:
                _orig = _seller_orig_vals[_fld]
                if _fld == 'IssueAmortizationPerDay' or abs(_orig) > TGA_FLOOR_TOLERANCE:
                    modified_portfolio.loc[original_tranche_idx, _fld] = _orig * (1.0 - _transfer_ratio)
            if not existing_buyer_tranche.empty:
                buyer_idx = existing_buyer_tranche.index[0]
                modified_portfolio.loc[buyer_idx, 'FaceValue'] += face_value_to_trade
                if buyer == 'Private':
                    modified_portfolio.loc[buyer_idx, 'HolderSubBucket'] = buyer_private_route
                if modified_portfolio.loc[buyer_idx, 'SecurityType'] == 'FRN':
                    current_buyer_accrued = modified_portfolio.loc[buyer_idx, 'AccruedInterest_FRN']
                    current_buyer_accrued = 0.0 if pd.isna(current_buyer_accrued) else float(current_buyer_accrued)
                    modified_portfolio.loc[buyer_idx, 'AccruedInterest_FRN'] = current_buyer_accrued + frn_accrued_to_transfer
                    if pd.isna(modified_portfolio.loc[buyer_idx, 'LastAccrualDate']):
                        modified_portfolio.loc[buyer_idx, 'LastAccrualDate'] = modified_portfolio.loc[original_tranche_idx, 'LastAccrualDate']
                for _fld in _proportional_fields:
                    _orig = _seller_orig_vals[_fld]
                    if _fld == 'IssueAmortizationPerDay' or abs(_orig) > TGA_FLOOR_TOLERANCE:
                        _cur = modified_portfolio.loc[buyer_idx, _fld]
                        _cur = 0.0 if pd.isna(_cur) else float(_cur)
                        modified_portfolio.loc[buyer_idx, _fld] = _cur + _orig * _transfer_ratio
            else:
                new_buyer_tranche_dict = modified_portfolio.loc[original_tranche_idx].to_dict()
                new_buyer_tranche_dict['HolderType'] = buyer
                new_buyer_tranche_dict['HolderSubBucket'] = buyer_private_route if buyer == 'Private' else ''
                new_buyer_tranche_dict['FaceValue'] = face_value_to_trade
                new_buyer_tranche_dict['Status'] = 'Active'
                if new_buyer_tranche_dict['SecurityType'] == 'FRN':
                    new_buyer_tranche_dict['AccruedInterest_FRN'] = frn_accrued_to_transfer
                    new_buyer_tranche_dict['LastAccrualDate'] = modified_portfolio.loc[original_tranche_idx, 'LastAccrualDate']
                for _fld in _proportional_fields:
                    new_buyer_tranche_dict[_fld] = _seller_orig_vals[_fld] * _transfer_ratio
                for col in ['TimeToMaturity', 'DiscountYield', 'CleanPrice', 'AccruedInterest', 'DirtyValue', 'DirtyPriceRatio']:
                    new_buyer_tranche_dict[col] = np.nan
                new_row_df = pd.DataFrame([new_buyer_tranche_dict], columns=BOND_PORTFOLIO_COLS)
                new_row_df = new_row_df.astype(PORTFOLIO_DTYPES, errors='ignore')
                modified_portfolio = pd.concat([modified_portfolio, new_row_df], ignore_index=True)
            trade_count += 1
            if buyer_private_route == PRIVATE_SUBBUCKET_MMF and record_mmf_acquisition is not None:
                record_mmf_acquisition(current_date, bond_to_trade_priced['SecurityType'], bond_to_trade_priced['MaturityDate'])
            buyer_is_gov = buyer in INTRAGOV_HOLDERS
            seller_is_gov = seller in INTRAGOV_HOLDERS
            if buyer_is_gov and seller_is_gov:
                net_tga_drain_outflow += actual_dirty_value_traded
                net_tga_change_inflow += actual_dirty_value_traded
            elif buyer_is_gov:
                net_tga_drain_outflow += actual_dirty_value_traded
                if seller == 'Banks':
                    net_reserve_change += actual_dirty_value_traded
                elif seller == 'Private':
                    net_deposit_change += actual_dirty_value_traded
                    net_deposit_change_by_private_route[seller_private_route] += actual_dirty_value_traded
                    net_reserve_change += actual_dirty_value_traded
                elif seller == 'Foreign':
                    net_reserve_change += actual_dirty_value_traded
                elif seller == 'CB':
                    pass
            elif seller_is_gov:
                net_tga_change_inflow += actual_dirty_value_traded
                if buyer == 'Banks':
                    net_reserve_change -= actual_dirty_value_traded
                elif buyer == 'Private':
                    net_deposit_change -= actual_dirty_value_traded
                    net_deposit_change_by_private_route[buyer_private_route] -= actual_dirty_value_traded
                    net_reserve_change -= actual_dirty_value_traded
                elif buyer == 'Foreign':
                    net_reserve_change -= actual_dirty_value_traded
                elif buyer == 'CB':
                    pass
            elif buyer == 'Private' and seller == 'Banks':
                net_deposit_change -= actual_dirty_value_traded
                net_deposit_change_by_private_route[buyer_private_route] -= actual_dirty_value_traded
            elif buyer == 'Banks' and seller == 'Private':
                net_deposit_change += actual_dirty_value_traded
                net_deposit_change_by_private_route[seller_private_route] += actual_dirty_value_traded
            elif buyer == 'CB' and seller == 'Banks':
                net_reserve_change += actual_dirty_value_traded
            elif buyer == 'CB' and seller == 'Private':
                net_reserve_change += actual_dirty_value_traded
                net_deposit_change += actual_dirty_value_traded
                net_deposit_change_by_private_route[seller_private_route] += actual_dirty_value_traded
            elif buyer == 'Banks' and seller == 'CB':
                net_reserve_change -= actual_dirty_value_traded
            elif buyer == 'Private' and seller == 'CB':
                net_reserve_change -= actual_dirty_value_traded
                net_deposit_change -= actual_dirty_value_traded
                net_deposit_change_by_private_route[buyer_private_route] -= actual_dirty_value_traded
            elif buyer == 'Foreign' and seller == 'Banks':
                pass
            elif buyer == 'Banks' and seller == 'Foreign':
                pass
            elif buyer == 'Foreign' and seller == 'Private':
                net_deposit_change += actual_dirty_value_traded
                net_deposit_change_by_private_route[seller_private_route] += actual_dirty_value_traded
            elif buyer == 'Private' and seller == 'Foreign':
                net_deposit_change -= actual_dirty_value_traded
                net_deposit_change_by_private_route[buyer_private_route] -= actual_dirty_value_traded
            elif buyer == 'Foreign' and seller == 'CB':
                net_reserve_change -= actual_dirty_value_traded
            elif buyer == 'CB' and seller == 'Foreign':
                net_reserve_change += actual_dirty_value_traded
            if trc_ledger is not None:
                trc_ledger.record_trade(
                    'SecondaryTrades',
                    buyer=buyer,
                    buyer_private_route=buyer_private_route if buyer == 'Private' else None,
                    seller=seller,
                    seller_private_route=seller_private_route if seller == 'Private' else None,
                    amount=actual_dirty_value_traded,
                )
            imbalance_values[seller][category] -= actual_dirty_value_traded
            imbalance_values[buyer][category] += actual_dirty_value_traded
            tradeable_idx = bond_to_trade_priced.name
            if tradeable_idx in tradeable_portfolio_indexed.index:
                tradeable_portfolio_indexed.loc[tradeable_idx, 'FaceValue'] = new_seller_fv
                tradeable_portfolio_indexed.loc[tradeable_idx, 'DirtyValue'] = new_seller_fv * dirty_price_ratio
                if new_seller_fv < TGA_FLOOR_TOLERANCE:
                    tradeable_portfolio_indexed = tradeable_portfolio_indexed.drop(index=tradeable_idx)
        except KeyError:
            continue
        except Exception as e:
            print(f'ERROR [{scenario_name}@{current_date.date()}]: Unexpected error during preference trade execution: {e}')
            traceback.print_exc()
            continue
    final_portfolio = modified_portfolio[modified_portfolio['FaceValue'] > TGA_FLOOR_TOLERANCE].reset_index(drop=True)
    monetary_impact = {
        'reserve_change': net_reserve_change,
        'deposit_change': net_deposit_change,
        'tga_change': net_tga_change_inflow,
        'tga_drain': net_tga_drain_outflow,
        'deposit_change_private_deposit_funded': net_deposit_change_by_private_route[PRIVATE_SUBBUCKET_DOMESTIC_NONBANK],
        'deposit_change_private_mmf': net_deposit_change_by_private_route[PRIVATE_SUBBUCKET_MMF],
    }
    try:
        final_portfolio = final_portfolio.astype(PORTFOLIO_DTYPES, errors='ignore')
    except Exception:
        pass
    return (final_portfolio, monetary_impact)


__all__ = [
    'calculate_portfolio_value_and_composition',
    'execute_preference_trades',
]
