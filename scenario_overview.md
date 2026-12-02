# Simulation Scenarios: Overview and Design

This document describes the scenarios configured in `tdc_config.yaml` and the modeling assumptions driving their results. TDC means Treasury Deposit Component; DU is the deposit perimeter of domestic nonbank holders.

Yield curves are scenario inputs. A holder-preference shift changes rates only when the scenario also changes the curve.

## Treasury Market Scenarios (3 scenarios)

### 1. Baseline
- **Definition**: Configured reference assumptions for Treasury issuance and market demand.
- **Yield Curve**: Standard upward-sloping (`yield_curve_default`).
- **Holder Mix**: Configured reference allocation (`sector_preferences_default`).
- **Issuance Mix**: Default profile — 20% bills, 60% notes, 20% bonds (`default_issuance_profile`).
- **Purpose**: Benchmark for comparison.

### 2. BanksBuyFromPriv_25bpsLowerRates
- **Mechanism**: Banks absorb a larger share of new issuance (especially bills and notes), combined with a parallel yield curve shift down by ~25bps.
- **Why Outlays Fall**: Lower rates reduce coupon costs on new issuance. The exogenous rate reduction is applied directly via `yield_curve_lower`.
- **Why Deposits Rise**: When banks absorb more Treasury issuance, they avoid the direct DU deposit drain that occurs when domestic nonbanks (`Private`) buy the same issuance. The holder shift from `Private` to `Banks` therefore raises TDC relative to the nonbank-funded case, even without treating primary bank purchases as literal deposit creation.

### 3. MaturityShift_MoreNotes
- **Mechanism**: A combined change — the Treasury shifts issuance toward 2–10y notes (away from long bonds), and banks are assumed to have a stronger preference for notes.
- **Why Outlays Fall**: In the upward-sloping yield curve, 5y notes carry lower coupons than 30y bonds. Shifting issuance to the belly of the curve reduces interest cost.
- **Why Deposits Rise**: The holder preference shift (`sector_preferences_banks_pref_notes`) tilts auction absorption toward banks in the note bucket.
- **Note**: This scenario bundles two mechanisms. The isolation scenarios below decompose them.

## One-Factor Isolation Scenarios (5 scenarios)

These scenarios change exactly one mechanism at a time relative to `Factorial_Baseline`, enabling ceteris paribus attribution. This is a one-factor-at-a-time (OFAT) design. Because holder preferences operate over maturity buckets, issuance-mix and holder changes can interact, and a combined effect can differ from the sum of the isolated effects.

### Factorial_Baseline
- Identical overrides to the main Baseline. Serves as the control for all isolation comparisons.

### Factorial_IssuanceOnly
- Changes only `treasury_issuance_profile` (to `policy_issuance_more_notes_fewer_bonds`).
- Isolates the pure effect of shifting the issuance maturity mix.

### Factorial_HolderOnly
- Changes only `sector_preferences` (to `sector_preferences_banks_buy_more`).
- Isolates the effect of banks absorbing a larger share of all maturities.

### Factorial_RateOnly
- Changes only `yield_curve` (to `yield_curve_lower`, ~25bps parallel down-shift).
- Isolates the pure effect of lower borrowing costs.

### Factorial_HolderOnly_NotesPref
- Changes only `sector_preferences` (to `sector_preferences_banks_pref_notes`).
- Isolates the holder shock embedded in `MaturityShift_MoreNotes` (banks prefer notes).

## Decomposition Logic

The isolation scenarios allow the following attribution for the compound scenarios:

- `MaturityShift_MoreNotes` ≈ `Factorial_IssuanceOnly` + `Factorial_HolderOnly_NotesPref` (plus any interaction)
- `BanksBuyFromPriv_25bpsLowerRates` ≈ `Factorial_HolderOnly` + `Factorial_RateOnly` (plus any interaction)

## Model limits and input conventions

Interpret these configuration-runner comparisons under the following assumptions. The CBO runner has its own daily calendar and baseline-bound input contract, documented in [the downstream quick start](examples/cbo_downstream_quickstart.md).

1. **Financing cost accrues over the borrowing period.** Coupon interest accumulates between payment dates. Each issue or reopening amortizes its clean discount or premium in equal daily amounts from sale to maturity. This gives bills and cash-management bills a daily cost and requires only issue proceeds, contractual dates and accrued interest received. It approximates the interest method on longer securities. A buyer's accrued interest offsets the next coupon. FRNs earn the daily index plus spread, and TIPS earn their real coupon on indexed principal plus the change in principal, including the redemption floor. Nonmarketable interest accrues each day at that day's crediting rate, and a rate change does not restate interest already earned; capitalization on the credit date can still add or reverse a catch-up (item 5). A TIPS coupon awaiting payment after a closed due date keeps the due date's index. When the requested end falls between closes, the last close's cost accrues through the requested end. An opening book states clean issue proceeds, before the buyer's accrued interest; a carried opening state carries each lot's amortization. Secondary trades preserve Treasury's original financing cost across holders.

2. **Fixed-rate and TIPS coupon aggregation requires short steps.** The engine pays at most one fixed-rate or TIPS coupon per tranche per step. An interval containing multiple coupon dates can therefore undercount payments; weekly steps avoid that case for the semiannual schedule. Floating-rate notes accrue day by day and use a dated benchmark path when supplied. Coarse frequency settings remain guarded because other within-period ordering is approximate.

3. **The legacy initial portfolio is stylized.** The default `generated` portfolio uses hard-coded maturity menus, coupon ranges, and TIPS reference CPI values that are independent of the scenario's yield curve and issuance profile. `initial_portfolio.mode: config_derived` makes the starting stock consistent with the configured curve and issuance profile. `mode: file` loads a security-level book such as the one `src/ratewall_input_builder.py` builds from Treasury and Federal Reserve data.

4. **Secondary trading is single-pass per period.** When preference trading is enabled, the engine executes at most one bond trade per seller/buyer/category pair per period. Large imbalances take several periods to resolve. (Preference trading is disabled in the shipped configuration.)

5. **Nonmarketable interest uses declared credit dates.** Semiannual crediting checks June 30 and December 31 across every year spanned by a step; annual crediting uses December 31. Between credit dates, the liability accrues at the current rate under the crediting rule. A rate revision changes the estimated interest payable, and capitalization settles it at the actual credit-date rate.

6. **Loaded portfolio validation.** With `mode: file`, required fields must be complete and parseable. Unknown security and holder labels raise instead of being converted to defaults.
