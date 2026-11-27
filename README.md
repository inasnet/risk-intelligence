# Risk Intelligence

Run with `streamlit run app.py` after installing `requirements.txt`.

## Methods

Criterion weights: AHP, BWM, Entropy, CRITIC.
Risk ranking: WSM, WPM, WASPAS, TOPSIS, VIKOR, MAUT,
Fuzzy TOPSIS, Intuitionistic Fuzzy TOPSIS.
All inputs measure intervention priority: a higher score means a more urgent risk.
Numeric scores use the existing 1-9 scale. MAUT uses fixed utility `(score - 1) / 8`.
VIKOR uses ascending Q, displays S and R, and identifies the compromise set.
Its course stability check requires the first alternative to minimize both S and R.
Constant criteria contribute zero gap; tied scores receive the same rank.

## Fuzzy evaluations (one expert)

1. Save all numeric evaluations in Risk Assessment.
2. Open the two Fuzzy evaluations panels, review the initial values and save each panel.
3. Calculate criterion weights, then choose a ranking method or open Comparison.

Triangular inputs are editable lower/likely/upper triplets on 1-9.
Initial values use score +/- 1, clipped to 1-9; these are assumptions, not measured uncertainty.
Chen TOPSIS uses column upper-bound normalization, weights (w,w,w), vertex distances,
and fixed ideals (1,1,1) and (0,0,0).
Intuitionistic inputs are editable (mu,nu) pairs, with mu+nu <= 1.
Initial values use mu=0.9*(score-1)/8, nu=0.9*(1-(score-1)/8), hence 10% hesitation.
Crisp weights are embedded as (w,1-w) and combined using the intuitionistic product.
Ideals use maximum membership/minimum non-membership; distances include hesitation.
These are single-expert versions, reusing the existing criterion weights.
Changing saved numeric evaluations clears weights and fuzzy evaluations to avoid stale results.
Changing fuzzy evaluations does not change numeric scores or criterion weights.

## Checks

Run `python -m unittest discover -s tests -v`.
