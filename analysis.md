# Titanic Survival — Analysis

A 5-fold stratified CV accuracy of **0.8406** on a tuned Gradient Boosting classifier, built around feature engineering of the raw passenger manifest. This writeup focuses on process and interpretation rather than leaderboard score.

## 1. What the data told us

The train set has 891 passengers, 342 survived (38.4%). Three columns have missingness: Cabin (77%), Age (20%), Embarked (2 rows).

**The dominant survival pattern is Sex × Pclass:**

| Sex × Pclass | Survival rate |
|---|---|
| Female × 1st | 96.8% |
| Female × 2nd | 92.1% |
| Female × 3rd | **50.0%** |
| Male × 1st | 36.9% |
| Male × 2nd | 15.7% |
| Male × 3rd | 13.5% |

"Women and children first" held strongly for 1st/2nd class women (~95% survival) but **broke down for 3rd-class women** — they had a coin-flip chance of survival. This single interaction is the hardest part of the problem for any model.

**Missingness is not random:** Age is missing 27.7% of the time in 3rd class but only 6% in 2nd. Cabin missingness is also class-correlated, and `HasCabin` independently predicts survival even *within* each Pclass (e.g., 81% survival for 2nd-class passengers with a cabin recorded vs 44% without). Both missingness flags become features in their own right.

**Age effect is nonlinear:** clear "kids under ~10 had higher survival" pattern (60–70% survival rate), then roughly flat through middle age, slight dip for seniors. Argues for either age binning or letting a tree model find the splits.

## 2. Engineered features and why each one matters

All implemented in `preprocess.py` using a fit/transform pattern (lookups fit on train only, applied to both).

| Feature | Rationale |
|---|---|
| **Title** (Mr/Mrs/Miss/Master/Rare) | Extracted from Name. Captures gender + marital status + child-vs-adult-male in one variable. Title ends up *more* important than raw Sex in the model (survival rate: Mrs 79%, Miss 70%, Master 57%, Rare 35%, Mr 16%). |
| **FamilySize** = SibSp + Parch + 1 | Non-monotonic with survival: alone → 30%, small (2-4) → 55-72%, large (5+) → 14-33%. Small families could coordinate; large ones couldn't. |
| **IsAlone** | Binary flag for FamilySize == 1. Mostly redundant with FamilySize for tree models but useful for linear models. |
| **HasCabin** | Binary flag for cabin presence. Carries independent signal beyond Pclass — likely a proxy for "passenger had enough records that they were tracked." |
| **Deck** | First letter of Cabin where present, "Unknown" otherwise. Mostly 1st-class only; modest signal. |
| **FarePerPerson** = Fare / FamilySize | Adjusts for the fact that family fares are summed in `Fare`. Tied with raw Fare in feature importance. |
| **AgeBin** (Child / Teen / YoungAdult / Middle / Senior) | Discretization to capture the nonlinear age effect, particularly the "kids first" advantage. |
| **AgeMissing** | Binary flag computed *before* imputation — Age-missing passengers have 29% survival vs 41% for Age-present, so the missingness pattern itself is signal. |
| **Age imputation** | Median by (Title, Pclass) rather than global median. A 1st-class "Mr" has median age 40; a 3rd-class "Mr" has median 26. A global median (28) would systematically mis-age the largest groups. |

## 3. Model comparison

5-fold stratified CV, sklearn defaults unless noted:

| Model | Mean CV Acc | Std |
|---|---|---|
| Logistic Regression | 0.8305 | 0.0121 |
| Random Forest (300 trees) | 0.8069 | 0.0240 |
| Gradient Boosting (default) | 0.8350 | 0.0124 |
| **Gradient Boosting (tuned)** | **0.8406** | 0.0205 |

Best hyperparameters via 27-cell grid: `n_estimators=100, learning_rate=0.1, max_depth=4`.

Two observations worth noting:

1. **Logistic Regression is within one std of tuned GB.** With the engineered features (especially Title, IsAlone, AgeBin), a linear model captures most of the signal. This is a useful sanity check — most of the gain came from feature engineering, not from model sophistication.

2. **Random Forest with defaults underperforms.** 300 unconstrained trees on 891 rows overfits; train accuracy 0.97, CV 0.81. The fix would be `max_depth` or `min_samples_leaf` constraints, but with GB already winning we didn't pursue it.

The grid-search table also shows all 27 configs train above 0.89 while CV sits in 0.81-0.84 — a ~10 pp gap that reflects irreducible noise in the data (passengers with identical features had different outcomes due to luck, lifeboat proximity, individual choices not in the feature set). We're close to the natural ceiling.

## 4. Where the model breaks down

Errors are concentrated in exactly the two cells where the underlying survival rate is closest to 50/50:

| Sex × Pclass | n | Errors | Error rate | Survival rate |
|---|---|---|---|---|
| Female × 3rd | 144 | 43 | **29.9%** | 50.0% |
| Male × 1st | 122 | 40 | **32.8%** | 36.9% |
| All other cells | 625 | 59 | 9.4% | — |

These two groups are 30% of passengers but 58% of all errors. The model has learned "female → survive" and "1st class → survive" as strong signals; in those two cells the signals contradict reality. False negatives (predicted died, actually survived) are dominated by adult men (60 of 81 are Mr-titled, mostly 1st class). False positives (predicted survived, actually died) are dominated by 3rd-class women (28 of 37 female FPs).

The classification report makes the asymmetry concrete:
- Died: precision 0.86, recall **0.89**
- Survived: precision 0.81, recall **0.76**

We miss about 1 in 4 actual survivors. No domain reason to prefer one error type, so we didn't tune the threshold.

## 5. Honest limitations

- **Single classifier, no ensembling.** Stacking GB + LogReg + RF likely adds 1-2 pp.
- **No ticket/family-survival features.** This is the biggest known gap. Survival within a ticket group is highly correlated (if a passenger's wife survived, they probably did too). A leave-one-out feature "fraction of others on this ticket who survived" is well-documented to add 2-3 pp on this dataset. We didn't implement it because it requires careful CV-fold-aware computation to avoid leakage.
- **`Rare` title bucket lumps Dr, Rev, Col, Major, Lady, etc.** with very different age profiles. With more data it'd be worth splitting "Rare-male" vs "Rare-female" or going by rank/honorific category.
- **Deck for 3rd-class is essentially missing** (only 12 of 491 3rd-class passengers have a cabin recorded). The Deck feature is doing nothing for the cell where we need it most.
- **CV variance is non-trivial** (~1.2-2.4 pp std). Single-seed CV can mislead — a more honest report would average across multiple seeds.
- **No external data used.** Public passenger manifests have lifeboat assignments, family relationships, occupation — all of which would be informative.

## 6. What we'd try with more time

In rough order of expected impact:

1. **Ticket-group and family-survival features.** Compute "% of other passengers on this ticket who survived" and "% of other family members (by last name) who survived" as leave-one-out features on train, mapped to test. Conservative estimate: +2 pp.
2. **Stacking.** Combine tuned GB, LogReg, and constrained RF with a logistic meta-learner on out-of-fold predictions. Likely +0.5-1 pp.
3. **More interaction features.** Explicit `Sex × Pclass`, `Title × Pclass`, `AgeBin × Sex` as categorical combinations — make the interactions easier for the model to find rather than rely on tree depth.
4. **Calibration + threshold analysis.** Run `CalibratedClassifierCV` and plot precision-recall curves. If there's a real cost asymmetry (e.g., for a hypothetical recommender system) the threshold should reflect it.
5. **Multi-seed CV for honest variance estimates** — repeat the CV with 5-10 different `random_state` values and report mean ± std.
6. **A small neural net with categorical embeddings** — would likely match GB but is harder to interpret. Useful mostly as a stacking ingredient.
7. **External data**: lifeboat assignments and last-known location on the ship from the public manifest would probably push accuracy into the high 80s, but at that point we're memorizing history rather than predicting from passenger characteristics — a different problem.

## 7. Files

| File | Purpose |
|---|---|
| `preprocess.py` | `fit_preprocessor(train)` + `preprocess(df, lookups)` — feature engineering and imputation |
| `predict.py` | End-to-end: load, preprocess, train tuned GB, write `submission.csv` |
| `eda.py` | Initial data exploration (shape, dtypes, missingness, survival breakdowns) |
| `missing_analysis.py` | Cabin-as-signal and Age-missingness analysis |
| `modeling.py` | 5-fold CV comparison of LogReg / RF / GB |
| `tune.py` | Grid search on GB and out-of-fold error analysis |
| `submission.csv` | Final predictions (418 rows) |
