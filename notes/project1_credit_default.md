# Project 1 · Credit default with four from-scratch models (Day 7)

[← Day 6 · Gaussian Naive Bayes](04_naive_bayes.md) · [Overview](../README.md) · **Next: [K-means and k-means++ →](05_kmeans.md)**

Week 1 built four classifiers. Today they meet real, messy data. The question is a bank's question: which borrowers will fall 90 days behind on a payment in the next two years?

The short answer: once the data is cleaned, the four models rank borrowers almost equally well. They differ in their probabilities and in what a 0.5 threshold does. Cleaning the data moved ROC-AUC far more than choosing the model.

**On this page:** [Data](#1-the-data) · [Problems in the data](#2-problems-in-the-data) · [Cleaning](#3-cleaning) · [Models](#4-the-four-models) · [Results](#5-results) · [Findings](#6-what-the-results-say) · [Checks](#7-checks-against-scikit-learn) · [Drills](#8-drills-against-the-clock) · [Interview Q&A](#9-interview-qa) · [Resources](#10-resources)

![Project 1 overview](figures/credit_default/01_overview.png)

> Code: [`projects/credit_default.py`](../projects/credit_default.py) · Run: `python projects/credit_default.py path/to/cs-training.csv` · Figure script: [`posts/make_day07_image.py`](../posts/make_day07_image.py)

---

## 1. The data

Kaggle's [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit/data) (2011). Use `cs-training.csv`. It is not in this repo. Download it from Kaggle.

- 150,000 borrowers and 10 features.
- Label `SeriousDlqin2yrs`: 1 if the borrower was 90+ days late within two years.
- 6.7% of borrowers default. So "nobody defaults" is already 93.3% accurate.

| Feature | Meaning |
|---|---|
| `RevolvingUtilizationOfUnsecuredLines` | credit-card balance ÷ credit limit |
| `age` | years |
| `NumberOfTime30-59DaysPastDueNotWorse` | times 30–59 days late |
| `NumberOfTime60-89DaysPastDueNotWorse` | times 60–89 days late |
| `NumberOfTimes90DaysLate` | times 90+ days late |
| `DebtRatio` | monthly debt payments ÷ monthly income |
| `MonthlyIncome` | dollars |
| `NumberOfOpenCreditLinesAndLoans` | open loans and cards |
| `NumberRealEstateLoansOrLines` | mortgages and home-equity lines |
| `NumberOfDependents` | family members, not counting the borrower |

**Split.** 60 / 20 / 20 into train, validation and test, stratified on the label, `random_state=0`. That is 90,000 / 30,000 / 30,000 rows. Every model choice uses the validation rows. The test rows are used once, at the end.

## 2. Problems in the data

Look before you model. `df.describe()` shows most of these.

| What you see | How many rows | What it really is |
|---|---|---|
| late-payment counts of 96 or 98 | 269 | codes, not counts. All three late columns have them at once. **54.6% of these borrowers default.** |
| `MonthlyIncome` missing | 29,731 (19.8%) | missing. In these rows `DebtRatio` is not a ratio. Its median is 1,159, against 0.30 when income is known. |
| utilization above 2 | 371 | probably errors. Between 1 and 2, 40% default. Above 10, only 7% do. |
| `age` = 0 | 1 | an error |
| `NumberOfDependents` missing | 3,924 (2.6%) | missing |
| very long right tails | most columns | `DebtRatio` reaches 329,664; income reaches 3 million |

Two lessons hide in this table.

1. **A strange value can carry signal.** Setting the 96/98 codes to the median would hide a group that defaults at 8 times the base rate.
2. **One missing column can break another.** Missing income silently changes what `DebtRatio` means.

## 3. Cleaning

One rule for all the broken values: **make it missing, add a flag, fill with the training median.** The flag keeps the signal. The median keeps the column usable.

```python
def clean(d, fill=None):
    d = d.copy()
    code = (d[LATE] >= 96).any(axis=1)                 # 96 / 98 are codes, not counts
    d.loc[code, LATE] = 0
    inc_na = d.MonthlyIncome.isna()
    d.loc[inc_na, "DebtRatio"] = np.nan                # without income, "DebtRatio" is debt in dollars
    util_bad = d.RevolvingUtilizationOfUnsecuredLines > 2
    d.loc[util_bad, "RevolvingUtilizationOfUnsecuredLines"] = np.nan
    d.loc[d.age == 0, "age"] = np.nan
    d["NumberOfDependents"] = d.NumberOfDependents.fillna(0)
    d[LOGGED] = np.log1p(d[LOGGED])
    if fill is not None:
        d = d.fillna(fill)
    d["late_code"] = code.astype(float)
    d["income_missing"] = inc_na.astype(float)
    d["util_over_2"] = util_bad.astype(float)
    return d
```

Then:

- `log1p` on income, debt ratio and the count columns, to tame the long tails.
- Fill values and the scaling mean and standard deviation come from the **training rows only**. Computing them on all rows leaks test information.
- Standardise all 13 columns. kNN needs this (Day 5). Logistic regression converges better with it.

## 4. The four models

All four are in [`projects/credit_default.py`](../projects/credit_default.py), in NumPy. They are short versions of the Day 1, 3, 5 and 6 guides.

| Model | Fit | Output used as the score |
|---|---|---|
| Linear regression on 0/1 | least squares, `np.linalg.lstsq` | $w^\top x$. Not a probability. |
| Logistic regression | Newton's method, L2 penalty $\lambda = 10^{-4}$ | $\sigma(w^\top x)$ |
| kNN | none. Stores 30,000 random training rows | share of defaults among the $k = 501$ nearest |
| Gaussian naive Bayes | one mean and variance per feature per class | posterior $P(\text{default} \mid x)$ |

**Logistic regression with Newton's method.** Day 3 used gradient descent. With 14 weights, Newton is faster and needs no learning rate. The Hessian is $\frac{1}{n} A^\top \operatorname{diag}(p(1-p)) A + \lambda I$. It converges in about 8 steps.

```python
def fit_logistic(X, y, lam=1e-4, iters=25):
    A = add1(X); n, d = A.shape; w = np.zeros(d)
    R = lam * np.diag(np.r_[0, np.ones(d - 1)])          # the intercept is not penalised
    for _ in range(iters):
        p = sigmoid(A @ w)
        g = A.T @ (p - y) / n + R @ w
        H = (A * (p * (1 - p))[:, None]).T @ A / n + R
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w
```

**kNN at this size.** 30,000 test rows × 90,000 training rows is 2.7 billion distances. So the code works in chunks of 2,000 test rows, and drops $\lVert a \rVert^2$, which does not change the ranking. Two choices, both made on the validation rows:

| $k$ | 5 | 25 | 101 | 301 | **501** | 1001 |
|---|---|---|---|---|---|---|
| validation ROC-AUC | 0.739 | 0.818 | 0.850 | 0.858 | **0.860** | 0.860 |
| validation PR-AUC | 0.253 | 0.358 | 0.400 | 0.408 | **0.410** | 0.409 |

Small $k$ is far too noisy here. With a 6.7% base rate, 5 neighbours usually hold 0 or 1 defaults. Using all 90,000 rows instead of 30,000 (at $k = 301$) took about 3 times as long and changed test ROC-AUC from 0.857 to 0.859.

## 5. Results

Test set, 30,000 borrowers, 2,005 defaults.

| Model | ROC-AUC | PR-AUC | Brier | Log-loss | Accuracy at 0.5 | Defaults caught at 0.5 | Defaults in the riskiest 10% |
|---|---|---|---|---|---|---|---|
| "nobody defaults" | 0.500 | 0.067 | – | – | 93.3% | 0% | – |
| linear | 0.859 | 0.390 | 0.050 | 0.189 | 93.7% | 14.7% | 54.0% |
| logistic | 0.856 | 0.387 | 0.050 | 0.184 | 93.6% | 18.4% | 53.8% |
| kNN ($k = 501$) | 0.859 | 0.383 | 0.051 | 0.183 | 93.5% | 4.0% | 53.5% |
| naive Bayes | 0.850 | 0.348 | 0.086 | 0.631 | 90.6% | 48.9% | 51.2% |

Linear-regression scores are clipped to [0, 1] for the Brier score and to [10⁻⁶, 1 − 10⁻⁶] for log-loss. 18.5% of its test scores are below 0.

**Bootstrap check.** 1,000 resamples of the test set. The 95% interval for each model's ROC-AUC minus logistic's:

| Model | AUC − logistic AUC, 95% interval |
|---|---|
| linear | −0.0001 to 0.0047 |
| kNN | −0.0008 to 0.0064 |
| naive Bayes | −0.0104 to −0.0016 |

So linear, logistic and kNN cannot be told apart on this test set. Naive Bayes is a little worse at ranking.

```python
rng = np.random.default_rng(1); diffs = {m: [] for m in P}
for _ in range(1000):
    i = rng.integers(0, len(yte), len(yte))
    base = roc_auc_score(yte[i], P["logistic"][i])
    for m, p in P.items():
        diffs[m].append(roc_auc_score(yte[i], p[i]) - base)
print({m: np.percentile(d, [2.5, 97.5]).round(4) for m, d in diffs.items()})
```

## 6. What the results say

**1. Accuracy is the wrong number here.** Every model beats "nobody defaults" by less than half a point. Naive Bayes is *less* accurate than that baseline, yet it catches the most defaults. With 6.7% positives, report PR-AUC, recall at a fixed review budget, or a cost.

**2. Cleaning mattered more than the model.** The same logistic regression on the raw columns (median fill and scaling only) scores ROC-AUC 0.707. After cleaning it scores 0.856. The gap between models is at most 0.009.

**3. The models agree on the order, not on the odds.** Panel 3 groups borrowers into ten equal groups by predicted risk.
- Logistic regression is close to the diagonal. Its riskiest 10% are predicted at 34.9% and default at 35.9%. Its loss function rewards honest probabilities.
- Naive Bayes predicts 90.2% for its riskiest 10%. They default at 34.2%. Day 6 showed why: correlated features are counted as separate evidence. Here the three late-payment columns are correlated (0.2 to 0.3).
- Linear regression ranks well but gives scores below 0 for 18.5% of borrowers.

**4. The threshold is a business decision, not 0.5.** For logistic regression:

| Threshold | Borrowers flagged | Defaults caught | Precision |
|---|---|---|---|
| 0.5 | 2.2% | 18.4% | 56.6% |
| 0.3 | 4.4% | 32.3% | 49.1% |
| 0.2 | 6.9% | 43.6% | 42.3% |
| 0.1 | 15.2% | 63.4% | 27.8% |
| 0.067 (base rate) | 24.1% | 75.1% | 20.8% |

Pick the row that fits the cost of a missed default and the cost of a review. In a real project, choose it on the validation rows, then report it once on test.

**5. What drives the logistic model.** Standardised weights, largest first: utilization 0.66, times 30–59 days late 0.34, times 90+ days late 0.32, age −0.26, times 60–89 days late 0.19, the 96/98 flag 0.12. Income and debt ratio are near 0 once the late-payment history is known.

## 7. Checks against scikit-learn

Same features, same test rows.

| Model | scikit-learn class | Largest difference in test predictions |
|---|---|---|
| linear | `LinearRegression()` | about 7e-15 |
| logistic | `LogisticRegression(C=1/(1e-4·n), tol=1e-10)` | about 1e-7 (the solver's tolerance) |
| naive Bayes | `GaussianNB()` | about 7e-15 |
| kNN | `KNeighborsClassifier(501, algorithm="brute")` | equal on 29,990 of 30,000 rows; the rest by 1/501 |

For kNN, 10 rows differ by one neighbour out of 501, when several training rows tie at the $k$-th distance. That is a tie-breaking choice, not a bug.

The logistic check needs one conversion. scikit-learn minimises $\tfrac{1}{2}\lVert w\rVert^2 + C \sum_i \ell_i$. This code minimises $\tfrac{1}{n}\sum_i \ell_i + \tfrac{\lambda}{2}\lVert w\rVert^2$. Multiply the second by $n/\lambda$ and they match when $C = 1/(\lambda n)$.

## 8. Drills against the clock

The Week 1 plan ends with two timed re-drills. Pick two you found hardest, set a 25-minute timer, and write them without notes:

```bash
python drill.py start logistic_regression
python drill.py start knn
```

When the timer stops, test your version:

```bash
python drill.py check logistic_regression
python drill.py check knn
```

## 9. Interview Q&A

**Q1. A model is 93.6% accurate at predicting default. Is it good?**
Not by itself. Predicting "nobody defaults" gives 93.3%. Ask for recall, precision, PR-AUC and the base rate.

**Q2. Why use PR-AUC as well as ROC-AUC here?**
ROC-AUC uses the false positive rate, which stays small when negatives are 93% of the data. PR-AUC shows how many flagged borrowers really default. A random model scores 0.067 on PR-AUC but 0.5 on ROC-AUC.

**Q3. Income is missing for 20% of borrowers. What do you do?**
Check whether missingness relates to the label. Here those borrowers default less (5.6% vs 7.0%). Fill with the training median and add a missing flag. Also check columns built from income: `DebtRatio` is not a ratio in those rows.

**Q4. Some late-payment counts are 98. Drop those rows?**
No. They are codes, and those borrowers default at 54.6%. Keep the rows, replace the code, and add a flag.

**Q5. Why compute the fill values and scaling only on training rows?**
Otherwise test information leaks into training. The test score then looks better than it will be on new data.

**Q6. Linear regression got the best ROC-AUC. Why not use it?**
The difference from logistic regression is within noise. Its scores are not probabilities; 18.5% are negative. A lender needs probabilities to price loans and set limits.

**Q7. Naive Bayes catches 49% of defaults at 0.5, logistic only 18%. Is naive Bayes better?**
No. At 0.5 it simply flags far more people, because its probabilities are too high. Compare models at the same number flagged, or by ROC-AUC and PR-AUC. There it is slightly worse.

**Q8. How do you choose the threshold?**
From costs. If a missed default costs $c_{FN}$ and a review costs $c_{FP}$, flag when $p > c_{FP} / (c_{FP} + c_{FN})$. This needs calibrated probabilities. Without costs, fix a review budget, such as the riskiest 10%.

**Q9. Why did kNN need $k$ in the hundreds?**
Its output is a share of neighbours. With a 6.7% base rate, small $k$ gives very noisy shares, mostly 0. Large $k$ averages over enough defaults to estimate a rate.

**Q10. How would you make kNN practical at a million rows?**
Use a subsample, as here, or a tree or approximate nearest-neighbour index. Or replace it with a model that predicts without the training rows, such as gradient boosting (Day 13).

**Q11. How would you check that the result is stable?**
Bootstrap the test set for confidence intervals, as above. Repeat with other random splits. For a lending model, also test on a later time period.

## 10. Resources

| Resource | Section | Why |
|---|---|---|
| Kaggle, [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) | data page | the data and the column definitions |
| *An Introduction to Statistical Learning*, [statlearning.com](https://www.statlearning.com/) (free) | Ch. 4 | logistic regression, LDA, naive Bayes and kNN on the `Default` data |
| Saito & Rehmsmeier (2015), *The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets*, PLOS ONE | main result | why PR curves matter at 6.7% positives |
| Niculescu-Mizil & Caruana (2005), *Predicting good probabilities with supervised learning*, ICML | results | which models are calibrated, and why naive Bayes is not |
| scikit-learn user guide: [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html) | reliability diagrams | panel 3, in library form |

---

### What's next

**[K-means and k-means++ →](05_kmeans.md)** (Day 8) Week 2 starts with the first unsupervised algorithm.
