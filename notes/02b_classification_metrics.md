# 2b · Classification metrics (Day 4)

[← Day 3 · Logistic regression](02_logistic_regression.md) · [Overview](../README.md) · **Next: [k-nearest neighbours →](03_knn.md)**

A classifier gives a score. A metric decides whether that score is good. Pick the wrong metric and a useless model looks excellent. This page builds every common metric from scratch and checks each one against scikit-learn.

**On this page:** [Intuition](#1-intuition) · [Confusion matrix](#2-the-confusion-matrix) · [Precision, recall, F1](#3-precision-recall-and-f1) · [Thresholds](#4-choosing-a-threshold) · [ROC-AUC](#5-roc-and-roc-auc) · [PR-AUC](#6-pr-curve-and-average-precision) · [Log-loss](#7-log-loss-and-calibration) · [Core Python code](#8-core-python-code) · [scikit-learn](#9-using-scikit-learn) · [Results](#10-results-on-real-data) · [Which metric when](#11-which-metric-when) · [Multi-class](#12-multi-class) · [Interview Q&A](#13-interview-qa) · [Resources](#14-resources-and-books)

![Classification metrics overview](figures/classification_metrics/01_overview.png)

> Setup for every number on this page: the same logistic regression method as Day 3, retrained on the breast-cancer data with **malignant = 1** (the class we want to catch). Stratified 75/25 split, `random_state=0`. Test set: 143 tumours, 53 malignant. Flipping the labels changes which rows the stratified split picks, so this is **not Day 3's test set**. That is why accuracy is 97.2% here and 96.5% there. Thresholds below are swept on the test set to illustrate the trade-off only. Figure script: [`posts/make_day04_image.py`](../posts/make_day04_image.py).

---

## 1. Intuition

Accuracy asks: how often is the model right? That sounds fine until the classes are unequal.

Suppose 2% of transactions are fraud. A model that always says "not fraud" is 98% accurate. It catches nothing. This is the **accuracy paradox**.

The fix is to count the two kinds of mistake separately:
- a **false positive**: a false alarm (a healthy patient flagged, a good customer blocked);
- a **false negative**: a miss (a cancer not found, a fraud let through).

They rarely cost the same. Good metrics show you each one.

## 2. The confusion matrix

At a threshold $t$, predict positive when $p \ge t$. Then every example falls in one cell:

| | predicted positive | predicted negative |
|---|---|---|
| **actually positive** | TP (true positive) | FN (false negative, a miss) |
| **actually negative** | FP (false positive, a false alarm) | TN (true negative) |

Our test set at $t = 0.5$ gives TP = 50, FN = 3, FP = 1, TN = 89 (panel 1).

> scikit-learn's `confusion_matrix(y, yhat)` orders rows and columns by label, so for 0/1 labels it prints `[[TN, FP], [FN, TP]]`. The negative class comes first. This trips people up.

## 3. Precision, recall and F1

$$\text{precision} = \frac{TP}{TP + FP} \qquad \text{recall} = \frac{TP}{TP + FN} \qquad F_1 = \frac{2PR}{P + R}$$

- **Precision**: of the cases I flagged, how many were real? It falls when false alarms rise.
- **Recall** (sensitivity, true positive rate): of the real cases, how many did I catch? It falls when misses rise.
- **Specificity**: $TN / (TN + FP)$, the recall of the negative class.
- **F1** is the harmonic mean of the two. It is high only when both are high. The harmonic mean punishes imbalance: P = 1.0 with R = 0.1 gives F1 = 0.18, not 0.55.
- **F-beta**: $F_\beta = (1+\beta^2)\frac{PR}{\beta^2 P + R}$. $\beta = 2$ weights recall more, for screening. $\beta = 0.5$ weights precision more.

On our test set: precision 0.980, recall 0.943, F1 0.962, accuracy 97.2%.

F1 ignores TN. That is a feature when negatives are plentiful and uninteresting. It is a flaw when they matter. **Matthews correlation coefficient (MCC)** uses all four cells and is a good single number for imbalanced data.

## 4. Choosing a threshold

0.5 is a default, not a law. Moving $t$ trades precision against recall (panel 2):

| threshold | TP | FP | FN | TN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| 0.1 | 52 | 11 | 1 | 79 | 0.825 | 0.981 | 0.897 |
| 0.2 | 51 | 6 | 2 | 84 | 0.895 | 0.962 | 0.927 |
| 0.3 | 50 | 4 | 3 | 86 | 0.926 | 0.943 | 0.935 |
| 0.5 | 50 | 1 | 3 | 89 | 0.980 | 0.943 | 0.962 |
| 0.7 | 48 | 0 | 5 | 90 | 1.000 | 0.906 | 0.950 |
| 0.9 | 47 | 0 | 6 | 90 | 1.000 | 0.887 | 0.940 |

For cancer screening, a miss is far worse than a false alarm. Dropping to $t = 0.1$ cuts misses from 3 to 1 at the price of 10 extra false alarms. That is often the right call.

Ways to choose $t$:
1. **Cost-based.** If a miss costs $c_{FN}$ and a false alarm costs $c_{FP}$, and the probabilities are calibrated, predict positive when $p \ge \frac{c_{FP}}{c_{FP} + c_{FN}}$.
2. **Constraint-based.** "Recall at least 95%", then take the highest precision that meets it.
3. **Maximise F1** (or F-beta) on a validation set.

Always choose the threshold on **validation data**, never on the test set. Otherwise the test score is optimistic.

## 5. ROC and ROC-AUC

The ROC curve plots the true positive rate (recall) against the false positive rate $FP / (FP + TN)$ as the threshold sweeps from high to low (panel 3).

- The diagonal is random guessing (AUC 0.5). The top-left corner is perfect (AUC 1).
- **ROC-AUC has a clean meaning:** the probability that a random positive gets a higher score than a random negative. It is the Mann–Whitney U statistic, scaled.
- So it measures **ranking**. It does not depend on any threshold. It also does not change if you apply any increasing function to the scores.
- Both axes are rates within one class, so ROC-AUC **does not change with prevalence**.

Our model: ROC-AUC = 0.995.

## 6. PR curve and average precision

The precision–recall curve plots precision against recall as the threshold moves. Its area is usually reported as **average precision (AP)**:

$$AP = \sum_k (R_k - R_{k-1})\, P_k$$

AP's baseline is the **positive rate**, not 0.5. A random model on 2% fraud has AP ≈ 0.02.

**Why PR matters when positives are rare.** Panel 4 keeps the same model and the same scores. It only re-weights the benign cases so malignant tumours are 2% of the population:

| | 37% malignant (real test set) | 2% malignant (re-weighted) |
|---|---|---|
| ROC-AUC | 0.995 | 0.995 |
| Average precision | 0.993 | 0.949 |
| Precision at $t = 0.5$ | 0.98 | 0.63 |

ROC-AUC does not move. But at 2% prevalence, one in three flagged cases is a false alarm. The single FP is now multiplied by about 29. ROC hides this because the FP rate stays tiny. PR shows it because precision compares FP with TP directly. For fraud, rare disease and anomaly detection, report PR-AUC.

## 7. Log-loss and calibration

All the metrics above use only the ranking or a thresholded label. **Log-loss** scores the probabilities themselves:

$$\text{log-loss} = -\frac{1}{n}\sum_i \big[y_i \log p_i + (1-y_i)\log(1-p_i)\big]$$

- It is the loss logistic regression minimises (Day 3).
- A confident wrong answer costs a lot. Predicting 0.01 for a true positive costs 4.6.
- Baseline: always predicting the base rate $\pi$ gives $-[\pi\log\pi + (1-\pi)\log(1-\pi)]$. Compare with that, not with 0.

Our model: log-loss 0.077.

**Calibration** asks: when the model says 0.8, is it right 80% of the time? Check with a reliability diagram (`sklearn.calibration.calibration_curve`) or the **Brier score** (mean of $(p - y)^2$). Logistic regression is usually well calibrated. Boosted trees, SVMs and naive Bayes often are not. Fix with Platt scaling or isotonic regression on validation data. Calibration matters whenever you use the number as a probability: pricing, cost-based thresholds, or risk scores.

## 8. Core Python code

All of these match scikit-learn to machine precision on this data, including on scores with ties.

```python
import numpy as np


def confusion(y, yhat):
    """Return TP, FP, FN, TN for 0/1 labels (1 = positive class)."""
    tp = np.sum((y == 1) & (yhat == 1)); fp = np.sum((y == 0) & (yhat == 1))
    fn = np.sum((y == 1) & (yhat == 0)); tn = np.sum((y == 0) & (yhat == 0))
    return tp, fp, fn, tn


def precision_recall_f1(y, yhat):
    tp, fp, fn, _ = confusion(y, yhat)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _cumulative_counts(y, score):
    """Sort by score (highest first) and count TP, FP at each distinct threshold."""
    order = np.argsort(-score, kind="mergesort")
    s, y = score[order], y[order]
    last = np.r_[np.diff(s) != 0, True]          # last index of each block of tied scores
    return np.cumsum(y)[last], np.cumsum(1 - y)[last]


def roc_auc(y, score):
    tp, fp = _cumulative_counts(y, score)
    tpr = np.r_[0, tp / tp[-1]]; fpr = np.r_[0, fp / fp[-1]]
    return np.trapezoid(tpr, fpr)                # np.trapz on NumPy < 2.0


def roc_auc_rank(y, score):
    """Same number: P(random positive scores higher than random negative)."""
    from scipy.stats import rankdata
    r = rankdata(score)                          # average ranks handle ties
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def average_precision(y, score):
    tp, fp = _cumulative_counts(y, score)
    precision, recall = tp / (tp + fp), tp / tp[-1]
    return np.sum(np.diff(np.r_[0, recall]) * precision)


def log_loss(y, p, eps=1e-15):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def best_f1_threshold(y, score):
    """Try every distinct score as a threshold. Use validation data, not test data."""
    best_t, best_f = 0.5, -1.0
    for t in np.unique(score):
        f = precision_recall_f1(y, (score >= t).astype(int))[2]
        if f > best_f:
            best_t, best_f = t, f
    return best_t, best_f
```

Notes:
- **Ties matter.** If two examples share a score, they must cross the threshold together. That is what `last` does. Without it, ROC-AUC depends on the sort order.
- `roc_auc` is $O(n \log n)$ because of the sort. `best_f1_threshold` as written is $O(n^2)$; for large $n$, get precision and recall at every threshold from the cumulative counts instead.

## 9. Using scikit-learn

| Metric | scikit-learn |
|---|---|
| Confusion matrix | `confusion_matrix(y, yhat)` → `[[TN, FP], [FN, TP]]` |
| Precision / recall / F1 | `precision_score`, `recall_score`, `f1_score`, `fbeta_score(beta=2)` |
| All per class at once | `classification_report(y, yhat)` |
| ROC curve / AUC | `roc_curve(y, p)`, `roc_auc_score(y, p)` |
| PR curve / AP | `precision_recall_curve(y, p)`, `average_precision_score(y, p)` |
| Log-loss / Brier | `log_loss(y, p)`, `brier_score_loss(y, p)` |
| MCC / balanced accuracy | `matthews_corrcoef`, `balanced_accuracy_score` |
| Threshold tuning | `TunedThresholdClassifierCV` (scikit-learn ≥ 1.5) |

Pitfalls:
- Pass **probabilities or scores** to `roc_auc_score` and `average_precision_score`, not 0/1 predictions. With labels, the curve has one point and the AUC is wrong.
- Use `predict_proba(X)[:, 1]` for the positive column.
- `pos_label` defaults to 1. In the raw breast-cancer data, 1 means *benign*. That is why this page flips the labels.
- `auc(recall, precision)` (trapezoid) is not the same as `average_precision_score`. The trapezoid over-states PR-AUC. Prefer AP.

## 10. Results on real data

Breast-cancer test set, 143 tumours (53 malignant), logistic regression as described at the top:

| Metric | From scratch | scikit-learn |
|---|---|---|
| TP, FP, FN, TN at 0.5 | 50, 1, 3, 89 | 50, 1, 3, 89 |
| Precision / recall / F1 | 0.980 / 0.943 / 0.962 | 0.980 / 0.943 / 0.962 |
| Accuracy | 0.972 | 0.972 |
| ROC-AUC (curve and rank) | 0.99539 | 0.99539 |
| Average precision | 0.99306 | 0.99306 |
| Log-loss | 0.0774 | 0.0774 |

## 11. Which metric when?

| Situation | Report | Why |
|---|---|---|
| Balanced classes, equal costs | Accuracy, plus F1 | Simple and honest here |
| Rare positives (fraud, disease, anomalies) | PR-AUC (AP), recall at fixed precision | ROC-AUC can stay high despite many false alarms |
| Misses are expensive (screening) | Recall / sensitivity, F2 | Catch everything, accept false alarms |
| False alarms are expensive (spam filter, blocking a customer) | Precision, F0.5 | Do not annoy good users |
| You will rank, not threshold (search, triage queues) | ROC-AUC, precision@k | The order is what matters |
| The probability itself is used (pricing, risk) | Log-loss, Brier, calibration curve | Ranking is not enough |
| One number for imbalanced data | MCC or balanced accuracy | Uses all four cells |

In an interview, the strong answer starts with the **cost of each error** and the **base rate**, then picks the metric.

## 12. Multi-class

Compute per-class precision, recall and F1 one-vs-rest, then average:
- **Macro**: plain mean over classes. Every class counts equally, so rare classes matter.
- **Weighted**: mean weighted by class size.
- **Micro**: pool all TP, FP, FN first. For single-label problems, micro-F1 equals accuracy.

ROC-AUC extends with `multi_class="ovr"` or `"ovo"`. Log-loss extends directly with softmax probabilities.

## 13. Interview Q&A

1. **Why is accuracy misleading on imbalanced data?** The majority-class predictor scores the base rate. On 2% fraud, "never fraud" is 98% accurate and catches nothing.
2. **Precision vs recall in one line each?** Precision: of what I flagged, how much was real. Recall: of what was real, how much I flagged.
3. **Why the harmonic mean in F1?** It is dominated by the smaller value. You cannot hide terrible recall behind perfect precision.
4. **What does ROC-AUC = 0.8 mean?** A random positive outscores a random negative 80% of the time.
5. **When does ROC-AUC mislead?** When positives are rare. FPR stays small even with many false alarms, because TN is huge. Use PR-AUC.
6. **What is the baseline for PR-AUC?** The positive rate. A random model on 1% positives has AP ≈ 0.01.
7. **Does ROC-AUC change if I double all the scores, or take their log?** No. It only depends on the ranking.
8. **How do you pick a threshold?** From the costs of the two errors, from a constraint like "recall ≥ 95%", or by maximising F-beta on validation data. Never on the test set.
9. **Model A has higher AUC; model B has lower log-loss. Which is better?** A ranks better; B gives better probabilities. Choose by use: ranking/triage → A, decisions that use the probability → B. Often calibrate A and get both.
10. **You resampled the training data to 50/50. What breaks?** The predicted probabilities are now too high for the real base rate. Rankings (ROC-AUC) are fine, but thresholds and log-loss need correcting or recalibration. Evaluate on data with the real class mix.
11. **Micro vs macro F1?** Micro pools counts and is driven by big classes. Macro averages per class, so it shows how you do on rare ones.
12. **What does `confusion_matrix` return for 0/1 labels?** `[[TN, FP], [FN, TP]]`.

## 14. Resources and books

- Saito & Rehmsmeier (2015), *The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets*, PLoS ONE.
- Fawcett (2006), *An introduction to ROC analysis*, Pattern Recognition Letters.
- Davis & Goadrich (2006), *The relationship between precision-recall and ROC curves*, ICML.
- Chicco & Jurman (2020), *The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy*, BMC Genomics.
- scikit-learn user guide: [Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html) and [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html).
- Géron, *Hands-On Machine Learning*, Ch. 3 (classification and the precision/recall trade-off).

---

[← Day 3 · Logistic regression](02_logistic_regression.md) · [Overview](../README.md) · **Next: [k-nearest neighbours →](03_knn.md)**
