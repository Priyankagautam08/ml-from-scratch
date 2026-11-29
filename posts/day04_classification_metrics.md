# Day 4 / 30 of ML Foundations: Classification metrics 📏

![Classification metrics](day04_classification_metrics.png)

Day 4 is about judging a classifier. On 2% fraud, a model that always says "not fraud" is 98% accurate and catches nothing. Today's guide builds the common metrics from scratch and checks them against scikit-learn.

🔹 **Count the two mistakes separately.** A false positive is a false alarm. A false negative is a miss. They almost never cost the same.

🔹 **Precision vs recall.**
Precision = TP / (TP + FP): of what was flagged, how much was real?
Recall = TP / (TP + FN): of what was real, how much was caught?
F1 is their harmonic mean, so it is high only when both are.

🔹 **0.5 is a default, not a law.** On a logistic-regression cancer model, moving the threshold from 0.5 to 0.1 cut missed cancers from 3 to 1, at the cost of 10 more false alarms. For screening, that is a good trade.

🔹 **ROC-AUC is a ranking score.** It is the chance that a random cancer scores higher than a random benign tumour. For this model it is 0.995.

🔹 **When positives are rare, look at PR.** Keep the same model and scores, and only re-weight the data so 2% of tumours are malignant.
- ROC-AUC: 0.995 → 0.995 (no change)
- Average precision: 0.993 → 0.949
- Precision at t = 0.5: 0.98 → 0.63
More than one in three alarms is now false, and ROC-AUC does not show it.

**In today's guide:**
- ✅ The confusion matrix, precision, recall, F1, ROC-AUC, average precision and log-loss in NumPy.
- ✅ Code checked against scikit-learn, with ROC-AUC and average precision also checked on tied scores.
- ✅ ROC-AUC two ways: area under the curve, and the rank formula.

**Interview takeaways:**
1. Start from the cost of each error and the base rate, then pick the metric.
2. Choose the threshold on validation data, never on the test set.
3. `confusion_matrix` in scikit-learn returns [[TN, FP], [FN, TP]]. The negative class comes first.

Full guide with the math, code and 12 interview questions: [Day 4 · Classification metrics](../notes/02b_classification_metrics.md)

Day 5 tomorrow: k-nearest neighbours (vectorised distances, choosing k, and why scaling matters).

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
