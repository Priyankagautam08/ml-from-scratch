# Project 3 · Reading handwritten digits (Day 21)

[← Day 20 · Backpropagation](11b_backprop.md) · [Overview](../README.md) · **Next: [Attention →](12_attention.md)**

Week 3 built an SVM, kernels, PCA and a neural network. Today they compete on one job: look at an 8×8 image and say which digit it is. Every model is written from scratch. The question is not only who wins, but how far to trust the score.

**On this page:** [Problem](#1-the-problem) · [Data and split](#2-data-and-split) · [Models](#3-the-models) · [Choosing settings](#4-choosing-settings) · [Results](#5-results) · [PCA](#6-what-pca-changed) · [Errors](#7-the-errors) · [Split check](#8-is-99-real) · [Cost](#9-cost) · [What to ship](#10-what-to-ship) · [Drills](#11-drills-against-the-clock) · [Interview Q&A](#12-interview-qa) · [Run it](#13-run-it) · [Resources](#14-resources)

![Project 3 overview](figures/digits/01_overview.png)

> Project code: [`projects/digits.py`](../projects/digits.py) · Figure script: [`posts/make_day21_image.py`](../posts/make_day21_image.py)

---

## 1. The problem

**Input:** 64 pixel brightness values. **Output:** a digit from 0 to 9. The classes are balanced, so accuracy is a fair metric. Guessing gives about 10%.

## 2. Data and split

- **Data:** scikit-learn's `load_digits`, 1,797 images. Nothing to download.
- **Preparation:** divide by 16, so pixels run from 0 to 1. That is all.
- **Split:** 60% train, 20% validation, 20% test, with equal class shares.
- **Repeat:** 10 different random splits. One test set has 360 images, so one extra mistake moves accuracy by 0.28 points. A single split cannot separate close models.

## 3. The models

| Model | From | Handles 10 classes by |
|---|---|---|
| linear SVM | [Day 15](09_svm.md) | one-vs-rest |
| RBF SVM | [Day 16](09b_kernels.md) | one-vs-rest |
| network, one hidden layer | [Days 19](11_mlp.md)–[20](11b_backprop.md) | softmax |
| PCA + network | [Day 17](10_pca.md) first | softmax |
| PCA + RBF SVM | [Day 17](10_pca.md) first | one-vs-rest |

An SVM separates two classes. **One-vs-rest** trains ten of them: "is it a 0?", "is it a 1?", and so on. The highest score wins.

```python
class OneVsRest:
    """One binary SVM per class. Predict the class with the highest score."""
    def __init__(self, make):
        self.make = make

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.models_ = [self.make().fit(X, (y == c).astype(int)) for c in self.classes_]
        return self

    def decision_function(self, X):
        return np.column_stack([m.decision_function(X) for m in self.models_])

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]
```

## 4. Choosing settings

For each split:

1. Train every setting on the training rows.
2. Pick the one with the best **validation** accuracy. PCA is fitted on training rows only.
3. Refit that setting on train + validation.
4. Score the **test** rows once.

| Model | Settings tried |
|---|---|
| linear SVM | $C$: 100, 1000, 10000 |
| RBF SVM | $C$: 1, 10, 100; $\gamma$: 0.03, 0.1, 0.3, 1 |
| network | hidden units: 32, 64, 128; learning rate: 0.1, 0.3 |
| PCA + either | $k$: 5, 10, 15, 20, 30, 40, plus a smaller grid of the above |

The chosen settings changed from split to split. Many of them perform about the same, so the exact winner is partly luck. That is normal on small data.

## 5. Results

Test accuracy over the 10 splits (panel 1):

| Model | Mean | Standard deviation | Lowest | Highest |
|---|---|---|---|---|
| linear SVM | 96.0% | 0.7 | 95.3% | 97.2% |
| **RBF SVM** | **99.0%** | 0.3 | 98.6% | 99.4% |
| network | 97.8% | 0.5 | 97.2% | 98.6% |
| PCA + network | 97.8% | 0.8 | 95.8% | 98.6% |
| **PCA + RBF SVM** | **99.0%** | 0.4 | 98.3% | 100% |

- **The RBF SVM beat the network on all 10 splits,** by 1.25 points on average. That is 4 or 5 images out of 360.
- **The two RBF versions tie.** Plain won 3 splits, PCA won 5, and 2 were equal.
- **One split scored 100%.** Reporting only that split would be true and misleading.

**Why did the SVM win?** The data is small, the images are centred, and similar digits have similar pixels. That suits an RBF kernel, which compares images directly. This small network has no such head start. It is not a general rule: on large image sets, convolutional networks win clearly.

**A fair warning about the spread.** The 10 test sets overlap, so the splits are not independent. Read the standard deviation as a description, not as an exact error bar.

## 6. What PCA changed

Best validation accuracy at each $k$, averaged over the 10 splits (panel 2):

| $k$ | 5 | 10 | 15 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|
| PCA + RBF SVM | 92.9% | 98.1% | 98.8% | 99.1% | 99.2% | 99.2% |
| PCA + network | 92.2% | 96.6% | 97.0% | 97.4% | 97.8% | 97.9% |

Twenty numbers carry almost everything that 64 pixels do. PCA did not raise test accuracy. It made the input three times smaller for free.

These are the best of several settings on the validation rows, so they lean slightly high. Compare them with each other, not with the test table.

## 7. The errors

On the first split the RBF SVM gets 3 of 360 wrong (panel 3): a 3 read as 7, a 9 read as 5, and an 8 read as 1. At 8×8 pixels, all three are hard for a person too.

Always look at the errors. They tell you whether the model is weak, the labels are wrong, or the image does not hold enough information. Here it is mostly the last one.

## 8. Is 99% real?

These 1,797 images come from only 13 people. They are the test part of a larger dataset, whose training part came from 30 other people. The scikit-learn copy does not say who wrote which image. With a random split, one person's digits almost surely sit in both train and test. Then the model may be rewarded for knowing their handwriting.

There is a hint in the row order. Split the data into five blocks of **neighbouring** rows instead of shuffling (panel 4, fixed settings):

| Model | Rows shuffled | Neighbouring rows kept together | Drop |
|---|---|---|---|
| linear SVM | 96.6% | 93.0% | 3.5 |
| RBF SVM | 99.1% | 97.2% | 1.8 |
| network | 97.7% | 93.8% | 3.9 |

Every model drops. A likely reason is that nearby rows come from the same writer. Without writer labels, that cannot be proved here. Either way, for **new writers** expect something closer to 97% than to 99%, and possibly lower, since blocks of rows only partly separate the writers.

**The lesson travels.** Patients with several scans, users with several sessions, machines with several readings: keep each group on one side of the split.

## 9. Cost

Time to predict 360 images on a laptop, first split:

| Model | Time |
|---|---|
| linear SVM | 0.03 ms |
| network | 0.06 ms |
| PCA + network | 0.06 ms |
| PCA + RBF SVM | 0.8 ms |
| RBF SVM | 10 ms |

The RBF SVM must compare each new image with its stored support vectors. On this split, with $\gamma = 1$, the ten machines together keep 1,225 of the 1,437 training images. The network keeps 4,810 numbers and forgets the images. The two RBF versions picked different settings, so PCA is only part of that gap.

## 10. What to ship

- **Best accuracy on small data:** PCA + RBF SVM.
- **Fast predictions, or data that keeps growing:** the network.
- **A baseline to beat:** the linear SVM. 96% with one weight per pixel per class is a strong start.
- **Next step:** a small convolutional network, and the original UCI data, where the test writers are all new.

## 11. Drills against the clock

Week 3 ends with two timed re-drills. 25 minutes each, without notes:

```bash
python drill.py start pca
python drill.py start mlp
```

When the timer stops, test your version:

```bash
python drill.py check pca
python drill.py check mlp
```

For the network, write the shapes next to each line first. Most mistakes show up there.

## 12. Interview Q&A

**Q1. Walk through this project in one minute.**
Ten-class digit recognition on 1,797 small images. Five models from scratch, tuned on validation rows, scored once on test rows, repeated over 10 splits. The RBF SVM won with 99.0%, against 97.8% for the network. Keeping neighbouring rows together cut it to about 97%, so the first number was optimistic.

**Q2. Why did an SVM beat a neural network?**
Small, clean, centred data. A kernel that measures similarity fits it well. With more data or messier images, a convolutional network would be the better bet.

**Q3. Why ten splits instead of one?**
One mistake is 0.28 points. A single split can reverse close results by luck.

**Q4. How do you turn a binary SVM into a ten-class one?**
One-vs-rest: ten models, highest score wins. One-vs-one: 45 models, most votes wins. scikit-learn's `SVC` trains one-vs-one.

**Q5. Are one-vs-rest scores comparable across models?**
Not strictly, since each is trained alone. It works well in practice. Calibrate them if you need probabilities.

**Q6. Where can leakage enter here?**
Fitting PCA on all rows, choosing settings on the test rows, and having the same writer on both sides.

**Q7. How would you split data with repeated people?**
By person: `GroupKFold` with the person as the group.

**Q8. PCA gave no accuracy gain. Why keep it?**
Less to store and compare. For the SVM, every kernel value uses 20 numbers instead of 64.

**Q9. Is 100% on one split a good sign?**
It is one draw of ten. Report the mean and the spread.

**Q10. How would you improve the network?**
Use convolutions, so nearby pixels are treated as neighbours. Add small shifts and rotations as extra training data. Average several networks.

**Q11. Which metric would you use if some digits were rare?**
Recall per class, or macro F1, and the confusion matrix.

## 13. Run it

```bash
python projects/digits.py
```

It takes about two and a half minutes and prints every number on this page.

## 14. Resources

| Resource | Why |
|---|---|
| UCI: [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | the full data: 30 people for training, 13 others for testing |
| scikit-learn: [GroupKFold and other splitters](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data) | splitting by person |
| LeCun et al. (1998), *Gradient-based learning applied to document recognition* | convolutional networks against SVMs and others on digits |
| *The Elements of Statistical Learning*, [free PDF](https://hastie.su.domains/ElemStatLearn/), Ch. 11.7 | neural networks on zip-code digits |

---

### What's next

**[Attention →](12_attention.md)** (Day 22) The operation at the centre of every transformer.
