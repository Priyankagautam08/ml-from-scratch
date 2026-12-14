# Day 21 / 30 of ML Foundations: Project 3, reading handwritten digits ✍️

![Project 3: digits](day21_digits.png)

Week 3 ends with a contest. Linear SVM, RBF SVM, PCA and a neural network, all from scratch, on 1,797 images of 8×8 pixels.

🔹 **The SVM wins.** Test accuracy over 10 random splits:
- RBF SVM: 99.0%
- PCA + RBF SVM: 99.0%
- neural network: 97.8%
- PCA + network: 97.8%
- linear SVM: 96.0%
The RBF SVM beat the network on every split. Small, clean data suits a kernel that compares images directly.

🔹 **Twenty numbers are enough.** PCA shrinks 64 pixels to 20 components with almost no loss. It did not raise accuracy. It made the input three times smaller.

🔹 **One split can fool you.** One of the ten scored 100%. The honest report is the mean and the spread.

🔹 **Is 99% real?** Keep neighbouring rows together instead of shuffling, and the RBF SVM drops to 97.2%, the network from 97.7% to 93.8%. All 1,797 images come from just 13 people, so a likely reason is that nearby rows share a writer. For new writers, expect the lower number.

**In today's guide:**
- ✅ One script, five models, about two and a half minutes.
- ✅ Settings chosen on validation rows, test rows used once per split.
- ✅ The misread digits, the cost of each model, and what to ship.

**Interview takeaways:**
1. Compare models over many splits, not one.
2. Repeated people in the data? Split by person.
3. The fanciest model does not always win. Start with a baseline.

Full guide with code and 11 interview questions: [Day 21 · Project 3](../notes/project3_digits.md)

Day 22 next: attention, the operation inside every transformer.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
