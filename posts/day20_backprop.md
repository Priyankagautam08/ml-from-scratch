# Day 20 / 30 of ML Foundations: Backpropagation ⏪

![Backpropagation](day20_backprop.png)

Backpropagation finds how the loss changes with every weight, in one backward sweep. It is the chain rule, in an order that never repeats work.

🔹 **It starts simple.** For softmax plus cross-entropy, the error at the output is p − y: prediction minus truth. The same as logistic regression.

🔹 **Then one pattern repeats.** Weight gradient = (input to the layer)ᵀ × (error at its output). Going back through a ReLU keeps the error only where the unit was active.

🔹 **Always check it with numbers.** Nudge a weight, see how the loss moves, compare:
- correct code: gap 6e-10
- forgot the ReLU mask: 0.44
- forgot to divide by n: 0.99
Buggy versions can still train, only worse. The check is what catches them.

🔹 **Vanishing gradients, measured.** 20 layers of sigmoids: the gradient at layer 1 is 3e-13. With ReLU and He initialisation: 0.37.

🔹 **Learning rate on digits:**
- 0.01: 73.1% after 500 epochs, too slow
- 1: 97.3%
- 5: 10.2%. All 32 hidden units died in the first steps and never came back.

**In today's guide:**
- ✅ Every gradient derived by hand.
- ✅ A full NumPy network: gradients equal PyTorch's to 1e-16, accuracy on par with scikit-learn (97.2% vs 97.1%).
- ✅ What happens when all weights start equal (30.4%).

**Interview takeaways:**
1. Backprop computes gradients. Gradient descent uses them.
2. Compute every gradient before updating any weight.
3. Loss stuck at ln K? Suspect dead units, the learning rate or zero weights.

Full guide with the math, code and 11 interview questions: [Day 20 · Backpropagation](../notes/11b_backprop.md)

Day 21 next: Project 3. PCA, the SVM and this network meet on handwritten digits.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
