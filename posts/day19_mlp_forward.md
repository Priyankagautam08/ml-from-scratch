# Day 19 / 30 of ML Foundations: Neural networks, the forward pass 🧠

![Forward pass](day19_mlp_forward.png)

A neural network repeats two small steps: take a weighted sum, then bend it. Day 19 covers how it turns an input into probabilities.

🔹 **Bends add up to a curve.** One ReLU unit is flat, then rises. With 4 of them, the fit to a wavy curve is rough (error 0.076). With 16, it is close (0.004). Without bends, any stack of layers collapses into one linear model.

🔹 **Starting weights matter.** Push a signal through 30 ReLU layers:
- std 0.01: it fades to 5e-29
- Xavier √(1/n): 4e-5
- He √(2/n): 1.2, still healthy
- std 0.2: it explodes to 5e10
The 2 is there because ReLU removes half the signal.

🔹 **Softmax can break.** With logits near 1000, the plain formula returns nan. Subtract the largest logit first. The answer does not change, and nothing overflows.

🔹 **Check the very first loss.** A 10-class network that knows nothing should score ln 10 = 2.30. With scaled pixels it starts at 2.40. With raw pixels, 12.3. One printed number tells you the inputs were not scaled.

**In today's guide:**
- ✅ He initialisation derived in three lines.
- ✅ The forward pass in NumPy. With scikit-learn's weights copied in, the probabilities are identical.
- ✅ Shapes and parameter counts, worked through.

**Interview takeaways:**
1. No nonlinearity, no deep network.
2. Never start all weights equal: the units stay copies of each other.
3. Compare the first loss with ln K before training.

Full guide with the math, code and 11 interview questions: [Day 19 · Forward pass](../notes/11_mlp.md)

Day 20 next: backpropagation, by hand.

#MachineLearning #30DaysOfML #DataScience #Python #MLFromScratch #WomenInML
