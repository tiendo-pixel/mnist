# Softmax Regression with Gradient Descent

## 1. Summary

This project implements multinomial logistic regression for the MNIST
classification problem. The implementation loads the four MNIST files, normalizes
the pixel values to the range `[0, 1]`, converts labels to one-hot vectors, and
uses batch gradient descent with L2 regularization.

The project has four main parts:

1. Implement and numerically verify the single-example loss and gradient.
2. Run a slow, loop-based gradient descent implementation.
3. Reimplement the whole-dataset gradient with NumPy matrix operations.
4. Evaluate exact and subsampled errors, compute exact losses, and plot the
   results over 1000 iterations.

The code uses a weight matrix $W$ with shape $(784, 10)$, so the prediction
for an input row vector $x$ is $\operatorname{softmax}(xW)$. This convention
is the transpose of the $W \in \mathbb{R}^{c \times d}$ convention used in the
assignment, but the two forms are equivalent when the matrix is transposed.

## 2. Data and Model

The MNIST training set contains 60,000 images and the test set contains 10,000
images. Each image is flattened to 784 values. The labels are converted to
one-hot vectors of length 10.

For a sample $x_i$ and a one-hot label $y_i$, the model computes

$$
p_i = \operatorname{softmax}(x_i W)
$$

The regularized single-example loss is

$$
L_i(W)
= -y_i^\top \log(p_i)
+ \frac{\gamma}{2}\lVert W\rVert_F^2
$$

The regularized gradient of the single-example loss is

$$
\nabla_W L_i(W)
= x_i^\top(p_i-y_i)
+ \gamma W
$$

Here, $x_i^\top(p_i-y_i)$ is the outer product of a 784-dimensional vector
and a 10-dimensional vector, producing a $(784,10)$ matrix.

## 3. Part 1: Loss and Gradient

### 3.1 Single-example loss

`multinomial_logreg_loss_i(x, y, W, gamma)` computes the cross-entropy loss for
one example and adds the L2 regularization term.

The softmax implementation subtracts the maximum logit before exponentiating.
This is numerically stable because subtracting a constant from every logit does
not change the softmax result.

A small $10^{-15}$ value is added before the logarithm. This prevents
$\log(0)$ when
a predicted probability is extremely small.

### 3.2 Single-example gradient

`multinomial_logreg_grad_i(x, y, W, gamma)` computes

$$
\nabla_W L_i(W)
= (p_i-y_i)x_i^\top
+ \gamma W
$$

The code uses `np.outer(x, p - y)`, which has the same shape as $W$.

### 3.3 Whole-dataset gradient derivation

The empirical risk is

$$
R(W)=\frac{1}{n}\sum_{i=1}^{n}L_i(W)
$$

with

$$
L_i(W)
= -y_i^\top\log\left(\operatorname{softmax}(x_iW)\right)
+ \frac{\gamma}{2}\lVert W\rVert_F^2
$$

The gradient of the data term for one example is

$$
\nabla_W L_i(W)
= x_i^\top\left(\operatorname{softmax}(x_iW)-y_i\right)
$$

The gradient of the regularization term is $\gamma W$. Therefore, the gradient
for the full dataset is

$$
\nabla_W R(W)
= \frac{1}{n}\sum_{i=1}^{n}
x_i^\top\left(\operatorname{softmax}(x_iW)-y_i\right)
+ \gamma W
$$

The batch gradient descent update is

$$
W_{t+1}=W_t-\alpha\nabla_W R(W_t)
$$

In the code, $\alpha=1.0$ and $\gamma=0.0001$.

### 3.4 Gradient check

The function `test_gradient` compares the analytical gradient with a numerical
directional derivative. For a random direction matrix $V$, it computes

$$
\frac{L(W+\eta V)-L(W)}{\eta}
$$

and compares it with

$$
\sum_{j,k}
\left(\nabla_W L(W)\right)_{j,k}V_{j,k}
= \left\langle\nabla_W L(W),V\right\rangle
$$

The test uses 10 training examples and several values of $\eta$. The measured
average absolute differences from one run were:

| Eta | Average absolute difference |
|---:|---:|
| $10^{-2}$ | $3.187\times10^{-1}$ |
| $10^{-3}$ | $3.002\times10^{-2}$ |
| $10^{-4}$ | $4.170\times10^{-3}$ |
| $10^{-5}$ | $3.466\times10^{-4}$ |
| $10^{-6}$ | $2.723\times10^{-5}$ |

The difference decreases as $\eta$ becomes smaller, which supports the analytical
gradient. The result at $\eta=10^{-6}$ is particularly close to zero. The
differences are not exactly zero because finite-difference approximation has
rounding and truncation errors.

## 4. Part 2: Slow Gradient Descent

`multinomial_logreg_total_grad` uses a Python loop over all training examples.
Each example is passed to `multinomial_logreg_grad_i`, and the gradients are
summed and divided by the number of examples.

The slow implementation is intentionally kept as a reference. It makes it easy
to see how the whole-dataset gradient is constructed from individual gradients.

For 10 iterations:

- Runtime: 56.3784 seconds
- Recorded parameter snapshots: 2
- Snapshot iterations: 0 and 10
- Estimated runtime for 1000 iterations: 5637.84 seconds, or about 93.96
  minutes

The 1000-iteration estimate is obtained by multiplying the 10-iteration runtime
by $\frac{1000}{10}$. This is a rough estimate because the runtime may vary with
hardware, CPU load, and NumPy/Python performance.

## 5. Part 3: Vectorized Gradient Descent

The vectorized implementation computes the entire data matrix at once:

$$
P=\operatorname{softmax}(XW)
$$

$$
\nabla_W R(W)
= \frac{1}{n}X^\top(P-Y)+\gamma W
$$

This expression is equivalent to summing the gradients from all examples, but
it uses NumPy matrix multiplication instead of a Python loop.

For 10 iterations:

- Vectorized runtime: 1.5480 seconds
- Slow runtime: 56.3784 seconds
- Speedup: 36.42x
- Maximum difference between the final slow and fast parameter matrices:
  2.140e-13

The final parameter matrices agree to numerical precision. The vectorized
version is much faster because NumPy executes the matrix operations in optimized
compiled code and avoids 600,000 Python-level loop iterations.

The vectorized whole-dataset loss is

$$
L_{\text{total}}
= -\frac{1}{n}\sum_{i=1}^{n}\sum_{j=1}^{10}
Y_{ij}\log(P_{ij})
+ \frac{\gamma}{2}\lVert W\rVert_F^2
$$

The implementation uses `np.mean(np.sum(..., axis=-1))`, which is equivalent to
averaging the cross-entropy loss over all examples.

## 6. Part 4: Evaluation

### 6.1 Exact error

`multinomial_logreg_error` predicts the class by taking the argmax of $XW$.
The argmax of the softmax probabilities would give the same class because
softmax is monotonic over the logits.

The function compares predicted labels with the true labels and returns the
mean classification error.

### 6.2 Exact loss

The exact training and test losses are computed for every recorded model using
the full datasets. The loss includes the L2 regularization term.

### 6.3 Subsampled error

`estimate_multinomial_logreg_error` randomly selects a subset without
replacement and computes the exact error on that subset.

The project evaluates subsamples of sizes 100 and 1000 for every recorded model.
The subsampled estimates have more random variation at size 100, while size
1000 generally gives a more stable estimate of the full-dataset error.

The error plots compare:

- Exact training error
- Subsample-100 training error
- Subsample-1000 training error
- Exact test error
- Subsample-100 test error
- Subsample-1000 test error

The loss plots show exact training loss and exact test loss.

### 6.4 Evaluation runtime

The runtime for evaluating all 101 saved parameter matrices was:

| Evaluation method | Runtime |
|---|---:|
| Exact training and test error | 11.9457 seconds |
| Subsample size 100 | 0.4487 seconds |
| Subsample size 1000 | 1.3058 seconds |

The subsampled evaluations are faster because they process fewer rows. The
subsample-100 method is faster than the subsample-1000 method, and both are
much faster than evaluating the full training and test datasets.

The exact evaluation is still fast enough for this dataset because the
operations are vectorized, but the computational cost grows with the number of
examples.

## 7. Observations

- The analytical gradient agrees with finite-difference estimates, especially
  for small $\eta$.
- The slow and vectorized gradient implementations produce the same parameters
  to numerical precision.
- The vectorized implementation is substantially faster than the loop-based
  implementation.
- The subsampled error estimates are useful for quick evaluation, but a sample
  of 100 is noisier than a sample of 1000.
- A sample of 1000 is a reasonable compromise between speed and estimate
  stability for this project.
- The exact full-dataset evaluation is the most reliable result but requires
  the most computation.

## 8. Reproducibility

Run the script from the repository root:

```powershell
& .\.venv\Scripts\python.exe -u .\code\softmax_regression_sgd.py
```

The script:

- Loads the MNIST `.gz` files from the repository root.
- Prints the gradient-check differences.
- Runs the slow and vectorized 10-iteration experiments.
- Runs 1000 gradient descent iterations.
- Computes exact and subsampled errors.
- Computes exact training and test losses.
- Displays the four result plots.