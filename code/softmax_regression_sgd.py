import gzip
import struct
import os
import numpy as np
import seaborn as sns
import datetime
import matplotlib.pyplot as plt

gamma = 0.0001
alpha = 1.0
eta = 1e-5 # Eta very small value for numerical gradient checking

def load_mnist_images(filepath: str) -> np.ndarray:
    """
    Load MNIST images from a .gz file.

    Parameters:
    - filepath (str): Path to the .gz file containing MNIST images.

    Returns:
    - np.ndarray: Image array of shape (num_samples, 784) with values in range [0, 255].
    """
    with gzip.open(filepath, 'rb') as f:
        # Read magic number, number of images, rows, and columns (big-endian 32-bit integers)
        magic, num_images, rows, cols = struct.unpack('>IIII', f.read(16))
        
        if magic != 2051:
            raise ValueError(f"Invalid magic number {magic} for MNIST images file.")
        
        # Read the raw byte buffer and convert to uint8 array
        buffer = f.read()
        images = np.frombuffer(buffer, dtype=np.uint8)
        
        # Reshape into (N, 784)
        return images.reshape(num_images, rows * cols)

def load_mnist_labels(filepath: str) -> np.ndarray:
    """
    Load MNIST labels from a .gz file.

    Parameters:
    - filepath (str): Path to the .gz file containing MNIST labels.

    Returns:
    - np.ndarray: Label array of shape (num_samples,) with values in range [0, 9].
    """
    with gzip.open(filepath, 'rb') as f:
        # Read magic number and number of items (big-endian 32-bit integers)
        magic, num_items = struct.unpack('>II', f.read(8))
        
        if magic != 2049:
            raise ValueError(f"Invalid magic number {magic} for MNIST labels file.")
        
        # Read the raw byte buffer and convert to uint8 array
        buffer = f.read()
        labels = np.frombuffer(buffer, dtype=np.uint8) 
        return labels

def load_mnist_data(data_dir: str = "."):
    """
    Load both training and testing datasets for MNIST.

    Parameters:
    - data_dir (str): Root directory containing the four .gz MNIST files.

    Returns:
    - tuple: (X_train, y_train, X_test, y_test)
    """
    train_images_path = os.path.join(data_dir, "train-images-idx3-ubyte.gz")
    train_labels_path = os.path.join(data_dir, "train-labels-idx1-ubyte.gz")
    test_images_path = os.path.join(data_dir, "t10k-images-idx3-ubyte.gz")
    test_labels_path = os.path.join(data_dir, "t10k-labels-idx1-ubyte.gz")

    X_train = load_mnist_images(train_images_path)
    y_train = load_mnist_labels(train_labels_path)
    X_test = load_mnist_images(test_images_path)
    y_test = load_mnist_labels(test_labels_path)

    return X_train, y_train, X_test, y_test

# 1. Load raw MNIST dataset from the .gz files
X_train, y_train, X_test, y_test = load_mnist_data(data_dir=".")

# 2. Normalization: Scale pixel values from [0, 255] to [0, 1] range
X_train = X_train.astype(np.float64) / 255.0
X_test = X_test.astype(np.float64) / 255.0

print(f"Training data shape: {X_train.shape}, Training labels shape: {y_train.shape}")
print(f"Testing data shape: {X_test.shape}, Testing labels shape: {y_test.shape}")

def softmax(x):
    # Compute the softmax of each row of the input x
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def loss_function(y_hat, y_true):
    # Compute the cross-entropy loss for the predicted probabilities y_hat and true labels y_true
    return -np.mean(np.sum(y_true * np.log(y_hat + 1e-15), axis=-1))

# =====================================================================
# PART 1: THE GRADIENT OF THE LOSS FUNCTION
# =====================================================================
def multinomial_logreg_loss_i(x, y, W, gamma):
    # Compute the regularized cross-entropy loss for a single data point (x_i, y_i) given the weight matrix W.
    pred = np.log(softmax(np.dot(x, W)) + 1e-15) * y
    loss = -np.sum(pred) + (gamma / 2) * np.sum(W ** 2)
    return loss

def multinomial_logreg_grad_i(x, y, W, gamma):
    # Compute the gradient of the regularized cross-entropy loss for a single data point (x_i, y_i) given the weight matrix W.
    pred = (softmax(np.dot(x, W)) - y)
    grad = np.outer(x, pred) + gamma * W 
    return grad

def test_gradient(x, y, W, gamma, eta):
    # Check the correctness of the gradient computation by comparing the analytical gradient with a numerical approximation.
    total_examples = x.shape[0]
    difference = 0.0
    for i in range(total_examples):
        x_i, y_i = x[i], y[i]

        # Random direction matrix V
        V = np.random.randn(*W.shape)
        forward_loss_1 = multinomial_logreg_loss_i(x_i, y_i, W + eta * V , gamma)
        forward_loss_2 = multinomial_logreg_loss_i(x_i, y_i, W, gamma)

        # Numerical directional derivative
        total_loss = (forward_loss_1 - forward_loss_2) / eta

        # Analytical directional derivative
        forward_grad = np.sum(multinomial_logreg_grad_i(x_i, y_i, W, gamma) * V)

        # Difference
        difference += abs(forward_grad - total_loss)
    return difference / total_examples

etas = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
gamma = 0.0001
W_init = np.random.randn(X_train.shape[1], 10) * 0.01

Y_train_onehot = np.eye(10)[y_train]
X_sample, Y_sample = X_train[:10], Y_train_onehot[:10]

print("--- Part 1: Gradient Check ---")
for eta in etas:
    diff = test_gradient(X_sample, Y_sample, W_init, gamma, eta)
    print(f"eta = {eta:<7.0e} | avg diff = {diff:.3e}")

# =====================================================================
# PART 2: GRADIENT DESCENT AND ERROR ESTIMATION
# =====================================================================
def multinomial_logreg_total_grad(x, y, W, gamma):
    # Compute the total gradient by summing the single data point gradients over the entire dataset (slow version)
    total_grad = np.zeros_like(W)
    for i in range(x.shape[0]):
        total_grad += multinomial_logreg_grad_i(x[i], y[i], W, gamma)
    return total_grad / x.shape[0]

def gradient_descent(x, y, W, gamma, alpha, iterations):
    # Run batch gradient descent optimization to minimize the loss function and update the weight matrix W.
    W = W.copy()
    parameter = [W.copy()]  # Record the parameters in the zeroth iteration
    for i in range(iterations):
        print(f"Iteration {i}/{iterations}")
        grad = multinomial_logreg_total_grad(x, y, W, gamma)
        W -= alpha * grad
        if (i + 1) % 10 == 0 or i == iterations - 1:
            parameter.append(W.copy())
    return parameter

print("--- Part 2: Gradient Descent (Slow) ---")
iterations = 10

start_time = datetime.datetime.now()
params_slow = gradient_descent(X_train, Y_train_onehot, W_init, gamma, alpha, iterations)
elapsed_s = (datetime.datetime.now() - start_time).total_seconds()
est_1000_s = elapsed_s * (1000 / iterations)

print(f"Time for {iterations} iterations: {elapsed_s:.4f} seconds")
print(f"Estimated time for 1000 iterations: {est_1000_s:.2f} seconds (~{est_1000_s / 60:.2f} mins)")
print(f"Recorded parameter snapshots: {len(params_slow)}")

# =====================================================================
# PART 3: COMPUTING MORE EFFICIENTLY
# =====================================================================
def multinomial_logreg_total_grad_fast(x, y, W, gamma):
    # Compute the total gradient using vectorized operations for efficiency.
    y_hat = softmax(np.dot(x, W))
    grad = np.dot(x.T, (y_hat - y)) / x.shape[0] + gamma * W
    return grad

def multinomial_logreg_total_loss(x, y, W, gamma):
    # Compute the total regularized cross-entropy loss over the entire dataset using vectorized operations.
    y_hat = softmax(np.dot(x, W))
    loss = loss_function(y_hat, y) + (gamma / 2) * np.sum(W ** 2)
    return loss

def gradient_descent_fast(x, y, W, gamma, alpha, iterations, grad_func):
    W = W.copy()
    parameter = [W.copy()]  # Record the parameters in the zeroth iteration
    for i in range(iterations):
        grad = grad_func(x, y, W, gamma)
        W -= alpha * grad
        if (i + 1) % 10 == 0 or i == iterations - 1:
            parameter.append(W.copy())
    return parameter

print("--- Part 3: Gradient Descent (Fast / Vectorized) ---")
start_time = datetime.datetime.now()
params_fast = gradient_descent_fast(X_train, Y_train_onehot, W_init, gamma, alpha, iterations, 
                                    grad_func=multinomial_logreg_total_grad_fast)
elapsed_fast = (datetime.datetime.now() - start_time).total_seconds()

max_diff = np.max(np.abs(params_slow[-1] - params_fast[-1]))
print(f"Time for {iterations} iterations (fast): {elapsed_fast:.4f} seconds")
print(f"Maximum difference between slow and fast gradients: {max_diff:.3e}")
print(f"Speedup factor vs Part 2: {elapsed_s / elapsed_fast:.2f}x")

# =====================================================================
# PART 4: EVALUATING GRADIENT DESCENT
# =====================================================================

def multinomial_logreg_error(x, y, W):
    # Compute the classification error rate by comparing predicted labels with true labels.
    y_pred = np.argmax(x @ W, axis = 1)
    y_true = np.argmax(y, axis = 1)
    return np.mean(y_pred != y_true)

def estimate_multinomial_logreg_error(x, y, W, sample_size):
    # Estimate the classification error rate using a random sample of the dataset.
    idx = np.random.choice(x.shape[0], size=sample_size, replace=False)
    return multinomial_logreg_error(x[idx], y[idx], W)

print("--- Part 4: Evaluating Gradient Descent ---")
epochs = 1000
Y_test_onehot = np.eye(10)[y_test]
iters_x = np.arange(0, epochs + 1, 10)  # 101 checkpoints: 0, 10, ..., 1000

# 1. Run vectorized gradient descent for 1000 iterations
params_1000 = gradient_descent_fast(
    X_train, Y_train_onehot, W_init, gamma, alpha, epochs,
    grad_func=multinomial_logreg_total_grad_fast
)

# 2. Compute exact training and test errors (and measure runtime)
start = datetime.datetime.now()
training_error = [multinomial_logreg_error(X_train, Y_train_onehot, W) for W in params_1000]
test_error = [multinomial_logreg_error(X_test, Y_test_onehot, W) for W in params_1000]
time_exact = (datetime.datetime.now() - start).total_seconds()

# 3. Compute exact training and test losses across all 101 checkpoints
training_loss = [multinomial_logreg_total_loss(X_train, Y_train_onehot, W, gamma) for W in params_1000]
test_loss = [multinomial_logreg_total_loss(X_test, Y_test_onehot, W, gamma) for W in params_1000]

# 4. Estimate errors via random sub-sampling (sizes 100 and 1000) and measure runtimes
start = datetime.datetime.now()
train_err_100 = [estimate_multinomial_logreg_error(X_train, Y_train_onehot, W, 100) for W in params_1000]
test_err_100 = [estimate_multinomial_logreg_error(X_test, Y_test_onehot, W, 100) for W in params_1000]
time_100 = (datetime.datetime.now() - start).total_seconds()

start = datetime.datetime.now()
train_err_1000 = [estimate_multinomial_logreg_error(X_train, Y_train_onehot, W, 1000) for W in params_1000]
test_err_1000 = [estimate_multinomial_logreg_error(X_test, Y_test_onehot, W, 1000) for W in params_1000]
time_1000 = (datetime.datetime.now() - start).total_seconds()

print(f"Eval time - Exact: {time_exact:.4f}s | Size 100: {time_100:.4f}s | Size 1000: {time_1000:.4f}s")

# 5. Plot all four metrics in a single 2x2 grid figure
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

panels = [
    (axes[0, 0], "Training Error vs Iterations", "Error Rate",
     [("Exact", training_error), ("Subsample 100", train_err_100), ("Subsample 1000", train_err_1000)]),
    (axes[0, 1], "Test Error vs Iterations", "Error Rate",
     [("Exact", test_error), ("Subsample 100", test_err_100), ("Subsample 1000", test_err_1000)]),
    (axes[1, 0], "Training Loss vs Iterations", "Loss",
     [("Training Loss", training_loss)]),
    (axes[1, 1], "Test Loss vs Iterations", "Loss",
     [("Test Loss", test_loss)]),
]

for ax, title, ylabel, series in panels:
    for label, y_vals in series:
        ax.plot(iters_x, y_vals, label=label)
    ax.set_title(title)
    ax.set_xlabel("Iterations")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()