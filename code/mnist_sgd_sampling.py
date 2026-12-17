import os
import gzip
import struct
import math
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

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

def multinomial_logreg_grad_i(x, y, W, gamma):
    # Compute the gradient of the regularized cross-entropy loss for a single data point (x_i, y_i) given the weight matrix W.
    pred = (softmax(np.dot(x, W)) - y)
    grad = np.outer(x, pred) + gamma * W 
    return grad

def multinomial_logreg_batch_grad(x, y, W, gamma):
    # Compute the total gradient using vectorized operations for efficiency.
    y_hat = softmax(np.dot(x, W))
    grad = np.dot(x.T, (y_hat - y)) / x.shape[0] + gamma * W
    return grad

def stochastic_gradient_descent(x, y, W, gamma, alpha, epochs, sampling = "random", records=None):
    W = W.copy()
    n = x.shape[0]
    total_iterations = epochs * n
    params = [W.copy()]         # Record initial weights at epoch 0

    for t in range(total_iterations):
        if sampling == "random":
            # Algorithm 1: Stochastic Gradient Descent (SGD) for uniform random sampling of mini-batches
            idx = np.random.randint(0, n)
            x_i, y_i = x[idx], y[idx]
        elif sampling == "sequential":
            # Algorithm 2: Sequential SGD for sequential sampling of mini-batches
            idx = t % n
            x_i, y_i = x[idx], y[idx]
        else:
            raise ValueError("Invalid sampling method. Choose 'random' or 'sequential'.")

        # Compute the gradient for the selected data point
        grad = multinomial_logreg_grad_i(x_i, y_i, W, gamma)

        # Update weights using the computed gradient and learning rate
        W -= alpha * grad

        # Record metrics if specified
        if records is not None and (t + 1) % records == 0:
            params.append(W.copy())
    return params

def mini_batch_gradient(x, y, W, gamma, alpha, batch_size, epochs, sampling = "random", records=None):
    W = W.copy()
    n = x.shape[0]
    batch_per_epoch = n // batch_size
    total_iterations = epochs * batch_per_epoch
    params = [W.copy()]         # Record initial weights at epoch 0
    for t in range(total_iterations):

        if sampling == "random":
            # Algorithm 3: Mini-batch SGD with uniform random sampling (with replacement)
            indices = np.random.choice(n, batch_size, replace=False)
            x_batch, y_batch = x[indices], y[indices]
        elif sampling == "sequential":
            # Algorithm 4: Mini-batch SGD with sequential sampling (without replacement)
            start_idx = (t * batch_size) % n
            x_batch, y_batch = x[start_idx:start_idx + batch_size], y[start_idx:start_idx + batch_size]
            end_idx = start_idx + batch_size
            if end_idx <= n:
                indices = np.arange(start_idx, end_idx)
            else:
                # Wrap around if we exceed the dataset size
                indices = np.concatenate((np.arange(start_idx, n), np.arange(0, end_idx - n)))
        else:
            raise ValueError("Invalid sampling method. Choose 'random' or 'sequential'.")

        # Extract mini-batch data and labels
        x_batch = x[indices]
        y_batch = y[indices]

        # Compute the gradient for the mini-batch
        grad = multinomial_logreg_batch_grad(x_batch, y_batch, W, gamma)

        # Update weights using the computed gradient and learning rate
        W -= alpha * grad

        # Record metrics if specified
        if records is not None and (t + 1) % records == 0:
            params.append(W.copy())
    return params

def multinomial_logreg_error(x, y, W):
    # Compute the classification error rate by comparing predicted labels with true labels.
    y_pred = np.argmax(x @ W, axis=1)
    y_true = np.argmax(y, axis=1) if y.ndim == 2 else y
    return np.mean(y_pred != y_true)

print("==== Part 1: Implementation ====")
gamma = 0.0001
alpha = (0.001, 0.05)
batch_size = 60
epochs = 10
record = (6000, 100)
Y_train_onehot = np.eye(10)[y_train]
Y_test_onehot = np.eye(10)[y_test]
W_init = np.zeros((X_train.shape[1], 10))
epochs_x = np.linspace(0, epochs, 101)  # 0.0, 0.1, ..., 10.0

algos = {
    "Alg 1: SGD Random": stochastic_gradient_descent(
        X_train, Y_train_onehot, W_init, gamma, alpha[0], epochs, sampling="random", records=record[0]
    ),
    "Alg 2: SGD Sequential": stochastic_gradient_descent(
        X_train, Y_train_onehot, W_init, gamma, alpha[0], epochs, sampling="sequential", records=record[0]
    ),
    "Alg 3: Mini-batch Random": mini_batch_gradient(
        X_train, Y_train_onehot, W_init, gamma, alpha[1], batch_size, epochs, sampling="random", records=record[1]
    ),
    "Alg 4: Mini-batch Sequential": mini_batch_gradient(
        X_train, Y_train_onehot, W_init, gamma, alpha[1], batch_size, epochs, sampling="sequential", records=record[1]
    ),
}

# Evaluate training and test errors for all 101 checkpoints of each algorithm
train_errors = {}
test_errors = {}
for name, params_list in algos.items():
    train_errors[name] = [multinomial_logreg_error(X_train, Y_train_onehot, W) for W in params_list]
    test_errors[name] = [multinomial_logreg_error(X_test, Y_test_onehot, W) for W in params_list]

# Plot Training Error and Test Error vs Epochs in a 1x2 figure
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for name in algos:
    axes[0].plot(epochs_x, train_errors[name], label=name)
    axes[1].plot(epochs_x, test_errors[name], label=name)

axes[0].set_title("Training Error vs Epochs")
axes[1].set_title("Test Error vs Epochs")

for ax in axes:
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Classification Error")
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("==== Part 2: Explorations ====")

print("==== Part 3: Systems Evaluation ====")