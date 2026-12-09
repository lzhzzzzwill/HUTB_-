"""A NumPy-only implementation of the single-hidden-layer teaching network."""

import numpy as np


def relu(z):
    return np.maximum(0.0, z)


def sigmoid(z):
    exp_neg_abs = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + exp_neg_abs), exp_neg_abs / (1 + exp_neg_abs))


HIDDEN_ACTIVATIONS = {
    "identity": (lambda z: z, lambda z, a: np.ones_like(z)),
    "relu": (relu, lambda z, a: z > 0),
    "sigmoid": (sigmoid, lambda z, a: a * (1 - a)),
    "tanh": (np.tanh, lambda z, a: 1 - a ** 2),
}


def forward_numpy(x, params, *, activation="relu"):
    w1, b1, w2, b2 = params
    activate, _ = HIDDEN_ACTIVATIONS[activation]
    z1 = x @ w1 + b1
    a1 = activate(z1)
    prediction = a1 @ w2 + b2
    return prediction, (z1, a1)


def half_mse(prediction, target):
    if prediction.ndim != 2 or prediction.shape[1] != 1 or prediction.shape != target.shape:
        raise ValueError("Prediction and target must both have shape (n_samples, 1).")
    return 0.5 * np.mean((prediction - target) ** 2)


def backward_numpy(x, y, params, prediction, cache, *, activation="relu"):
    _, _, w2, _ = params
    z1, a1 = cache

    grad_y = (prediction - y) / len(y)
    grad_w2 = a1.T @ grad_y
    grad_b2 = grad_y.sum(axis=0, keepdims=True)

    _, activation_derivative = HIDDEN_ACTIVATIONS[activation]
    grad_z1 = (grad_y @ w2.T) * activation_derivative(z1, a1)
    grad_w1 = x.T @ grad_z1
    grad_b1 = grad_z1.sum(axis=0, keepdims=True)
    return grad_w1, grad_b1, grad_w2, grad_b2


def gradient_step(params, gradients, learning_rate):
    return tuple(param - learning_rate * grad for param, grad in zip(params, gradients))


def init_params(width, *, input_dim=1, seed=42):
    """Use Glorot uniforms in scikit-learn's ReLU layer sampling order."""
    rng = np.random.RandomState(seed)
    params = []
    for fan_in, fan_out in ((input_dim, width), (width, 1)):
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        params.append(rng.uniform(-limit, limit, size=(fan_in, fan_out)))
        params.append(rng.uniform(-limit, limit, size=(1, fan_out)))
    return tuple(params)


def fit_numpy(x, y, initial_params, *, learning_rate, steps, activation="relu", validation=None):
    params = initial_params
    train_losses = []
    validation_steps, validation_rmse = [], []

    for step in range(steps):
        prediction, cache = forward_numpy(x, params, activation=activation)
        loss = half_mse(prediction, y)
        if not np.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}. Check the learning rate.")
        train_losses.append(loss)
        gradients = backward_numpy(x, y, params, prediction, cache, activation=activation)
        params = gradient_step(params, gradients, learning_rate)

        if validation is not None and (step + 1 == 1 or (step + 1) % 50 == 0):
            x_valid, y_valid = validation
            pred_valid, _ = forward_numpy(x_valid, params, activation=activation)
            validation_steps.append(step + 1)
            validation_rmse.append(np.sqrt(2 * half_mse(pred_valid, y_valid)))

    return params, train_losses, (validation_steps, validation_rmse)


class NumPyMLPRegressor:
    """A single-hidden-layer ReLU regressor trained with full-batch gradient descent."""

    def __init__(self, *, hidden_width=32, learning_rate=0.06, steps=3000, random_state=42):
        self.hidden_width = hidden_width
        self.learning_rate = learning_rate
        self.steps = steps
        self.random_state = random_state

    def fit(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if x.ndim != 2 or min(x.shape) == 0:
            raise ValueError("x must be a nonempty matrix of shape (n_samples, n_features).")
        if y.shape != (len(x), 1):
            raise ValueError("y must contain one target per sample.")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("x and y must contain only finite values.")
        if not isinstance(self.hidden_width, (int, np.integer)) or self.hidden_width < 1:
            raise ValueError("hidden_width must be a positive integer.")
        if not isinstance(self.steps, (int, np.integer)) or self.steps < 1:
            raise ValueError("steps must be a positive integer.")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite.")

        initial_params = init_params(self.hidden_width, input_dim=x.shape[1], seed=self.random_state)
        self.params_, self.loss_curve_, _ = fit_numpy(
            x, y, initial_params, learning_rate=self.learning_rate, steps=self.steps
        )
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, x):
        if not hasattr(self, "params_"):
            raise RuntimeError("Call fit before predict.")
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError(f"x must be a matrix with {self.n_features_in_} features.")
        if not np.isfinite(x).all():
            raise ValueError("x must contain only finite values.")
        return forward_numpy(x, self.params_)[0].ravel()
