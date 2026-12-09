# Linear Regression Analyzer

A NumPy-based multiple linear regression implementation written in Python, with independent command-line and Tkinter graphical interfaces.

The project implements the training algorithm directly using matrix operations, rather than delegating model fitting to scikit-learn or another machine learning framework. Its purpose is to demonstrate the mathematical foundations of linear regression, numerical optimization, and modular software design.

## Features

- Multiple linear regression with batch gradient descent.
- Vectorized prediction, mean squared error, and analytical gradient computation.
- Z-score feature standardization, with zero-variance feature handling.
- Dataset-specific learning rate stability checks using the matrix spectral norm.
- Restoration of trained coefficients to the original feature scale.
- Model evaluation using MSE, RMSE, MAE, and R-squared.
- Training loss history, progress callbacks, and cooperative cancellation.
- Independent CLI and GUI applications sharing the same model interface.
- Background GUI training using threads, a thread-safe queue, and Tkinter's event loop.
- Training loss visualization using Tkinter Canvas, without a plotting-library dependency.
- Input validation and preservation of the previous model when replacement training fails or is cancelled.

## Graphical Interface

![Tkinter interface after training and prediction](docs/images/tkinter-demo.png)

*Actual application screenshot captured in a virtual Linux display environment. Appearance may differ on Windows.*

## Project Structure

```text
LinearRegression/
├── .gitattributes
├── .gitignore
├── console.py
├── docs/
│   └── images/
│       └── tkinter-demo.png
├── interface.py
├── Linear_regression.py
├── README.md
├── requirements.txt
└── tkinter_gui.py
```

| Module | Responsibility |
| --- | --- |
| `console.py` | Command-line configuration, data entry, training, evaluation, and prediction. |
| `interface.py` | Shared model interface implemented through class inheritance. |
| `Linear_regression.py` | Core mathematical operations, training, and evaluation. |
| `tkinter_gui.py` | Graphical interface, background training, cancellation, and visualization. |
| `requirements.txt` | Third-party Python dependencies. |

## Software Architecture

```mermaid
flowchart TD
    CLI[console.py - CLI] --> API[interface.py - LinearRegressionInterface]
    GUI[tkinter_gui.py - GUI] --> API
    API -->|Inherits from| CORE[Linear_regression.py - LinearRegression]
    CORE --> NP[NumPy]
```

The algorithm layer does not depend on either user interface. The interface layer adds parameter retrieval, loss history retrieval, equation formatting, training status, and model reset. Both applications import the same interface class, avoiding duplication of the mathematical implementation.

In the GUI, a worker thread performs training and evaluation. A thread-safe queue carries progress and results to the main thread, which updates Tkinter widgets through periodic `after()` callbacks. A `threading.Event` requests cooperative cancellation.

## Mathematical Foundations

### 1. Multiple Linear Regression

Let $X \in \mathbb{R}^{m\times n}$ be a feature matrix with $m$ samples and $n$ features, $y \in \mathbb{R}^m$ the target vector, $w \in \mathbb{R}^n$ the weight vector, and $b \in \mathbb{R}$ the bias.

The model predicts

$$
\hat{y} = Xw + b\mathbf{1}.
$$

For an individual sample,

$$
\hat{y}_i = b + \sum_{j=1}^{n} w_j x_{ij}.
$$

### 2. Mean Squared Error

The objective is to minimize the mean squared error (MSE):

$$
J(w,b) = \frac{1}{m}\sum_{i=1}^{m}(\hat{y}_i-y_i)^2
= \frac{1}{m}\lVert Xw+b\mathbf{1}-y\rVert_2^2.
$$

### 3. Gradient Descent

Define the residual vector as $e=Xw+b\mathbf{1}-y$. By differentiating the loss function with respect to the weights and bias, we obtain

$$
\nabla_w J = \frac{2}{m}X^Te,
$$

$$
\frac{\partial J}{\partial b}=\frac{2}{m}\sum_{i=1}^{m}e_i.
$$

For a learning rate $\alpha$, the batch gradient descent updates are

$$
w^{(t+1)}=w^{(t)}-\alpha\nabla_w J,
$$

$$
b^{(t+1)}=b^{(t)}-\alpha\frac{\partial J}{\partial b}.
$$

Each iteration uses the complete training dataset. The weights and bias are initialized to zero, and the MSE after each update is stored in the training loss history. The current implementation runs for a user-defined number of epochs rather than using automatic early stopping.

### 4. Feature Standardization

Features are standardized using the population mean and standard deviation of each training column:

$$
\mu_j=\frac{1}{m}\sum_{i=1}^{m}x_{ij},\qquad
\sigma_j=\sqrt{\frac{1}{m}\sum_{i=1}^{m}(x_{ij}-\mu_j)^2}.
$$

The standardized feature is

$$
z_{ij}=\frac{x_{ij}-\mu_j}{s_j},\qquad
s_j=\begin{cases}\sigma_j & \sigma_j>0,\\1 & \sigma_j=0.\end{cases}
$$

Replacing a zero standard deviation with 1 prevents division by zero for constant features. Standardization reduces differences in feature scale, although it does not eliminate multicollinearity.

After training in standardized feature space, the coefficients $w'$ and bias $b'$ are converted to the original scale:

$$
w_j=\frac{w'_j}{s_j},\qquad
b=b'-\sum_{j=1}^{n}\mu_j w_j.
$$

This allows the trained model to accept raw feature values directly during prediction.

### 5. Learning Rate Stability

Let $Z$ be the standardized feature matrix and $A=[Z\;\mathbf{1}]$ the augmented design matrix including the bias column. The Hessian of the MSE objective is

$$
H=\frac{2}{m}A^TA.
$$

For fixed-step gradient descent on this quadratic objective, the stable learning rate range in exact arithmetic is

$$
0<\alpha<\frac{2}{\lambda_{\max}(H)}
=\frac{m}{\lVert A\rVert_2^2}.
$$

The implementation calculates the spectral norm using `numpy.linalg.norm(A, ord=2)` and rejects learning rates outside this range. This check is data-dependent, accounts for correlations between features, and includes the bias parameter.

The bound does not guarantee that a finite number of iterations reaches the optimum. Rank-deficient data may also admit multiple optimal coefficient vectors, and finite-precision arithmetic introduces additional numerical limitations.

## Evaluation Metrics

| Metric | Interpretation |
| --- | --- |
| MSE | Mean squared prediction error; lower is better. |
| RMSE | Square root of MSE, in the same units as the target. |
| MAE | Mean absolute prediction error, in the target's units. |
| R-squared | Improvement in squared error relative to predicting the target mean; it can be negative. |

$$
\mathrm{RMSE}=\sqrt{\mathrm{MSE}},\qquad
\mathrm{MAE}=\frac{1}{m}\sum_{i=1}^{m}|y_i-\hat{y}_i|.
$$

$$
R^2=1-\frac{\sum_{i=1}^{m}(y_i-\hat{y}_i)^2}{\sum_{i=1}^{m}(y_i-\bar{y})^2}.
$$

The implementation returns `None` for R-squared when the targets are constant or only one sample is available. The CLI and GUI display this as `N/A`.

Both applications report training-set metrics. The `evaluate()` method also accepts independent evaluation data, which should be used to assess generalization.

## Computational Complexity

Let $m$ denote the number of samples, $n$ the number of features, $p=n+1$ the augmented feature count, and $T$ the number of training iterations.

| Operation | Time Complexity |
| --- | --- |
| Feature standardization | $O(mn)$ |
| Learning rate stability check (SVD-based spectral norm) | $O(mp\min(m,p))$ |
| Gradient calculation per iteration | $O(mn)$ |
| Parameter update per iteration | $O(n)$ |
| Prediction and loss per iteration | $O(mn)$ |
| Training loop | $O(Tmn)$ |
| Parameter restoration | $O(n)$ |
| Evaluation on $m$ samples | $O(mn)$ |

The overall training time complexity is approximately

$$
O(mp\min(m,p)+Tmn).
$$

The explicit additional training storage is $O(mn+T)$, including standardized data, the augmented design matrix, temporary vectors, and the loss history. This excludes internal numerical-library workspace and memory used by the user interfaces.

## Installation

### Requirements

- Python 3.10 or later (recommended; the example below was verified with Python 3.13.5).
- NumPy (the only third-party dependency; version 2.3.5 was used for the example).
- Tkinter, including Tcl/Tk support, for the graphical interface.

Clone or download this repository, then open a terminal in the project directory and run:

```bash
python -m pip install -r requirements.txt
```

Tkinter is part of the Python standard library, but some Python distributions require a separate system-level Tcl/Tk package. To check whether the GUI dependency is available, run:

```bash
python -m tkinter
```

On systems where Python 3 is invoked as `python3`, substitute `python3` for `python` in the commands.

## Usage

### Command-Line Interface

```bash
python console.py
```

The main menu offers the following options:

```text
1. Train Model
2. Predict
3. Model Information
4. Reset Model
0. Exit
```

Select `1`, enter the feature count, learning rate, number of epochs, and sample count, then enter the training rows. Each row must contain all feature values followed by one target value. Values may be separated by spaces or commas. Use `Ctrl+C` to interrupt training. Select `2` to make predictions; an empty input returns to the main menu.

### Graphical User Interface

```bash
python tkinter_gui.py
```

On Windows, the GUI can also be launched without opening a new console window by using:

```powershell
pythonw tkinter_gui.py
```

1. Enter the feature count, learning rate, and epochs.
2. Enter one training sample per line, with the target value in the final column.
3. Click **Train Model** to begin training.
4. Review the model parameters, evaluation metrics, and loss curve.
5. Enter feature values in the prediction field and click **Predict**.
6. Use **Cancel** to request cancellation or **Reset Model** to clear the trained model.

### Python API

The model can also be used independently of either application:

```python
import numpy as np
from interface import LinearRegressionInterface

X = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
Y = np.array([1, 3, -2, 0], dtype=float)

model = LinearRegressionInterface(n_features=2, learning_rate=0.01, epochs=1000)
model.fit(X, Y)

print(model.get_equation())
print(model.evaluate(X, Y))
print(model.predict(np.array([10, 5]))[0])
```

The public model methods include:

| Method | Purpose |
| --- | --- |
| `fit(X, Y, progress_callback=None, cancel_callback=None)` | Train the model with optional progress and cancellation callbacks. |
| `predict(X)` | Return predictions for raw feature values. |
| `evaluate(X, Y)` | Return a dictionary of evaluation metrics. |
| `get_parameters()` | Return a copy of the trained weights and the bias. |
| `get_loss_history()` | Return a copy of the stored training loss history. |
| `get_equation()` | Return the regression equation as a formatted string. |
| `is_trained()` | Check the model training status. |
| `reset()` | Clear learned parameters and training history while retaining configuration. |

The progress callback receives `(epoch, total_epochs, current_loss)`. The cancellation callback takes no arguments and returns a Boolean indicating whether training should stop. Cancellation raises `InterruptedError`. Callers should check `is_trained()` before prediction and avoid concurrent mutation of the same model instance.

## Example Results

The following synthetic dataset is generated by the relationship $y=2x_1-3x_2+1$:

```text
0 0 1
1 0 3
0 1 -2
1 1 0
```

Training configuration:

| Parameter | Value |
| --- | ---: |
| Number of features | 2 |
| Number of samples | 4 |
| Learning rate | 0.01 |
| Epochs | 1000 |

Actual CLI output from a run with Python 3.13.5 and NumPy 2.3.5:

```text
Weight 1: 2
Weight 2: -3
Bias: 1

--- Regression Equation ---
y = 1 + 2 * x1 - 3 * x2

--- Training Set Evaluation ---
MSE:  9.9133246e-18
RMSE: 3.1485433e-09
MAE:  2.5244508e-09
R-squared: 1
```

For the feature vector `10 5`, the displayed prediction is `6`. Values are rounded for display, and floating-point results may vary across environments.

This example demonstrates recovery of a simple linear relationship; it is not a benchmark of performance on unseen real-world data.

## Current Limitations

- Training data is entered manually; CSV and Excel import are not yet implemented.
- Model parameters are stored in memory only, with no serialization or persistence.
- Training uses fixed-step batch gradient descent with no regularization or automatic early stopping.
- The applications do not automatically split training and validation datasets.
- The loss chart is drawn after successful training; progress and current loss are reported during training.
- GUI cancellation is cooperative and cannot immediately interrupt a NumPy operation already in progress.
- Extreme input magnitudes, ill-conditioned matrices, or insufficient iterations may reduce numerical accuracy.
- The model is not designed for simultaneous mutation by multiple threads.

## Future Development

Potential extensions include dataset import, independent validation datasets, regularized regression, alternative optimization methods, model persistence, and automated regression tests.
