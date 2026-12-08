import numpy as np

class LinearRegression:

    #Initialize model parameters
    #初始化模型参数
    def __init__(
        self,
        n_features: int,
        learning_rate: float = 0.01,
        epochs: int = 1000
    ):

        #Validate model configuration
        #验证模型配置
        if (
            isinstance(n_features, (bool, np.bool_))
            or not isinstance(n_features, (int, np.integer))
            or n_features <= 0
        ):
            raise ValueError(
                "Number of features must be a positive integer."
            )

        if (
            isinstance(epochs, (bool, np.bool_))
            or not isinstance(epochs, (int, np.integer))
            or epochs <= 0
        ):
            raise ValueError(
                "Epochs must be a positive integer."
            )

        if (
            isinstance(learning_rate, (bool, np.bool_))
            or not isinstance(
                learning_rate,
                (int, float, np.integer, np.floating)
            )
        ):
            raise ValueError(
                "Learning rate must be a positive finite number."
            )

        learning_rate = float(learning_rate)

        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError(
                "Learning rate must be a positive finite number."
            )

        #Store model configuration
        #保存模型配置
        self.n_features = int(n_features)
        self.learning_rate = learning_rate
        self.epochs = int(epochs)

        #Initialize weights and bias
        #初始化权重和偏置
        self.weights = np.zeros(self.n_features, dtype=float)
        self.bias = 0.0

        #Initialize model training state
        #初始化模型训练状态
        self._is_trained = False
        self._loss_history: list[float] = []
     
    #Calculate model predictions
    #计算模型预测值
    def predict(
        self,
        X: np.ndarray
    ) -> np.ndarray:

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.ndim != 2:
            raise ValueError("Features must be a one- or two-dimensional array.")

        if X.shape[0] == 0 or X.shape[1] != self.n_features:
            raise ValueError("Invalid feature array shape.")

        if not np.all(np.isfinite(X)):
            raise ValueError("Features must contain only finite values.")

        with np.errstate(over="ignore",invalid="ignore"):
            predictions = X @ self.weights + self.bias

        if not np.all(np.isfinite(predictions)):
            raise ValueError("Prediction produced non-finite values.")

        return predictions

    #Calculate mean squared error
    #计算均方误差
    def loss(
        self,
        y: np.ndarray,
        predictions: np.ndarray
    ) -> float:

        y = np.asarray(y, dtype=float)
        predictions = np.asarray(predictions, dtype=float)

        if y.ndim != 1 or predictions.ndim != 1:
            raise ValueError("Inputs must be one dimensional.")

        if y.shape != predictions.shape or y.size == 0:
            raise ValueError("Invalid input shape.")

        if not np.all(np.isfinite(y)) or not np.all(np.isfinite(predictions)):
            raise ValueError("Inputs must contain finite values.")

        with np.errstate(over="ignore", invalid="ignore"):
            errors = predictions - y
            squared_errors = errors ** 2
            loss = np.mean(squared_errors)
        
        if not np.isfinite(loss):
            raise ValueError("Loss calculation produced a non-finite value.")
        
        return float(loss)

    #Calculate gradients of weights and bias
    #计算权重和偏置的梯度
    def compute_gradients(
        self,
        X: np.ndarray,
        Y: np.ndarray
    ) -> tuple[np.ndarray, float]:

        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)

        if X.ndim != 2 or Y.ndim != 1:
            raise ValueError("Invalid input dimensions.")

        if X.shape[0] != Y.size or Y.size == 0:
            raise ValueError("Invalid number of samples.")

        if X.shape[1] != self.n_features:
            raise ValueError("Invalid number of features.")

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
            raise ValueError("Inputs must contain finite values.")

        m = X.shape[0]
        predictions = self.predict(X)

        with np.errstate(over="ignore", invalid="ignore"):
            errors = predictions - Y
            dw = (2.0 / m) * (X.T @ errors)
            db = (2.0 / m) * np.sum(errors)

        if not np.all(np.isfinite(dw)) or not np.isfinite(db):
            raise ValueError("Gradient calculation produced non-finite values.")

        return dw, float(db)

    #Update model parameters using gradient descent
    #使用梯度下降更新模型参数
    def gradient_descent(
        self,
        dw: np.ndarray,
        db: float
    ) -> None:

        #Validate gradient values
        #验证梯度数值
        dw = np.asarray(dw, dtype=float)

        if dw.shape != self.weights.shape:
            raise ValueError("Invalid weight gradient shape.")

        if not np.all(np.isfinite(dw)) or not np.isfinite(db):
            raise ValueError("Gradients must contain only finite values.")

        #Calculate updated model parameters
        #计算更新后的模型参数
        with np.errstate(over="ignore", invalid="ignore"):
            new_weights = self.weights - self.learning_rate * dw
            new_bias = self.bias - self.learning_rate * db

        #Validate updated parameters
        #验证更新后的模型参数
        if not np.all(np.isfinite(new_weights)) or not np.isfinite(new_bias):
            raise ValueError("Gradient descent produced non-finite parameters.")

        #Update model parameters
        #更新模型参数
        self.weights = new_weights
        self.bias = float(new_bias)

    #Standardize input features
    #标准化输入特征
    def standardize(
        self,
        X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

        #Validate input features
        #验证输入特征
        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("Features must be a two-dimensional array.")

        if X.shape[0] == 0:
            raise ValueError("Training data must not be empty.")

        if X.shape[1] != self.n_features:
            raise ValueError("Invalid number of features.")

        if not np.all(np.isfinite(X)):
            raise ValueError("Features must contain only finite values.")

        #Calculate feature means and standard deviations
        #计算特征平均值和标准差
        with np.errstate(over="ignore", invalid="ignore"):
            means = np.mean(X, axis=0)
            scales = np.std(X, axis=0)

        if not np.all(np.isfinite(means)):
            raise ValueError("Feature means contain non-finite values.")

        if not np.all(np.isfinite(scales)):
            raise ValueError("Feature scales contain non-finite values.")

        #Prevent division by zero
        #防止除以零
        scales = np.where(scales == 0, 1.0, scales)

        #Standardize feature values
        #标准化特征数值
        with np.errstate(over="ignore", invalid="ignore"):
            X_scaled = (X - means) / scales

        if not np.all(np.isfinite(X_scaled)):
            raise ValueError("Standardization produced non-finite values.")

        return X_scaled, means, scales
