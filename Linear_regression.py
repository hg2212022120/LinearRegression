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

    #Train the linear regression model
    #训练线性回归模型
    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        progress_callback=None,
        cancel_callback=None
    ) -> None:

        #Validate callback functions
        #验证回调函数
        if progress_callback is not None and not callable(progress_callback):
            raise ValueError("Invalid progress callback.")

        if cancel_callback is not None and not callable(cancel_callback):
            raise ValueError("Invalid cancellation callback.")

        #Convert training data
        #转换训练数据
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)

        #Standardize input features
        #标准化输入特征
        X_scaled, means, scales = self.standardize(X)

        #Validate target values
        #验证目标值
        if Y.ndim != 1:
            raise ValueError("Target values must be one-dimensional.")

        if X_scaled.shape[0] != Y.size:
            raise ValueError("Invalid number of target values.")

        if not np.all(np.isfinite(Y)):
            raise ValueError("Target values must contain only finite values.")

        #Create an independent training model
        #创建独立的训练模型
        training_model =  LinearRegression(
            n_features=self.n_features,
            learning_rate=self.learning_rate,
            epochs=self.epochs
        )

        #Calculate the stable learning rate limit
        #计算稳定学习率上限
        m = X_scaled.shape[0]

        design_matrix = np.column_stack((X_scaled, np.ones(m)))

        try:
            spectral_norm = np.linalg.norm(design_matrix, ord=2)
        except np.linalg.LinAlgError:
            raise ValueError(
                "Unable to calculate the learning rate limit."
            ) from None

        curvature = np.square(spectral_norm / np.sqrt(m))

        if not np.isfinite(curvature) or curvature <= 0:
            raise ValueError("Invalid training matrix curvature.")

        max_learning_rate = 1.0 / curvature

        if training_model.learning_rate >= max_learning_rate:
            raise ValueError(
                f"Learning rate must be less than "
                f"{max_learning_rate:.8g} for this dataset."
            )

        #Initialize training loss history
        #初始化训练损失历史记录
        loss_history: list[float] = []

        #Train the model using batch gradient descent
        #使用批量梯度下降训练模型
        for epoch in range(training_model.epochs):

            #Check cancellation request
            #检查取消训练请求
            if cancel_callback is not None and cancel_callback():
                raise InterruptedError("Training cancelled.")

            #Calculate gradients
            #计算梯度
            dw, db = training_model.compute_gradients(
                X_scaled,
                Y
            )

            #Update model parameters
            #更新模型参数
            training_model.gradient_descent(dw, db)

            #Calculate current training loss
            #计算当前训练损失
            predictions = training_model.predict(X_scaled)

            current_loss = training_model.loss(
                Y,
                predictions
            )

            #Record training loss
            #记录训练损失
            loss_history.append(current_loss)

            #Report training progress
            #报告训练进度
            if progress_callback is not None:
                progress_callback(
                    epoch + 1,
                    training_model.epochs,
                    current_loss
                )

        #Restore parameters to the original feature scale
        #将模型参数恢复到原始特征尺度
        with np.errstate(over="ignore", invalid="ignore"):
            restored_weights = training_model.weights / scales

            restored_bias = (
                training_model.bias - means @ restored_weights
            )

        #Validate restored model parameters
        #验证还原后的模型参数
        if ( 
            not np.all(np.isfinite(restored_weights))
            or not np.isfinite(restored_bias)
        ):
            raise ValueError(
                "Parameter restoration produced non-finite values."
            )

        training_model.weights = restored_weights
        training_model.bias = float(restored_bias)
        training_model.loss(
            Y,
            training_model.predict(X)
        )

        #Check final cancellation request
        #检查最终取消的训练请求
        if cancel_callback is not None and cancel_callback():
            raise InterruptedError("Training cancelled.")

        #Save trained model parameters
        #保存完整训练模型
        self.weights = restored_weights
        self.bias = float(restored_bias)

        #Save training history and model status
        #保存训练历史以及模型状态
        self._loss_history = loss_history
        self._is_trained = True

    #Evaluate model performance
    #评价模型性能
    def evaluate(
        self,
        X: np.ndarray,
        Y: np.ndarray
    ) -> dict[str, float | None]:

        #Check model training status
        #检查模型训练状态
        if not self._is_trained:
            raise ValueError("The model has not been trained.")

        #Calculate predictions and mean squared error
        #计算预测值以及均方误差
        Y = np.asarray(Y, dtype=float)
        predictions = self.predict(X)
        mse = self.loss(Y, predictions)

        #Calculate root mean squared error and mean absolute error
        #计算均方根误差和平均绝对误差
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(predictions - Y)))

        #Calculate the coefficient of determination
        #计算决定系数
        r2 = None

        if Y.size > 1 and not np.all(Y == Y[0]):

            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                target_variance = np.mean((Y - np.mean(Y)) ** 2)

                if not np.isfinite(target_variance) or target_variance <= 0:
                    raise ValueError("Unable to calculate target variance.")

                r2 = float(1.0 - mse / target_variance)

            if not np.isfinite(r2):
                raise ValueError("R-squared calculation produced a non-finite value.")

        #Return model evaluation metrics
        #返回模型评价指标
        return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}
