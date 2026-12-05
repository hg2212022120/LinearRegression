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

        self.n_features = n_features
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = np.zeros(n_features)
        self.bias = 0.0
     
    #Calculate model predictions
    #计算模型预测值
    def predict(
        self,
        X: np.ndarray
    ) -> np.ndarray:

        predictions = X @ self.weights + self.bias

        return predictions

if __name__ == "__main__":

    #Create input data
    #创建输入数据
    X = np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ])

    #Initial the linear regression model
    #初始化线性回归模型
    model = LinearRegression(n_features=2)

    #Manually assign model parameters
    #手动设置模型
    model.weights = np.array([2.0, 3.0])
    model.bias = 1.0

    #Calculate predictions
    #计算预测结果
    predictions = model.predict(X)

    #Verify prediction results
    #验证计算结果
    np.testing.assert_allclose(
        predictions,
        [9.0, 19.0, 29.0]
    )

    #Display results
    #输出结果
    print("Features:", model.n_features)
    print("Weights:", model.weights)
    print("Bias", model.bias)
    print("Learning rate:", model.learning_rate)
    print("Epochs", model.epochs)
    print("Predictions:", predictions)
