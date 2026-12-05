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

if __name__ == "__main__":

    #Create a linear regression model
    #创建线性回归模型
    model = LinearRegression(n_features=3)

    #Display initialized parameters
    #输出初始化参数
    print("Features:", model.n_features)
    print("Weights:", model.weights)
    print("Bias", model.bias)
    print("Learning rate:", model.learning_rate)
    print("Epochs", model.epochs)
