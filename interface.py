import numpy as np

from Linear_regression import LinearRegression

class LinearRegressionInterface(LinearRegression):

    #Get trained model parameters
    #获取训练后的模型参数
    def get_parameters(self) -> tuple[np.ndarray, float]:

        if not self._is_trained:
            raise ValueError("The model has not been trained.")

        return self.weights.copy(), float(self.bias)

    #Get training loss history
    #获取训练损失历史
    def get_loss_history(self) -> list[float]:

        return self._loss_history.copy()

    #Get the regression equation
    #获取回归方程
    def get_equation(self) -> str:

        weights, bias = self.get_parameters()
        equation = f"y = {bias:.8g}"

        for i, weight in enumerate(weights, start=1):

            sign = "+" if weight >= 0 else "-"
            equation += f" {sign} {abs(weight):.8g} * x{i}"

        return equation

    #Get model training status
    #获取模型训练状态
    def is_trained(self) -> bool:

        return self._is_trained

    #Reset model parameters and training state
    #重置模型参数及训练状态
    def reset(self) -> None:

        self.weights = np.zeros(self.n_features, dtype=float)
        self.bias = 0.0
        self._loss_history = []
        self._is_trained = False
