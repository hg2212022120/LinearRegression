import numpy as np

from interface import LinearRegressionInterface

# Input model configuration
# 输入模型配置
def input_configuration() -> LinearRegressionInterface:

    while True:

        try:
            print("\n--- Model Configuration ---")

            n_features = int(input("Number of features: "))

            learning_rate = float(
                input("Learning rate [0.01]: ").strip() or "0.01"
            )

            epochs = int(
                input("Epochs [1000]: ").strip() or "1000"
            )

            return LinearRegressionInterface(
                n_features=n_features,
                learning_rate=learning_rate,
                epochs=epochs
            )

        except ValueError as error:
            print(f"Error: {error}")
            print("Please enter valid model configuration.")


# Input training data
# 输入训练数据
def input_data(
    model: LinearRegressionInterface
) -> tuple[np.ndarray, np.ndarray]:

    print("\n--- Training Data ---")

    # Input the number of training samples
    # 输入训练样本数量
    while True:

        try:
            n_samples = int(input("Number of samples: "))

            if n_samples <= 0:
                raise ValueError(
                    "Number of samples must be a positive integer."
                )

            break

        except ValueError as error:
            print(f"Error: {error}")

    # Initialize training data containers
    # 初始化训练数据容器
    X = []
    Y = []

    print(
        f"\nEnter {model.n_features} feature values "
        f"followed by one target value."
    )

    print("Separate values with spaces or commas.")

    # Input each training sample
    # 输入每个训练样本
    for i in range(n_samples):

        while True:

            try:
                raw_input = input(
                    f"Sample {i + 1}/{n_samples}: "
                )

                values = np.asarray(
                    raw_input.replace(",", " ").split(),
                    dtype=float
                )

                if values.size != model.n_features + 1:
                    raise ValueError(
                        f"Expected {model.n_features + 1} values."
                    )

                if not np.all(np.isfinite(values)):
                    raise ValueError(
                        "All values must be finite numbers."
                    )

                X.append(values[:-1])
                Y.append(float(values[-1]))

                break

            except ValueError as error:
                print(f"Error: {error}")

    # Convert training data to NumPy arrays
    # 将训练数据转换为NumPy数组
    return (
        np.asarray(X, dtype=float),
        np.asarray(Y, dtype=float)
    )


# Display model training progress
# 显示模型训练进度
def display_progress(
    epoch: int,
    total_epochs: int,
    current_loss: float
) -> None:

    # Calculate the progress display interval
    # 计算进度显示间隔
    interval = max(1, (total_epochs + 9) // 10)

    if (
        epoch == 1
        or epoch == total_epochs
        or epoch % interval == 0
    ):
        progress = epoch / total_epochs * 100

        print(
            f"Epoch {epoch}/{total_epochs} | "
            f"Progress: {progress:.1f}% | "
            f"Loss: {current_loss:.8g}"
        )


# Display model training results
# 显示模型训练结果
def display_results(
    model: LinearRegressionInterface,
    X: np.ndarray,
    Y: np.ndarray
) -> None:

    # Retrieve model parameters and evaluation metrics
    # 获取模型参数及评价指标
    weights, bias = model.get_parameters()
    metrics = model.evaluate(X, Y)
    loss_history = model.get_loss_history()

    # Display model configuration
    # 显示模型配置
    print("\n--- Model Information ---")

    print(f"Number of features: {model.n_features}")
    print(f"Number of samples: {X.shape[0]}")
    print(f"Learning rate: {model.learning_rate:.8g}")
    print(f"Epochs: {model.epochs}")

    # Display trained model parameters
    # 显示训练后的模型参数
    print("\n--- Model Parameters ---")

    for i, weight in enumerate(weights, start=1):

        print(f"Weight {i}: {weight:.8g}")

    print(f"Bias: {bias:.8g}")

    # Display the regression equation
    # 显示回归方程
    print("\n--- Regression Equation ---")

    print(model.get_equation())

    # Display model evaluation metrics
    # 显示模型评价指标
    print("\n--- Training Set Evaluation ---")

    print(f"MSE:  {metrics['mse']:.8g}")
    print(f"RMSE: {metrics['rmse']:.8g}")
    print(f"MAE:  {metrics['mae']:.8g}")

    if metrics["r2"] is None:
        print("R-squared: N/A")
    else:
        print(f"R-squared: {metrics['r2']:.8g}")

    # Display training loss information
    # 显示训练损失信息
    if loss_history:

        print("\n--- Training Loss ---")

        print(f"First Epoch Loss: {loss_history[0]:.8g}")
        print(f"Final Epoch Loss: {loss_history[-1]:.8g}")


# Perform interactive predictions
# 执行交互式预测
def prediction_loop(
    model: LinearRegressionInterface
) -> None:

    # Check model training status
    # 检查模型训练状态
    if not model.is_trained():
        print("Error: The model has not been trained.")
        return

    print("\n--- Model Prediction ---")

    print(
        f"Enter {model.n_features} feature values."
    )

    print("Separate values with spaces or commas.")
    print("Press Enter without input to return to the main menu.")

    # Continuously accept prediction input
    # 连续接收预测输入
    while True:

        raw_input = input("\nInput features: ").strip()

        if not raw_input:
            break

        try:
            X = np.asarray(
                raw_input.replace(",", " ").split(),
                dtype=float
            )

            if X.size != model.n_features:
                raise ValueError(
                    f"Expected {model.n_features} feature values."
                )

            if not np.all(np.isfinite(X)):
                raise ValueError(
                    "All values must be finite numbers."
                )

            prediction = model.predict(X)

            print(f"Predicted value: {prediction[0]:.8g}")

        except ValueError as error:
            print(f"Error: {error}")


# Run the main console interface
# 运行主控制台界面
def main() -> None:

    # Initialize model and training data
    # 初始化模型及训练数据
    model = None
    X_train = None
    Y_train = None

    # Display the main menu
    # 显示主菜单
    while True:

        print("\n" + "=" * 48)
        print("          LINEAR REGRESSION ANALYZER")
        print("=" * 48)

        status = (
            "Trained"
            if model is not None and model.is_trained()
            else "Not Trained"
        )

        print(f"Model Status: {status}")

        print("\n1. Train Model")
        print("2. Predict")
        print("3. Model Information")
        print("4. Reset Model")
        print("0. Exit")

        try:
            choice = input("\nSelect an option: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nExiting program.")
            break

        try:

            # Train a new model
            # 训练新模型
            if choice == "1":

                new_model = input_configuration()

                new_X, new_Y = input_data(new_model)

                print("\n--- Model Training ---")
                print("Press Ctrl+C to cancel training.\n")

                new_model.fit(
                    new_X,
                    new_Y,
                    progress_callback=display_progress
                )

                # Save the successfully trained model
                # 保存成功训练的模型
                model = new_model
                X_train = new_X
                Y_train = new_Y

                print("\nTraining completed successfully.")

                display_results(
                    model,
                    X_train,
                    Y_train
                )

            # Perform model prediction
            # 执行模型预测
            elif choice == "2":

                if model is None or not model.is_trained():
                    print("Error: The model has not been trained.")
                else:
                    prediction_loop(model)

            # Display model information
            # 显示模型信息
            elif choice == "3":

                if model is None or not model.is_trained():
                    print("Error: The model has not been trained.")
                else:
                    display_results(
                        model,
                        X_train,
                        Y_train
                    )

            # Reset the current model
            # 重置当前模型
            elif choice == "4":

                if model is None:
                    print("Error: No model is available.")
                else:

                    confirmation = input(
                        "Reset the current model? [y/N]: "
                    ).strip().lower()

                    if confirmation == "y":

                        model.reset()
                        X_train = None
                        Y_train = None

                        print("Model reset successfully.")

                    else:
                        print("Reset cancelled.")

            # Exit the program
            # 退出程序
            elif choice == "0":

                print("Exiting program.")
                break

            # Handle invalid menu options
            # 处理无效菜单选项
            else:
                print("Error: Invalid menu option.")

        except ValueError as error:
            print(f"\nError: {error}")

        except InterruptedError:
            print("\nTraining cancelled.")

        except KeyboardInterrupt:
            print("\nOperation cancelled.")

        except EOFError:
            print("\nExiting program.")
            break


# Application entry point
# 程序入口
if __name__ == "__main__":
    main()
