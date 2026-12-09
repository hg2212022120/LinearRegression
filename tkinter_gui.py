import queue
import threading
import tkinter as tk

from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import numpy as np

from interface import LinearRegressionInterface


class LinearRegressionApp:

    # Initialize application state
    # 初始化应用程序状态
    def __init__(self, root: tk.Tk):

        self.root = root
        self.root.title("Linear Regression Analyzer")
        self.root.geometry("1040x760")
        self.root.minsize(850, 650)

        self.model = None
        self.loss_history = []
        self.messages = queue.Queue()
        self.cancel_event = threading.Event()
        self.training = False
        self.closing = False

        self.features = tk.StringVar(value="2")
        self.learning_rate = tk.StringVar(value="0.01")
        self.epochs = tk.StringVar(value="1000")
        self.prediction_input = tk.StringVar()
        self.prediction_result = tk.StringVar(value="Prediction: N/A")
        self.status = tk.StringVar(value="Ready. Model not trained.")
        self.progress = tk.DoubleVar(value=0.0)

        self.create_widgets()
        self.set_training_state(False)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(50, self.poll_messages)

    # Create graphical interface widgets
    # 创建图形界面控件
    def create_widgets(self) -> None:

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        frame = ttk.Frame(self.root, padding=12)
        frame.grid(row=0, column=0, sticky="nsew")
        frame.columnconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(1, weight=1)
        frame.rowconfigure(2, weight=1)

        configuration = ttk.LabelFrame(frame, text="Model Configuration", padding=8)
        configuration.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))

        self.configuration_entries = []

        for i, (label, variable) in enumerate((
            ("Features", self.features),
            ("Learning Rate", self.learning_rate),
            ("Epochs", self.epochs)
        )):
            ttk.Label(configuration, text=label).grid(row=0, column=2 * i, padx=4)
            entry = ttk.Entry(configuration, textvariable=variable, width=12)
            entry.grid(row=0, column=2 * i + 1, padx=4)
            self.configuration_entries.append(entry)

        data_frame = ttk.LabelFrame(frame, text="Training Data", padding=8)
        data_frame.grid(row=1, column=0, sticky="nsew", padx=(0, 4), pady=(0, 8))
        data_frame.columnconfigure(0, weight=1)
        data_frame.rowconfigure(1, weight=1)

        ttk.Label(
            data_frame,
            text="One sample per line: features followed by target.\nUse spaces or commas between values."
        ).grid(row=0, column=0, sticky="w", pady=(0, 6))

        self.data_text = ScrolledText(data_frame, width=35, height=8, wrap="none")
        self.data_text.grid(row=1, column=0, sticky="nsew")

        actions = ttk.Frame(data_frame)
        actions.grid(row=2, column=0, sticky="ew", pady=(8, 0))

        self.train_button = ttk.Button(actions, text="Train Model", command=self.start_training)
        self.train_button.pack(side="left", padx=(0, 4))
        self.cancel_button = ttk.Button(actions, text="Cancel", command=self.cancel_training)
        self.cancel_button.pack(side="left", padx=(0, 4))
        self.reset_button = ttk.Button(actions, text="Reset Model", command=self.reset_model)
        self.reset_button.pack(side="left")

        result_frame = ttk.LabelFrame(frame, text="Model Results", padding=8)
        result_frame.grid(row=1, column=1, sticky="nsew", padx=(4, 0), pady=(0, 8))
        result_frame.columnconfigure(0, weight=1)
        result_frame.rowconfigure(0, weight=1)

        self.result_text = ScrolledText(result_frame, width=35, height=8, wrap="word", state="disabled")
        self.result_text.grid(row=0, column=0, sticky="nsew")

        chart_frame = ttk.LabelFrame(frame, text="Training Loss (MSE)", padding=8)
        chart_frame.grid(row=2, column=0, columnspan=2, sticky="nsew", pady=(0, 8))
        chart_frame.columnconfigure(0, weight=1)
        chart_frame.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(chart_frame, background="white", height=180, highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self.plot_loss_curve)

        prediction_frame = ttk.LabelFrame(frame, text="Model Prediction", padding=8)
        prediction_frame.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        prediction_frame.columnconfigure(1, weight=1)

        ttk.Label(prediction_frame, text="Input Features:").grid(row=0, column=0, padx=(0, 8))
        self.prediction_entry = ttk.Entry(prediction_frame, textvariable=self.prediction_input)
        self.prediction_entry.grid(row=0, column=1, sticky="ew")
        self.predict_button = ttk.Button(prediction_frame, text="Predict", command=self.predict)
        self.predict_button.grid(row=0, column=2, padx=(8, 0))
        ttk.Label(prediction_frame, textvariable=self.prediction_result, wraplength=760).grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(6, 0)
        )

        ttk.Progressbar(frame, variable=self.progress, maximum=100).grid(
            row=4, column=0, columnspan=2, sticky="ew"
        )
        ttk.Label(frame, textvariable=self.status, wraplength=800).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(4, 0)
        )

    # Enable or disable controls during training
    # 根据训练状态启用或禁用控件
    def set_training_state(self, training: bool) -> None:

        self.training = training
        state = "disabled" if training else "normal"
        trained = self.model is not None and self.model.is_trained()
        prediction_state = "normal" if trained and not training else "disabled"

        for entry in self.configuration_entries:
            entry.configure(state=state)

        self.data_text.configure(state=state)
        self.train_button.configure(state=state)
        self.cancel_button.configure(state="normal" if training else "disabled")
        self.reset_button.configure(state=prediction_state)
        self.prediction_entry.configure(state=prediction_state)
        self.predict_button.configure(state=prediction_state)

    # Read configuration and training samples
    # 读取模型配置与训练样本
    def read_training_data(self) -> tuple[LinearRegressionInterface, np.ndarray, np.ndarray]:

        model = LinearRegressionInterface(
            n_features=int(self.features.get()),
            learning_rate=float(self.learning_rate.get()),
            epochs=int(self.epochs.get())
        )

        rows = []

        for number, line in enumerate(self.data_text.get("1.0", "end-1c").splitlines(), start=1):
            if not line.strip():
                continue

            try:
                values = np.asarray(line.replace(",", " ").split(), dtype=float)
            except ValueError:
                raise ValueError(f"Line {number}: Invalid numeric input.") from None

            if values.size != model.n_features + 1:
                raise ValueError(f"Line {number}: Expected {model.n_features + 1} values.")

            if not np.all(np.isfinite(values)):
                raise ValueError(f"Line {number}: All values must be finite.")

            rows.append(values)

        if not rows:
            raise ValueError("Training data must not be empty.")

        data = np.asarray(rows, dtype=float)
        return model, data[:, :-1], data[:, -1]

    # Start training in a separate worker thread
    # 在独立工作线程中启动训练
    def start_training(self) -> None:

        if self.training or self.closing:
            return

        try:
            model, X, Y = self.read_training_data()
        except (ValueError, OverflowError) as error:
            messagebox.showerror("Invalid Input", str(error), parent=self.root)
            return

        self.cancel_event.clear()
        self.progress.set(0.0)
        self.status.set("Training model...")
        self.set_training_state(True)

        worker = threading.Thread(target=self.train_worker, args=(model, X, Y))

        try:
            worker.start()
        except RuntimeError as error:
            self.set_training_state(False)
            self.status.set("Unable to start training.")
            messagebox.showerror("Training Error", str(error), parent=self.root)

    # Execute training without accessing Tkinter widgets
    # 执行训练且不直接访问Tkinter控件
    def train_worker(self, model: LinearRegressionInterface, X: np.ndarray, Y: np.ndarray) -> None:

        try:
            model.fit(
                X, Y,
                progress_callback=self.update_progress,
                cancel_callback=self.cancel_event.is_set
            )
            metrics = model.evaluate(X, Y)

            if self.cancel_event.is_set():
                raise InterruptedError("Training cancelled.")

            self.messages.put(("success", (model, metrics, X.shape[0])))

        except InterruptedError:
            self.messages.put(("cancelled", None))
        except Exception as error:
            self.messages.put(("error", str(error)))

    # Send throttled progress messages to the main thread
    # 限制进度消息频率并发送至主线程
    def update_progress(self, epoch: int, total_epochs: int, loss: float) -> None:

        interval = max(1, (total_epochs + 99) // 100)

        if epoch == 1 or epoch == total_epochs or epoch % interval == 0:
            self.messages.put(("progress", (epoch, total_epochs, loss)))

    # Process worker messages on the Tkinter main thread
    # 在Tkinter主线程中处理工作线程消息
    def poll_messages(self) -> None:

        while True:
            try:
                kind, payload = self.messages.get_nowait()
            except queue.Empty:
                break

            if kind == "progress":
                if not self.cancel_event.is_set():
                    epoch, total, loss = payload
                    self.progress.set(epoch / total * 100)
                    self.status.set(f"Epoch {epoch}/{total} | Loss: {loss:.8g}")
                continue

            if self.closing:
                self.root.destroy()
                return

            if kind == "success" and not self.cancel_event.is_set():
                self.model, metrics, n_samples = payload
                self.loss_history = self.model.get_loss_history()
                self.display_results(metrics, n_samples)
                self.plot_loss_curve()
                self.prediction_result.set("Prediction: N/A")
                self.progress.set(100.0)
                self.status.set("Training completed successfully.")
            elif kind == "cancelled" or self.cancel_event.is_set():
                self.status.set("Training cancelled. Previous model retained if available.")
            else:
                self.status.set("Training failed. Previous model retained if available.")
                messagebox.showerror("Training Error", payload, parent=self.root)

            self.set_training_state(False)

        self.root.after(50, self.poll_messages)

    # Request cooperative training cancellation
    # 请求协作式取消训练
    def cancel_training(self) -> None:

        if self.training:
            self.cancel_event.set()
            self.cancel_button.configure(state="disabled")
            self.status.set("Cancelling training...")

    # Display model parameters and evaluation metrics
    # 显示模型参数与评价指标
    def display_results(self, metrics: dict[str, float | None], n_samples: int) -> None:

        weights, bias = self.model.get_parameters()
        lines = [
            f"Features: {self.model.n_features}",
            f"Samples: {n_samples}",
            f"Learning Rate: {self.model.learning_rate:.8g}",
            f"Epochs: {self.model.epochs}",
            "", "Model Parameters"
        ]

        for i, weight in enumerate(weights, start=1):
            lines.append(f"Weight {i}: {weight:.8g}")

        lines.extend([
            f"Bias: {bias:.8g}",
            "", "Regression Equation", self.model.get_equation(),
            "", "Training Set Evaluation",
            f"MSE: {metrics['mse']:.8g}",
            f"RMSE: {metrics['rmse']:.8g}",
            f"MAE: {metrics['mae']:.8g}",
            "R-squared: N/A" if metrics["r2"] is None else f"R-squared: {metrics['r2']:.8g}"
        ])

        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", "\n".join(lines))
        self.result_text.configure(state="disabled")

    # Draw the training loss curve using Tkinter Canvas
    # 使用Tkinter Canvas绘制训练损失曲线
    def plot_loss_curve(self, event=None) -> None:

        self.canvas.delete("all")
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()

        if width < 120 or height < 80:
            return

        if not self.loss_history:
            self.canvas.create_text(width / 2, height / 2, text="No training history available.", fill="#666666")
            return

        left, right = 76, width - 18
        top, bottom = 16, height - 34
        count = len(self.loss_history)
        maximum = max(self.loss_history) or 1.0

        for i in range(5):
            ratio = i / 4
            y = bottom - ratio * (bottom - top)
            self.canvas.create_line(left, y, right, y, fill="#dddddd")
            self.canvas.create_text(left - 8, y, text=f"{maximum * ratio:.3g}", anchor="e")

        self.canvas.create_line(left, top, left, bottom, right, bottom)
        self.canvas.create_text(left, bottom + 12, text="1", anchor="w")
        if count > 1:
            self.canvas.create_text(right, bottom + 12, text=str(count), anchor="e")
        self.canvas.create_text((left + right) / 2, bottom + 23, text="Epoch")

        indices = np.linspace(0, count - 1, min(count, 1000), dtype=int)
        points = []

        for index in indices:
            x = left + int(index) / max(1, count - 1) * (right - left)
            y = bottom - self.loss_history[index] / maximum * (bottom - top)
            points.extend((x, y))

        if len(points) == 2:
            x, y = points
            self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#2563eb", outline="")
        else:
            self.canvas.create_line(*points, fill="#2563eb", width=2)

    # Predict a value using the trained model
    # 使用已训练模型预测数值
    def predict(self) -> None:

        if self.training or self.model is None or not self.model.is_trained():
            return

        try:
            values = np.asarray(self.prediction_input.get().replace(",", " ").split(), dtype=float)
            prediction = self.model.predict(values)
            self.prediction_result.set(f"Prediction: {prediction[0]:.8g}")
        except ValueError as error:
            self.prediction_result.set("Prediction: N/A")
            messagebox.showerror("Prediction Error", str(error), parent=self.root)

    # Reset the current model and displayed results
    # 重置当前模型与显示结果
    def reset_model(self) -> None:

        if self.training or self.model is None:
            return

        if not messagebox.askyesno("Reset Model", "Reset the current model?", parent=self.root):
            return

        self.model.reset()
        self.loss_history = []
        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.configure(state="disabled")
        self.prediction_input.set("")
        self.prediction_result.set("Prediction: N/A")
        self.progress.set(0.0)
        self.status.set("Model reset successfully.")
        self.plot_loss_curve()
        self.set_training_state(False)

    # Close the application safely
    # 安全关闭应用程序
    def close(self) -> None:

        if self.training:
            self.closing = True
            self.cancel_training()
            self.status.set("Closing after training stops...")
        else:
            self.root.destroy()


# Run the graphical application
# 运行图形界面应用程序
def main() -> None:

    root = tk.Tk()
    LinearRegressionApp(root)
    root.mainloop()


# Application entry point
# 程序入口
if __name__ == "__main__":
    main()
