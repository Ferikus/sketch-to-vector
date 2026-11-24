import tkinter as tk
from tkinter import filedialog, ttk
import numpy as np
import matplotlib.pyplot as plt

from vectorizer import process_image

MAX_ERROR = 8
MIN_SKETCH_LENGTH = 5


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sketch to Vector")
        self.geometry("950x560")
        self.resizable(False, False)

        self.img_path = tk.StringVar(value="")
        self.optimizers = []

        # left frame
        left_frame = ttk.Frame(self)
        left_frame.pack(side="left", fill="both", expand=True)

        # file load frame
        file_frame = ttk.LabelFrame(left_frame, text="Sketch Image", padding=10)
        file_frame.pack(fill="x", padx=10, pady=5)

        ttk.Entry(file_frame, textvariable=self.img_path, width=42).pack(side="left", padx=5)
        ttk.Button(file_frame, text="Browse", command=self.browse_file).pack(side="left")

        # parameters frame
        params_frame = ttk.LabelFrame(left_frame, text="Parameters", padding=10)
        params_frame.pack(fill="x", padx=10, pady=5)

        self.max_err_var = tk.DoubleVar(value=MAX_ERROR)
        self.min_len_var = tk.IntVar(value=MIN_SKETCH_LENGTH)
        self.r_var = tk.DoubleVar(value=2.5)
        self.eps_var = tk.DoubleVar(value=0.05)
        self.max_iter_var = tk.IntVar(value=500)

        params = [
            ("Max fitting error:", self.max_err_var),
            ("Min sketch segment length:", self.min_len_var),
            ("Strongin reliability:", self.r_var),
            ("Strongin precision:", self.eps_var),
            ("Strongin max iterations:", self.max_iter_var)
        ]

        for i, (label_text, var) in enumerate(params):
            ttk.Label(params_frame, text=label_text).grid(row=i, column=0, sticky="w", pady=2)
            ttk.Entry(params_frame, textvariable=var, width=10).grid(row=i, column=1, sticky="e", padx=10, pady=2)

        # button run
        btn_run = ttk.Button(left_frame, text="Run vectorization", command=self.run)
        btn_run.pack(fill="x", padx=10, pady=10)

        # logs frame
        out_frame = ttk.LabelFrame(left_frame, text="Logs", padding=10)
        out_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.log_text = tk.Text(out_frame, height=10, width=30, state="disabled")
        self.log_text.pack(fill="both", expand=True)

        # right frame
        right_frame = ttk.Frame(self)
        right_frame.pack(fill="both", expand=True, side="right")

        # table
        columns = ("number", "best_x", "best_z", "accuracy", "iters_used")
        column_names = ("Number", "Minimum point", "Minimum value", "Accuracy", "Iterations used")
        self.table = ttk.Treeview(right_frame, columns=columns, show="headings")
        for column, column_name in zip(columns, column_names):
            self.table.heading(column, text=column_name)
            self.table.column(column, width=100)

        vsb = ttk.Scrollbar(right_frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=vsb.set)

        vsb.pack(side="right", fill="y")
        self.table.pack(fill="both", expand=True, padx=10, pady=5)

        # plot button
        btn_plot = ttk.Button(right_frame, text="Plot metrics", command=self.plot_metrics)
        btn_plot.pack(fill="x", padx=10, pady=5)

    def browse_file(self):
        filename = filedialog.askopenfilename(filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")])
        if filename:
            self.img_path.set(filename)

    def log(self, message):
        self.log_text.config(state="normal")
        self.log_text.insert("end", message + "\n")
        self.log_text.see("end")
        self.log_text.config(state="disabled")
        self.update()

    def run(self):
        self.log_text.config(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.config(state="disabled")

        process_image(
            img_path=self.img_path.get(),
            max_error=self.max_err_var.get(),
            min_sketch_len=self.min_len_var.get(),
            r=self.r_var.get(),
            eps=self.eps_var.get(),
            max_iter=self.max_iter_var.get(),
            log_fn=self.log,
            table=self.table,
            optimizers=self.optimizers
        )

    def plot_metrics(self):
        # check selection
        selected = self.table.selection()
        if not selected:
            tk.messagebox.showwarning("Warning", "Please select a row in the table first.")
            return

        item = self.table.item(selected[0])
        idx = int(item["values"][0]) - 1

        opt = self.optimizers[idx]

        history_z = np.array(opt.history_z)
        history_x = np.array(opt.history_x)
        iters = np.arange(len(history_z))
        best_so_far = np.minimum.accumulate(history_z)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        fig.canvas.manager.set_window_title(f"Convergence - Curve #{idx + 1}")

        # convergence plot
        ax1.plot(iters, best_so_far, color="blue", linewidth=2, label="Best error")
        ax1.scatter(iters, history_z, color="red", s=15, label="Tried points")
        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("Error")
        ax1.set_title(f"Convergence #{idx + 1}")
        ax1.grid(True, linestyle="--", alpha=0.6)
        ax1.legend()

        # parameter exploration
        ax2.scatter(history_x, history_z, c=iters, cmap="viridis", s=25, edgecolors="none")
        ax2.axvline(opt.best_x, color="green", linestyle="--", label=f"Best alpha = {opt.best_x:.2f}")
        ax2.set_xlabel("Parameter alpha")
        ax2.set_ylabel("Error")
        ax2.set_title("Explored Parameter Space")
        ax2.grid(True, linestyle="--", alpha=0.6)
        ax2.legend()

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    app = App()
    app.mainloop()
