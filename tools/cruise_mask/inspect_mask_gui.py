"""Interactive GUI for inspecting the common-altitude CPM-N-CMAPSS mask."""

import argparse
import threading
from pathlib import Path
from tkinter import messagebox

import customtkinter as ctk
import h5py
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

try:
    from .common_altitude import (
        DEFAULT_PROFILE,
        CommonAltitudeProfile,
        dataset_label,
        detect_common_altitude_mask,
        selected_dataset_paths,
    )
except ImportError:
    from common_altitude import (
        DEFAULT_PROFILE,
        CommonAltitudeProfile,
        dataset_label,
        detect_common_altitude_mask,
        selected_dataset_paths,
    )


DEFAULT_DATASET_DIR = Path("database")
DEFAULT_VARIABLES = {"W:Mach", "W:TRA", "W:T2"}
FIGURE_DPI = 110


def decode_names(values) -> list[str]:
    return list(np.asarray(values, dtype="U50"))


class SplitIndex:
    """Lightweight index for fast unit/cycle navigation in one dataset split."""

    def __init__(self, filepath, split: str):
        self.filepath = Path(filepath)
        self.split = split
        self.units = []
        self.cycles_by_unit = {}
        self.flight_class_by_cycle = {}
        self.row_range_by_cycle = {}
        self.variable_map = {}
        self._load()

    def _load(self) -> None:
        with h5py.File(self.filepath, "r") as hdf:
            a_var = decode_names(hdf["A_var"][()])
            unit_idx = a_var.index("unit")
            cycle_idx = a_var.index("cycle")
            fc_idx = a_var.index("Fc")
            a = hdf[f"A_{self.split}"][:]
            self.variable_map = self._load_variable_map(hdf)

        units = a[:, unit_idx].astype(int)
        cycles = a[:, cycle_idx].astype(int)
        flight_classes = a[:, fc_idx].astype(int)
        boundaries = np.r_[
            0,
            np.flatnonzero((units[1:] != units[:-1]) | (cycles[1:] != cycles[:-1])) + 1,
            len(a),
        ]

        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            unit = int(units[start])
            cycle = int(cycles[start])
            self.cycles_by_unit.setdefault(unit, []).append(cycle)
            self.row_range_by_cycle[(unit, cycle)] = (int(start), int(stop))
            self.flight_class_by_cycle[(unit, cycle)] = int(flight_classes[start])

        self.units = sorted(self.cycles_by_unit)

    def _load_variable_map(self, hdf) -> dict:
        variable_map = {}
        for group, var_key in [
            ("W", "W_var"),
            ("X_s", "X_s_var"),
            ("X_v", "X_v_var"),
            ("T", "T_var"),
        ]:
            if var_key not in hdf:
                continue
            for idx, name in enumerate(decode_names(hdf[var_key][()])):
                variable_map[f"{group}:{name}"] = (group, idx)
        if f"Y_{self.split}" in hdf:
            variable_map["Y:RUL"] = ("Y", 0)
        return variable_map

    def load_cycle(self, unit: int, cycle: int, variable_names: list[str]):
        start, stop = self.row_range_by_cycle[(unit, cycle)]
        flight_class = self.flight_class_by_cycle[(unit, cycle)]

        with h5py.File(self.filepath, "r") as hdf:
            w_var = decode_names(hdf["W_var"][()])
            alt_idx = w_var.index("alt")
            altitude = hdf[f"W_{self.split}"][start:stop, alt_idx].astype(np.float32)

            variables = {}
            for variable_name in variable_names:
                if variable_name == "W:alt" or variable_name not in self.variable_map:
                    continue
                group, idx = self.variable_map[variable_name]
                key = f"Y_{self.split}" if group == "Y" else f"{group}_{self.split}"
                variables[variable_name] = np.asarray(hdf[key][start:stop, idx], dtype=np.float32)

        cycle_df = pd.DataFrame(
            {
                "unit": np.full(stop - start, unit, dtype=np.int16),
                "cycle": np.full(stop - start, cycle, dtype=np.int16),
                "Fc": np.full(stop - start, flight_class, dtype=np.int8),
                "alt": altitude,
                "sample": np.arange(stop - start, dtype=np.int32),
            }
        )
        return cycle_df, variables


class CruiseMaskInspector(ctk.CTk):
    """CustomTkinter application for visual mask QA."""

    def __init__(self, dataset_dir=DEFAULT_DATASET_DIR):
        super().__init__()
        self.title("CruiseBench Common-Altitude Mask Inspector")
        self.geometry("1420x880")
        self.minsize(1100, 720)
        ctk.set_appearance_mode("Light")
        ctk.set_default_color_theme("blue")

        self.dataset_dir = Path(dataset_dir)
        self.dataset_paths = selected_dataset_paths(self.dataset_dir, None)
        self.dataset_labels = [dataset_label(path) for path in self.dataset_paths]
        self.dataset_by_label = dict(zip(self.dataset_labels, self.dataset_paths))

        self.split_index = None
        self.variable_checks = {}
        self.parameter_vars = {}
        self.current_figure = None
        self.canvas = None
        self.toolbar = None
        self.auto_plot_after_id = None
        self.plot_request_id = 0

        self._build_ui()
        if self.dataset_labels:
            self.dataset_var.set(self.dataset_labels[0])
            self.load_split_index_async()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.left_panel = ctk.CTkFrame(self, width=390)
        self.left_panel.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)
        self.left_panel.grid_propagate(False)
        self.left_panel.grid_columnconfigure(0, weight=1)
        self.left_panel.grid_rowconfigure(1, weight=1)

        self.top_controls = ctk.CTkFrame(self.left_panel)
        self.top_controls.grid(row=0, column=0, sticky="ew", padx=10, pady=10)
        self.sidebar = ctk.CTkScrollableFrame(self.left_panel, label_text="Common-Altitude Method")
        self.sidebar.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))

        self.plot_frame = ctk.CTkFrame(self)
        self.plot_frame.grid(row=0, column=1, sticky="nsew", padx=(0, 12), pady=12)
        self.plot_frame.grid_rowconfigure(1, weight=1)
        self.plot_frame.grid_columnconfigure(0, weight=1)

        self.status_var = ctk.StringVar(value="Ready")
        self.status_label = ctk.CTkLabel(self.plot_frame, textvariable=self.status_var, anchor="w")
        self.status_label.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 0))
        self.figure_frame = ctk.CTkFrame(self.plot_frame)
        self.figure_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)
        self.figure_frame.grid_rowconfigure(0, weight=1)
        self.figure_frame.grid_columnconfigure(0, weight=1)

        self._build_sidebar()

    def _build_sidebar(self) -> None:
        self.dataset_var = ctk.StringVar()
        self.split_var = ctk.StringVar(value="dev")
        self.unit_var = ctk.StringVar()
        self.cycle_var = ctk.StringVar()
        self.cycle_count_var = ctk.StringVar(value="Cycle -/-")
        self.cycle_position_var = ctk.DoubleVar(value=1.0)

        ctk.CTkButton(
            self.top_controls,
            text="Plot Selected Cycle",
            command=self.plot_selected_cycle_async,
        ).pack(fill="x", padx=10, pady=(10, 6))

        button_row = ctk.CTkFrame(self.top_controls, fg_color="transparent")
        button_row.pack(fill="x", padx=10, pady=(0, 8))
        button_row.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkButton(button_row, text="Save Figure", command=self.save_current_figure).grid(
            row=0, column=0, sticky="ew", padx=(0, 4)
        )
        ctk.CTkButton(button_row, text="Reload", command=self.load_split_index_async).grid(
            row=0, column=1, sticky="ew", padx=(4, 0)
        )

        self._label("Dataset", self.top_controls)
        self.dataset_menu = ctk.CTkOptionMenu(
            self.top_controls,
            variable=self.dataset_var,
            values=self.dataset_labels or ["No datasets"],
            command=lambda _: self.load_split_index_async(),
        )
        self.dataset_menu.pack(fill="x", padx=10, pady=(0, 10))

        self._label("Split", self.top_controls)
        self.split_menu = ctk.CTkOptionMenu(
            self.top_controls,
            variable=self.split_var,
            values=["dev", "test"],
            command=lambda _: self.load_split_index_async(),
        )
        self.split_menu.pack(fill="x", padx=10, pady=(0, 10))

        self._label("Unit", self.top_controls)
        self.unit_menu = ctk.CTkOptionMenu(
            self.top_controls,
            variable=self.unit_var,
            values=[""],
            command=lambda _: self.update_cycles(),
        )
        self.unit_menu.pack(fill="x", padx=10, pady=(0, 10))

        self._build_cycle_controls()
        self.flight_class_label = ctk.CTkLabel(self.top_controls, text="Flight class: -", anchor="w")
        self.flight_class_label.pack(fill="x", padx=10, pady=(0, 10))

        self._build_parameter_inputs()
        ctk.CTkLabel(self.sidebar, text="Additional variables", font=ctk.CTkFont(weight="bold")).pack(
            fill="x", padx=10, pady=(12, 4)
        )
        self.variable_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        self.variable_frame.pack(fill="x", padx=10, pady=(0, 10))

    def _build_cycle_controls(self) -> None:
        self._label("Cycle", self.top_controls)
        cycle_row = ctk.CTkFrame(self.top_controls, fg_color="transparent")
        cycle_row.pack(fill="x", padx=10, pady=(0, 6))
        cycle_row.grid_columnconfigure(1, weight=1)

        ctk.CTkButton(cycle_row, text="Prev", width=58, command=lambda: self.step_cycle(-1)).grid(
            row=0, column=0, sticky="ew", padx=(0, 6)
        )
        self.cycle_entry = ctk.CTkEntry(cycle_row, textvariable=self.cycle_var, justify="center")
        self.cycle_entry.grid(row=0, column=1, sticky="ew")
        self.cycle_entry.bind("<Return>", lambda _: self.set_cycle_from_entry())
        self.cycle_entry.bind("<FocusOut>", lambda _: self.set_cycle_from_entry())
        ctk.CTkButton(cycle_row, text="Next", width=58, command=lambda: self.step_cycle(1)).grid(
            row=0, column=2, sticky="ew", padx=(6, 0)
        )

        self.cycle_slider = ctk.CTkSlider(
            self.top_controls,
            from_=1,
            to=2,
            number_of_steps=1,
            variable=self.cycle_position_var,
            command=self.set_cycle_from_slider,
        )
        self.cycle_slider.pack(fill="x", padx=10, pady=(0, 4))
        self.cycle_count_label = ctk.CTkLabel(self.top_controls, textvariable=self.cycle_count_var, anchor="w")
        self.cycle_count_label.pack(fill="x", padx=10, pady=(0, 10))

    def _build_parameter_inputs(self) -> None:
        profile = DEFAULT_PROFILE
        values = {
            "rolling_window": profile.rolling_window,
            "altitude_quantile": profile.altitude_quantile,
            "min_cycle_altitude_span": profile.min_cycle_altitude_span,
            "altitude_bin_width": profile.altitude_bin_width,
            "bin_shifts": profile.bin_shifts,
            "altitude_tolerance": profile.altitude_tolerance,
            "top_levels": profile.top_levels,
            "min_cruise_samples": profile.min_cruise_samples,
            "max_cruise_altitude_std": profile.max_cruise_altitude_std,
            "min_altitude_span_fraction": profile.min_altitude_span_fraction,
            "max_gap_samples": profile.max_gap_samples,
        }
        labels = {
            "rolling_window": "Rolling window",
            "altitude_quantile": "Altitude quantile",
            "min_cycle_altitude_span": "Min cycle span",
            "altitude_bin_width": "Bin width",
            "bin_shifts": "Bin shifts",
            "altitude_tolerance": "Tolerance",
            "top_levels": "Top levels",
            "min_cruise_samples": "Min cruise samples",
            "max_cruise_altitude_std": "Max cruise alt std",
            "min_altitude_span_fraction": "Min span fraction",
            "max_gap_samples": "Max gap samples",
        }

        ctk.CTkLabel(self.sidebar, text="Method parameters", font=ctk.CTkFont(weight="bold")).pack(
            fill="x", padx=10, pady=(8, 4)
        )
        for key, value in values.items():
            self.parameter_vars[key] = ctk.StringVar(value=str(value))
            row = ctk.CTkFrame(self.sidebar, fg_color="transparent")
            row.pack(fill="x", padx=10, pady=2)
            row.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(row, text=labels[key], width=160, anchor="w").grid(row=0, column=0, sticky="w")
            entry = ctk.CTkEntry(row, textvariable=self.parameter_vars[key], width=90)
            entry.grid(row=0, column=1, sticky="ew")
            entry.bind("<Return>", lambda _: self.schedule_auto_plot())
            entry.bind("<FocusOut>", lambda _: self.schedule_auto_plot())

    def _label(self, text: str, parent) -> None:
        ctk.CTkLabel(parent, text=text, font=ctk.CTkFont(weight="bold"), anchor="w").pack(
            fill="x", padx=10, pady=(8, 4)
        )

    def profile_from_inputs(self) -> CommonAltitudeProfile:
        return CommonAltitudeProfile(
            rolling_window=int(float(self.parameter_vars["rolling_window"].get())),
            altitude_quantile=float(self.parameter_vars["altitude_quantile"].get()),
            min_cycle_altitude_span=float(self.parameter_vars["min_cycle_altitude_span"].get()),
            altitude_bin_width=float(self.parameter_vars["altitude_bin_width"].get()),
            bin_shifts=int(float(self.parameter_vars["bin_shifts"].get())),
            altitude_tolerance=float(self.parameter_vars["altitude_tolerance"].get()),
            top_levels=int(float(self.parameter_vars["top_levels"].get())),
            min_cruise_samples=int(float(self.parameter_vars["min_cruise_samples"].get())),
            max_cruise_altitude_std=float(self.parameter_vars["max_cruise_altitude_std"].get()),
            min_altitude_span_fraction=float(self.parameter_vars["min_altitude_span_fraction"].get()),
            max_gap_samples=int(float(self.parameter_vars["max_gap_samples"].get())),
        )

    def set_status(self, text: str) -> None:
        self.status_var.set(text)
        self.update_idletasks()

    def set_status_from_worker(self, text: str) -> None:
        self.after(0, lambda: self.set_status(text))

    def load_split_index_async(self) -> None:
        self.cancel_scheduled_auto_plot()
        self.plot_request_id += 1
        threading.Thread(
            target=self._load_split_index,
            args=(self.dataset_var.get(), self.split_var.get()),
            daemon=True,
        ).start()

    def _load_split_index(self, label: str, split: str) -> None:
        if label not in self.dataset_by_label:
            return
        self.set_status_from_worker(f"Loading index for {label} {split}...")
        try:
            self.split_index = SplitIndex(self.dataset_by_label[label], split)
        except Exception as exc:
            self.after(0, lambda exc=exc: messagebox.showerror("Dataset load failed", str(exc)))
            self.set_status_from_worker("Load failed")
            return
        self.after(0, self._on_split_index_loaded)

    def _on_split_index_loaded(self) -> None:
        units = [str(unit) for unit in self.split_index.units]
        self.unit_menu.configure(values=units or [""])
        if units:
            self.unit_var.set(units[0])
        self.populate_variable_checks()
        self.update_cycles()
        self.set_status(
            f"Loaded {dataset_label(self.split_index.filepath)} {self.split_index.split}: "
            f"{len(self.split_index.units)} units"
        )

    def update_cycles(self) -> None:
        if not self.split_index or not self.unit_var.get():
            return
        cycles = self.split_index.cycles_by_unit.get(int(self.unit_var.get()), [])
        if not cycles:
            self.cycle_var.set("")
            self.cycle_count_var.set("Cycle 0/0")
            self.cycle_slider.configure(from_=1, to=2, number_of_steps=1, state="disabled")
            self.flight_class_label.configure(text="Flight class: -")
            return

        self.cycle_slider.configure(
            from_=1,
            to=max(2, len(cycles)),
            number_of_steps=max(1, len(cycles) - 1),
            state="normal" if len(cycles) > 1 else "disabled",
        )
        self.set_cycle(cycles[0])

    def current_cycles(self) -> list[int]:
        if not self.split_index or not self.unit_var.get():
            return []
        return self.split_index.cycles_by_unit.get(int(self.unit_var.get()), [])

    def set_cycle(self, cycle, update_slider=True, auto_plot=True) -> None:
        cycles = self.current_cycles()
        if not cycles:
            return
        previous = self.cycle_var.get()
        try:
            requested = int(float(cycle))
        except ValueError:
            requested = cycles[0]

        index = cycles.index(requested) if requested in cycles else min(
            range(len(cycles)),
            key=lambda idx: abs(cycles[idx] - requested),
        )
        selected = cycles[index]
        self.cycle_var.set(str(selected))
        if update_slider:
            self.cycle_position_var.set(index + 1)
        self.cycle_count_var.set(f"Cycle {index + 1}/{len(cycles)}")
        self.update_flight_class_label()
        if auto_plot and str(selected) != previous:
            self.schedule_auto_plot()

    def set_cycle_from_entry(self, auto_plot=True) -> None:
        if self.cycle_var.get():
            self.set_cycle(self.cycle_var.get(), auto_plot=auto_plot)

    def set_cycle_from_slider(self, value) -> None:
        cycles = self.current_cycles()
        if not cycles:
            return
        index = min(max(int(round(float(value))) - 1, 0), len(cycles) - 1)
        self.set_cycle(cycles[index], update_slider=False)

    def step_cycle(self, delta: int) -> None:
        cycles = self.current_cycles()
        if not cycles:
            return
        current = int(self.cycle_var.get()) if self.cycle_var.get() else cycles[0]
        index = cycles.index(current) if current in cycles else 0
        self.set_cycle(cycles[min(max(index + delta, 0), len(cycles) - 1)])

    def schedule_auto_plot(self, delay_ms=250) -> None:
        if self.auto_plot_after_id is not None:
            self.after_cancel(self.auto_plot_after_id)
        self.auto_plot_after_id = self.after(delay_ms, self.run_scheduled_auto_plot)

    def run_scheduled_auto_plot(self) -> None:
        self.auto_plot_after_id = None
        self.plot_selected_cycle_async()

    def cancel_scheduled_auto_plot(self) -> None:
        if self.auto_plot_after_id is not None:
            self.after_cancel(self.auto_plot_after_id)
            self.auto_plot_after_id = None

    def update_flight_class_label(self) -> None:
        if not self.split_index or not self.unit_var.get() or not self.cycle_var.get():
            return
        unit = int(self.unit_var.get())
        cycle = int(self.cycle_var.get())
        flight_class = self.split_index.flight_class_by_cycle.get((unit, cycle), "-")
        self.flight_class_label.configure(text=f"Flight class: {flight_class}")

    def populate_variable_checks(self) -> None:
        for child in self.variable_frame.winfo_children():
            child.destroy()
        self.variable_checks = {}
        for name in sorted(self.split_index.variable_map):
            if name == "W:alt":
                continue
            var = ctk.BooleanVar(value=name in DEFAULT_VARIABLES)
            check = ctk.CTkCheckBox(self.variable_frame, text=name, variable=var)
            check.pack(fill="x", anchor="w", padx=4, pady=2)
            self.variable_checks[name] = var

    def selected_variables(self) -> list[str]:
        return [name for name, var in self.variable_checks.items() if var.get()]

    def plot_selected_cycle_async(self) -> None:
        if not self.split_index:
            return
        self.cancel_scheduled_auto_plot()
        try:
            self.set_cycle_from_entry(auto_plot=False)
            split_index = self.split_index
            unit = int(self.unit_var.get())
            cycle = int(self.cycle_var.get())
            variables = self.selected_variables()
            profile = self.profile_from_inputs()
        except Exception as exc:
            messagebox.showerror("Invalid selection", str(exc))
            return

        self.plot_request_id += 1
        request_id = self.plot_request_id
        threading.Thread(
            target=self._plot_selected_cycle,
            args=(request_id, split_index, unit, cycle, variables, profile),
            daemon=True,
        ).start()

    def _plot_selected_cycle(self, request_id, split_index, unit, cycle, variables, profile) -> None:
        try:
            self.set_status_from_worker(f"Loading unit {unit} cycle {cycle}...")
            cycle_df, variable_data = split_index.load_cycle(unit, cycle, variables)
            mask = detect_common_altitude_mask(cycle_df, profile=profile)
            figure = self.create_figure(split_index, cycle_df, variable_data, mask)
        except Exception as exc:
            self.after(0, lambda exc=exc: self.handle_plot_error(request_id, exc))
            return
        self.after(0, lambda: self.show_figure(figure, cycle_df, mask, request_id))

    def handle_plot_error(self, request_id, exc) -> None:
        if request_id != self.plot_request_id:
            return
        messagebox.showerror("Plot failed", str(exc))
        self.set_status("Plot failed")

    def create_figure(self, split_index, cycle_df, variable_data, mask):
        rows = 1 + len(variable_data)
        fig = Figure(figsize=(12.4, min(12.5, 4.8 + 2.2 * len(variable_data))), dpi=FIGURE_DPI)
        axes = fig.subplots(rows, 1, sharex=True, squeeze=False).ravel()

        samples = cycle_df["sample"].to_numpy()
        ax = axes[0]
        ax.plot(samples, cycle_df["alt"].to_numpy(), color="0.45", linewidth=1.25, label="altitude")
        if mask.any():
            cruise_df = cycle_df.loc[mask]
            ax.axvspan(cruise_df["sample"].min(), cruise_df["sample"].max(), color="#f4a261", alpha=0.18)
            ax.plot(
                cruise_df["sample"],
                cruise_df["alt"],
                color="#d95f02",
                linewidth=2.2,
                label="accepted cruising period",
            )
        ax.set_ylabel("Altitude (ft)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")

        for axis, (name, values) in zip(axes[1:], variable_data.items()):
            axis.plot(samples, values, linewidth=1.15)
            if mask.any():
                cruise_df = cycle_df.loc[mask]
                axis.axvspan(cruise_df["sample"].min(), cruise_df["sample"].max(), color="#f4a261", alpha=0.16)
            axis.set_ylabel(name)
            axis.grid(True, alpha=0.22)

        axes[-1].set_xlabel("Cycle-local sample index")
        dataset_name = dataset_label(split_index.filepath)
        unit = int(cycle_df["unit"].iloc[0])
        cycle = int(cycle_df["cycle"].iloc[0])
        flight_class = int(cycle_df["Fc"].iloc[0])
        if mask.any():
            cruise_df = cycle_df.loc[mask]
            status = (
                f"accepted {int(mask.sum())}/{len(cycle_df)} samples, "
                f"std {cruise_df['alt'].std(ddof=0):.1f} ft, "
                f"range {cruise_df['alt'].max() - cruise_df['alt'].min():.1f} ft"
            )
        else:
            status = "not accepted"
        fig.suptitle(
            f"{dataset_name} {split_index.split.upper()} | Unit {unit} Cycle {cycle} | "
            f"Fc {flight_class} | common_altitude | {status}"
        )
        fig.tight_layout(rect=(0, 0, 1, 0.94), pad=1.2)
        return fig

    def show_figure(self, figure, cycle_df, mask, request_id=None) -> None:
        if request_id is not None and request_id != self.plot_request_id:
            figure.clear()
            return
        for child in self.figure_frame.winfo_children():
            child.destroy()
        self.current_figure = figure
        self.canvas = FigureCanvasTkAgg(figure, master=self.figure_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        toolbar_frame = ctk.CTkFrame(self.figure_frame)
        toolbar_frame.grid(row=1, column=0, sticky="ew")
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        self.toolbar.update()
        self.update_flight_class_label()
        self.set_status(
            f"Plotted {int(cycle_df['unit'].iloc[0])}/{int(cycle_df['cycle'].iloc[0])}; "
            f"cruise samples: {int(mask.sum())}"
        )

    def save_current_figure(self) -> None:
        if self.current_figure is None or not self.split_index:
            messagebox.showinfo("Nothing to save", "Plot a cycle first.")
            return
        dataset_name = dataset_label(self.split_index.filepath)
        output = (
            Path("plots/cruise_mask_inspector")
            / dataset_name
            / self.split_index.split
            / f"unit_{self.unit_var.get()}_cycle_{self.cycle_var.get()}_common_altitude.png"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        self.current_figure.savefig(output, dpi=180)
        self.set_status(f"Saved {output}")


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect the CPM-N-CMAPSS common-altitude mask.")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = CruiseMaskInspector(args.dataset_dir)
    app.mainloop()


if __name__ == "__main__":
    main()
