"""
QUARTER CAR SIMULATOR
--------------------
Loads:
  - A MODEL_EVAL .npz file from MODEL_DIR
  - CONFIG/CarConfig.txt from the repository

The current MODEL_EVAL archive stores peak-force/peak-velocity (PVP) values
at discrete test speeds. This program interpolates those measured PVP points
to obtain damper force at the instantaneous simulated shaft velocity.

Units:
  CarConfig mass values: lb (weight)
  CarConfig spring/tire rates: lb/ft
  Damper archive force: lbf
  Damper archive velocity: in/s
  Internal solver: ft, seconds, lbf, slugs
"""

from __future__ import annotations

import configparser
import math
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# ---------------------------------------------------------------------------
# REPOSITORY PATHS
# ---------------------------------------------------------------------------

REPO_DIR = Path(__file__).resolve().parent
MODEL_DIR = REPO_DIR / "MODELS"
CONFIG_FILE = REPO_DIR / "CarConfig"

G_FTPS2 = 32.174
IN_PER_FT = 12.0


# ---------------------------------------------------------------------------
# CONFIGURATION AND MODEL LOADING
# ---------------------------------------------------------------------------

def read_car_config(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find CarConfig:\n{path}\n\n"
            "Expected CONFIG/CarConfig.txt beside this program."
        )

    parser = configparser.ConfigParser()
    parser.read(path)

    required = {
        "VEHICLE": ["total_mass", "front_weight_dist", "rear_weight_dist"],
        "FRONT": ["unsprung_mass", "spring_rate", "motion_ratio", "tire_stiffness"],
        "REAR": ["unsprung_mass", "spring_rate", "motion_ratio", "tire_stiffness"],
    }

    values = {}
    for section, keys in required.items():
        if section not in parser:
            raise ValueError(f"Missing [{section}] section in {path.name}.")
        values[section] = {}
        for key in keys:
            if key not in parser[section]:
                raise ValueError(f"Missing '{key}' in [{section}] of {path.name}.")
            try:
                values[section][key] = parser.getfloat(section, key)
            except ValueError as exc:
                raise ValueError(f"'{key}' in [{section}] must be numeric.") from exc

    vehicle = values["VEHICLE"]
    if vehicle["total_mass"] <= 0:
        raise ValueError("VEHICLE total_mass must be greater than zero.")
    if not math.isclose(
            vehicle["front_weight_dist"] + vehicle["rear_weight_dist"], 1.0,
            rel_tol=0.0, abs_tol=0.01
    ):
        raise ValueError("Front and rear weight distributions must add to 1.0.")

    for axle_name in ("FRONT", "REAR"):
        axle = values[axle_name]
        if axle["unsprung_mass"] <= 0:
            raise ValueError(f"{axle_name} unsprung_mass must be greater than zero.")
        for key in ("spring_rate", "tire_stiffness", "motion_ratio"):
            if axle[key] <= 0:
                raise ValueError(f"{axle_name} {key} must be greater than zero.")

    return values


def _scalar_string(data, key, default=""):
    if key not in data:
        return default
    value = np.asarray(data[key])
    if value.size == 0:
        return default
    return str(value.reshape(-1)[0])


class DamperPVPModel:
    """Interpolates the MODEL_EVAL PVP data."""

    def __init__(self, path: Path):
        self.path = Path(path)

        with np.load(self.path, allow_pickle=False) as archive:
            required = (
                "compression_pvp", "rebound_pvp",
                "compression_velocity", "rebound_velocity",
                "test_speeds", "valve_settings",
            )

            missing = [key for key in required if key not in archive]
            if missing:
                raise ValueError(
                    "This does not look like the newer MODEL_EVAL PVP archive.\n"
                    f"Missing arrays: {', '.join(missing)}\n\n"
                    "The quarter-car program needs compression_pvp, rebound_pvp, "
                    "compression_velocity, rebound_velocity, test_speeds, and "
                    "valve_settings."
                )

            self.compression_force = np.asarray(
                archive["compression_pvp"], dtype=float
            )
            self.rebound_force = np.asarray(
                archive["rebound_pvp"], dtype=float
            )
            self.compression_velocity = np.asarray(
                archive["compression_velocity"], dtype=float
            )
            self.rebound_velocity = np.asarray(
                archive["rebound_velocity"], dtype=float
            )
            self.test_speeds = np.asarray(
                archive["test_speeds"], dtype=float
            ).reshape(-1)
            self.valve_settings = np.asarray(
                archive["valve_settings"], dtype=int
            )

            self.manufacturer = _scalar_string(
                archive, "manufacturer", "Unknown"
            )
            self.shock_model = _scalar_string(
                archive, "shock_model", "Damper"
            )
            self.shock_number = _scalar_string(
                archive, "shock_number", ""
            )

        expected = (len(self.valve_settings), len(self.test_speeds))

        for name, array in (
                ("compression_pvp", self.compression_force),
                ("rebound_pvp", self.rebound_force),
                ("compression_velocity", self.compression_velocity),
                ("rebound_velocity", self.rebound_velocity),
        ):
            if array.shape != expected:
                raise ValueError(
                    f"{name} has shape {array.shape}; expected {expected}. "
                    "This archive may use a different MODEL_EVAL format."
                )

        if self.valve_settings.ndim != 2 or self.valve_settings.shape[1] != 2:
            raise ValueError("valve_settings must have two columns: [LS, HS].")

        self._clean_tables()

    def _clean_tables(self):
        # PVP values are converted to magnitudes. Sign is assigned by direction
        # in force_at_velocity(), keeping the compression-positive convention.
        self.compression_force = np.abs(self.compression_force)
        self.rebound_force = np.abs(self.rebound_force)
        self.compression_velocity = np.abs(self.compression_velocity)
        self.rebound_velocity = np.abs(self.rebound_velocity)

    @property
    def ls_values(self):
        return sorted(set(int(v) for v in self.valve_settings[:, 0]))

    @property
    def hs_values(self):
        return sorted(set(int(v) for v in self.valve_settings[:, 1]))

    def valve_row(self, ls: int, hs: int) -> int:
        matches = np.where(
            (self.valve_settings[:, 0] == int(ls)) &
            (self.valve_settings[:, 1] == int(hs))
        )[0]

        if len(matches) == 0:
            raise ValueError(f"LS {ls} / HS {hs} is not present in this model.")

        return int(matches[0])

    def force_at_velocity(self, velocity_ips: float, row: int) -> float:
        """
        Return damper force in lbf.

        Positive shaft velocity = compression.
        Negative shaft velocity = rebound.

        Interpolates measured PVP force against measured PVP velocity,
        with (0, 0) anchored at the origin.
        """

        if abs(velocity_ips) < 1e-10:
            return 0.0

        if velocity_ips > 0:
            velocities = self.compression_velocity[row]
            forces = self.compression_force[row]
            sign = 1.0
        else:
            velocities = self.rebound_velocity[row]
            forces = self.rebound_force[row]
            sign = -1.0

        valid = (
                np.isfinite(velocities) &
                np.isfinite(forces) &
                (velocities > 1e-8) &
                (forces >= 0)
        )

        velocities = velocities[valid]
        forces = forces[valid]

        if len(velocities) == 0:
            return 0.0

        order = np.argsort(velocities)
        velocities = velocities[order]
        forces = forces[order]

        # Add the physical zero-force/zero-velocity anchor.
        velocities = np.concatenate(([0.0], velocities))
        forces = np.concatenate(([0.0], forces))

        # Clamp beyond the highest measured velocity.
        magnitude = float(
            np.interp(abs(velocity_ips), velocities, forces)
        )

        return sign * magnitude


# ---------------------------------------------------------------------------
# ROAD INPUTS
# ---------------------------------------------------------------------------

def road_displacement(t, mode, p):
    """Road height in feet. The road is at zero before the event."""

    start = p["start_time"]
    tau = t - start

    if tau < 0:
        return 0.0

    height = p["height_in"] / IN_PER_FT

    if mode == "Bump":
        speed = p["vehicle_speed_mph"] * 5280.0 / 3600.0
        length = p["bump_length_ft"]

        if speed <= 0 or length <= 0:
            return 0.0

        distance = speed * tau

        if 0.0 <= distance <= length:
            return 0.5 * height * (
                    1.0 - math.cos(2.0 * math.pi * distance / length)
            )

        return 0.0

    if mode == "Step":
        # Finite rise time avoids an infinitely sharp numerical discontinuity.
        rise = max(p["rise_time"], 1e-5)

        if tau >= rise:
            return height

        x = tau / rise
        smooth = x * x * (3.0 - 2.0 * x)

        return height * smooth

    if mode == "Sine Wave":
        frequency = p["frequency_hz"]
        duration = p["wave_duration"]

        if frequency <= 0 or tau > duration:
            return 0.0

        return height * math.sin(2.0 * math.pi * frequency * tau)

    return 0.0


# ---------------------------------------------------------------------------
# QUARTER-CAR SOLVER
# ---------------------------------------------------------------------------

def run_simulation(
        car, axle_name, damper, ls, hs, road_mode, road_params,
        duration, output_step
):
    axle = car[axle_name]
    vehicle = car["VEHICLE"]

    if axle_name == "FRONT":
        corner_weight = (
                vehicle["total_mass"] *
                vehicle["front_weight_dist"] / 2.0
        )
    else:
        corner_weight = (
                vehicle["total_mass"] *
                vehicle["rear_weight_dist"] / 2.0
        )

    unsprung_weight = axle["unsprung_mass"]
    sprung_weight = corner_weight - unsprung_weight

    if sprung_weight <= 0:
        raise ValueError(
            f"{axle_name}: unsprung_mass ({unsprung_weight:g} lb) must be "
            f"less than the corner weight ({corner_weight:g} lb)."
        )

    # Convert weight in lbf to mass in slugs.
    ms = sprung_weight / G_FTPS2
    mu = unsprung_weight / G_FTPS2

    mr = axle["motion_ratio"]

    # Equivalent wheel rate, lbf/ft.
    ks = axle["spring_rate"] * mr ** 2

    kt = axle["tire_stiffness"]

    valve_index = damper.valve_row(ls, hs)

    def rhs(t, state):
        zs, zu, vs, vu = state

        # Upward-positive coordinates.
        # Positive model shaft velocity is compression.
        damper_velocity_ips = mr * (vu - vs) * IN_PER_FT

        fd = damper.force_at_velocity(
            damper_velocity_ips, valve_index
        )

        road = road_displacement(t, road_mode, road_params)

        suspension_spring_force = ks * (zs - zu)
        tire_force = kt * (zu - road)

        # Damper force on sprung mass is positive in compression
        # and negative in rebound. Equal and opposite force acts
        # on the unsprung mass.
        damper_force_on_sprung = fd * mr

        azs = (
                      -suspension_spring_force +
                      damper_force_on_sprung
              ) / ms

        azu = (
                      suspension_spring_force -
                      damper_force_on_sprung -
                      tire_force
              ) / mu

        return [vs, vu, azs, azu]

    if output_step <= 0 or duration <= 0:
        raise ValueError(
            "Simulation duration and output step must be positive."
        )

    t_eval = np.arange(
        0.0, duration + output_step * 0.5, output_step
    )

    if len(t_eval) < 2:
        t_eval = np.array([0.0, duration])

    solution = solve_ivp(
        rhs,
        (0.0, duration),
        [0.0, 0.0, 0.0, 0.0],
        t_eval=t_eval,
        method="RK45",
        rtol=1e-6,
        atol=1e-8,
        max_step=min(output_step, 0.005)
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    zs, zu, vs, vu = solution.y

    road = np.array([
        road_displacement(t, road_mode, road_params)
        for t in solution.t
    ])

    damper_velocity_ips = mr * (vu - vs) * IN_PER_FT

    damper_force = np.array([
        damper.force_at_velocity(v, valve_index)
        for v in damper_velocity_ips
    ])

    suspension_travel_in = (zu - zs) * IN_PER_FT
    tire_deflection_in = (road - zu) * IN_PER_FT
    tire_load = kt * (road - zu)

    return {
        "time": solution.t,
        "sprung_in": zs * IN_PER_FT,
        "unsprung_in": zu * IN_PER_FT,
        "road_in": road * IN_PER_FT,
        "travel_in": suspension_travel_in,
        "damper_velocity_ips": damper_velocity_ips,
        "damper_force_lbf": damper_force,
        "tire_deflection_in": tire_deflection_in,
        "tire_load_lbf": tire_load,
        "sprung_weight_lbf": sprung_weight,
        "unsprung_weight_lbf": unsprung_weight,
        "wheel_rate_lbf_ft": ks,
    }


# ---------------------------------------------------------------------------
# GRAPH VIEWER
# ---------------------------------------------------------------------------

class QuarterCarApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Quarter Car Simulation")
        self.root.geometry("1450x900")
        self.root.minsize(1100, 720)

        self.car = read_car_config(CONFIG_FILE)
        self.damper = None
        self.last_result = None
        self._update_job = None

        self._build_ui()
        self._choose_model()

    def _build_ui(self):
        style = ttk.Style()

        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TFrame", background="#f4f6f8")
        style.configure("TLabelframe", background="#f4f6f8")
        style.configure(
            "TLabelframe.Label",
            background="#f4f6f8",
            foreground="#263445",
            font=("Segoe UI", 10, "bold")
        )
        style.configure(
            "TLabel",
            background="#f4f6f8",
            foreground="#263445"
        )
        style.configure("TButton", padding=5)
        style.configure(
            "Header.TLabel",
            font=("Segoe UI", 16, "bold"),
            background="#f4f6f8",
            foreground="#172536"
        )

        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 8))

        ttk.Label(
            header,
            text="Quarter Car Simulation",
            style="Header.TLabel"
        ).pack(side="left")

        self.model_label = ttk.Label(
            header,
            text="No damper model loaded"
        )
        self.model_label.pack(side="right")

        ttk.Button(
            header,
            text="Load Damper Model",
            command=self._choose_model
        ).pack(side="right", padx=10)

        body = ttk.Frame(outer)
        body.pack(fill="both", expand=True)

        controls = ttk.Frame(body, width=300)
        controls.pack(side="left", fill="y", padx=(0, 10))
        controls.pack_propagate(False)

        self.axle_var = tk.StringVar(value="FRONT")
        self.ls_var = tk.StringVar(value="0")
        self.hs_var = tk.StringVar(value="0")
        self.mode_var = tk.StringVar(value="Bump")

        self.duration_var = tk.StringVar(value="5.0")
        self.step_var = tk.StringVar(value="0.001")
        self.start_var = tk.StringVar(value="0.25")

        self.height_var = tk.StringVar(value="1.0")
        self.bump_length_var = tk.StringVar(value="2.0")
        self.speed_var = tk.StringVar(value="30.0")
        self.rise_var = tk.StringVar(value="0.02")
        self.frequency_var = tk.StringVar(value="5.0")
        self.wave_duration_var = tk.StringVar(value="2.0")

        self._section(controls, "Vehicle")

        self.axle_combo = ttk.Combobox(
            controls,
            textvariable=self.axle_var,
            values=["FRONT", "REAR"],
            state="readonly",
            width=18
        )

        self._field(controls, "Axle", self.axle_combo)

        self._section(controls, "Damper valving")

        self.ls_combo = ttk.Combobox(
            controls,
            textvariable=self.ls_var,
            state="readonly",
            width=18
        )

        self.hs_combo = ttk.Combobox(
            controls,
            textvariable=self.hs_var,
            state="readonly",
            width=18
        )

        self._field(controls, "Low-speed clicks", self.ls_combo)
        self._field(controls, "High-speed clicks", self.hs_combo)

        self._section(controls, "Road input")

        self.mode_combo = ttk.Combobox(
            controls,
            textvariable=self.mode_var,
            values=["Bump", "Step", "Sine Wave"],
            state="readonly",
            width=18
        )

        self._field(controls, "Input type", self.mode_combo)

        self._field(
            controls,
            "Height / amplitude (in)",
            self._entry(controls, self.height_var)
        )

        self._field(
            controls,
            "Start time (s)",
            self._entry(controls, self.start_var)
        )

        self.bump_frame = ttk.Frame(controls)
        self.bump_frame.pack(fill="x")

        self._field(
            self.bump_frame,
            "Bump length (ft)",
            self._entry(self.bump_frame, self.bump_length_var)
        )

        self._field(
            self.bump_frame,
            "Vehicle speed (mph)",
            self._entry(self.bump_frame, self.speed_var)
        )

        self.step_frame = ttk.Frame(controls)
        self.step_frame.pack(fill="x")

        self._field(
            self.step_frame,
            "Rise time (s)",
            self._entry(self.step_frame, self.rise_var)
        )

        self.sine_frame = ttk.Frame(controls)
        self.sine_frame.pack(fill="x")

        self._field(
            self.sine_frame,
            "Frequency (Hz)",
            self._entry(self.sine_frame, self.frequency_var)
        )

        self._field(
            self.sine_frame,
            "Duration (s)",
            self._entry(self.sine_frame, self.wave_duration_var)
        )

        self._section(controls, "Simulation")

        self._field(
            controls,
            "Total time (s)",
            self._entry(controls, self.duration_var)
        )

        self._field(
            controls,
            "Output interval (s)",
            self._entry(controls, self.step_var)
        )

        self.status_var = tk.StringVar(
            value="Select a damper model to begin."
        )

        ttk.Label(
            controls,
            textvariable=self.status_var,
            wraplength=270,
            foreground="#526273"
        ).pack(fill="x", pady=(10, 5))

        ttk.Button(
            controls,
            text="Update Simulation",
            command=self.update_simulation
        ).pack(fill="x", pady=(5, 2))

        graph_frame = ttk.Frame(body)
        graph_frame.pack(side="left", fill="both", expand=True)

        self.figure = Figure(
            figsize=(10, 7),
            dpi=100,
            facecolor="white"
        )

        self.ax_disp = self.figure.add_subplot(211)
        self.ax_force = self.figure.add_subplot(212)

        self.figure.subplots_adjust(
            hspace=0.32,
            left=0.09,
            right=0.97,
            top=0.94,
            bottom=0.09
        )

        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=graph_frame
        )

        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

        self.axle_combo.bind(
            "<<ComboboxSelected>>",
            self._schedule_update
        )

        self.mode_combo.bind(
            "<<ComboboxSelected>>",
            self._mode_changed
        )

        self.ls_combo.bind(
            "<<ComboboxSelected>>",
            self._schedule_update
        )

        self.hs_combo.bind(
            "<<ComboboxSelected>>",
            self._schedule_update
        )

        for child in controls.winfo_children():
            self._bind_entries(child)

        self._mode_changed()

    def _section(self, parent, title):
        ttk.Label(
            parent,
            text=title,
            font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", pady=(9, 3))

    def _entry(self, parent, variable):
        entry = ttk.Entry(
            parent,
            textvariable=variable,
            width=12
        )

        entry.bind("<Return>", self._schedule_update)
        entry.bind("<FocusOut>", self._schedule_update)

        return entry

    def _field(self, parent, label, widget):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)

        ttk.Label(row, text=label).pack(side="left")
        widget.pack(side="right", fill="x", expand=True)

    def _bind_entries(self, widget):
        if isinstance(widget, ttk.Entry):
            widget.bind("<Return>", self._schedule_update)
            widget.bind("<FocusOut>", self._schedule_update)

        for child in widget.winfo_children():
            self._bind_entries(child)

    def _mode_changed(self, _event=None):
        mode = self.mode_var.get()

        self.bump_frame.pack_forget()
        self.step_frame.pack_forget()
        self.sine_frame.pack_forget()

        if mode == "Bump":
            self.bump_frame.pack(fill="x")
        elif mode == "Step":
            self.step_frame.pack(fill="x")
        else:
            self.sine_frame.pack(fill="x")

        self._schedule_update()

    def _schedule_update(self, _event=None):
        if self._update_job is not None:
            self.root.after_cancel(self._update_job)

        self._update_job = self.root.after(
            350,
            self.update_simulation
        )

    def _choose_model(self):
        initial = MODEL_DIR if MODEL_DIR.exists() else REPO_DIR

        filename = filedialog.askopenfilename(
            title="Select damper MODEL_EVAL .npz",
            initialdir=initial,
            filetypes=[
                ("NumPy model archives", "*.npz"),
                ("All files", "*.*")
            ]
        )

        if not filename:
            if self.damper is None:
                self.status_var.set("No damper model loaded.")
            return

        try:
            model = DamperPVPModel(Path(filename))
            self.damper = model

            self.model_label.config(
                text=(
                    f"{model.manufacturer} "
                    f"{model.shock_model} "
                    f"{model.shock_number}"
                ).strip()
            )

            self.ls_combo["values"] = [
                str(v) for v in model.ls_values
            ]

            self.hs_combo["values"] = [
                str(v) for v in model.hs_values
            ]

            self.ls_var.set(
                "0" if 0 in model.ls_values
                else str(model.ls_values[0])
            )

            self.hs_var.set(
                "0" if 0 in model.hs_values
                else str(model.hs_values[0])
            )

            self.status_var.set(
                f"Loaded {Path(filename).name}\n"
                f"{len(model.valve_settings)} valve settings; "
                f"test speeds: "
                f"{', '.join(f'{v:g}' for v in model.test_speeds)} IPS"
            )

            self.update_simulation()

        except Exception as exc:
            messagebox.showerror(
                "Damper model error",
                str(exc)
            )

    def _road_parameters(self):
        return {
            "height_in": float(self.height_var.get()),
            "start_time": float(self.start_var.get()),
            "bump_length_ft": float(self.bump_length_var.get()),
            "vehicle_speed_mph": float(self.speed_var.get()),
            "rise_time": float(self.rise_var.get()),
            "frequency_hz": float(self.frequency_var.get()),
            "wave_duration": float(self.wave_duration_var.get()),
        }

    def update_simulation(self):
        self._update_job = None

        if self.damper is None:
            return

        try:
            duration = float(self.duration_var.get())
            step = float(self.step_var.get())

            if duration <= 0 or step <= 0:
                raise ValueError(
                    "Simulation duration and output interval must be positive."
                )

            result = run_simulation(
                self.car,
                self.axle_var.get(),
                self.damper,
                int(self.ls_var.get()),
                int(self.hs_var.get()),
                self.mode_var.get(),
                self._road_parameters(),
                duration,
                step
            )

            self.last_result = result
            self._draw_graphs(result)

            self.status_var.set(
                f"Updated | {self.axle_var.get()} | "
                f"LS {self.ls_var.get()} / HS {self.hs_var.get()}\n"
                f"Sprung weight: {result['sprung_weight_lbf']:.1f} lb | "
                f"Unsprung: {result['unsprung_weight_lbf']:.1f} lb\n"
                f"Equivalent wheel rate: "
                f"{result['wheel_rate_lbf_ft']:.1f} lb/ft"
            )

        except Exception as exc:
            self.status_var.set(f"Cannot update: {exc}")

    def _draw_graphs(self, r):
        t = r["time"]

        self.ax_disp.clear()
        self.ax_force.clear()

        self.ax_disp.plot(
            t,
            r["sprung_in"],
            label="Sprung mass / chassis",
            linewidth=1.8
        )

        self.ax_disp.plot(
            t,
            r["unsprung_in"],
            label="Unsprung mass / wheel",
            linewidth=1.5
        )

        self.ax_disp.plot(
            t,
            r["road_in"],
            label="Road input",
            linewidth=1.2,
            linestyle="--"
        )

        self.ax_disp.set_title("Displacement vs. Time")
        self.ax_disp.set_ylabel("Displacement (in)")
        self.ax_disp.set_xlabel("Time (s)")
        self.ax_disp.grid(True, alpha=0.25)
        self.ax_disp.legend(loc="best", fontsize=8)

        self.ax_force.plot(
            t,
            r["damper_force_lbf"],
            label="Damper force",
            linewidth=1.6
        )

        self.ax_force.set_title("Damper Force vs. Time")
        self.ax_force.set_xlabel("Time (s)")
        self.ax_force.set_ylabel("Damper force (lbf)")
        self.ax_force.grid(True, alpha=0.25)
        self.ax_force.legend(loc="best", fontsize=8)

        self.canvas.draw_idle()


# ---------------------------------------------------------------------------
# PROGRAM ENTRY POINT
# ---------------------------------------------------------------------------

def main():
    root = tk.Tk()

    try:
        app = QuarterCarApp(root)

    except Exception as exc:
        root.withdraw()

        messagebox.showerror(
            "Quarter Car startup error",
            str(exc)
        )

        root.destroy()
        return

    root.mainloop()


if __name__ == "__main__":
    main()