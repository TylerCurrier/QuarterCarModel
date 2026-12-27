#QC_MODEL
#TYLER CURRIER
#FSAE - 49ERS RACING VD
#DEC 27, 2026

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


# =============================================================================
# APPLICATION SETTINGS
# =============================================================================

REPO_DIR = Path(__file__).resolve().parent
MODEL_DIR = REPO_DIR / "MODELS"
CONFIG_FILE = REPO_DIR / "CarConfig"

G_FTPS2 = 32.174
IN_PER_FT = 12.0

APP_BG = "#eef2f6"
PANEL_BG = "#ffffff"
TEXT = "#243447"
MUTED = "#65758b"
ACCENT = "#2878c8"
GRID = "#dce3eb"

DEFAULTS = {
    "front_spring_rate": 200.0,
    "rear_spring_rate": 250.0,
    "duration": 5.0,
    "output_step": 0.001,
    "road_mode": "Bump",
    "road_height": 1.0,
    "road_start": 0.25,
    "bump_length": 2.0,
    "vehicle_speed": 30.0,
    "step_rise": 0.02,
    "sine_frequency": 5.0,
    "sine_duration": 2.0,
}


# =============================================================================
# CONFIGURATION
# =============================================================================

def read_car_config(path: Path) -> dict:

    if not path.exists():
        raise FileNotFoundError(
            f"Car configuration file not found:\n{path}\n\n"
            "Expected CONFIG/CarConfig.txt beside this script."
        )

    parser = configparser.ConfigParser()
    parser.read(path)

    required = {
        "VEHICLE": [
            "total_mass",
            "front_weight_dist",
            "rear_weight_dist",
        ],
        "FRONT": [
            "unsprung_mass",
            "motion_ratio",
            "tire_stiffness",
        ],
        "REAR": [
            "unsprung_mass",
            "motion_ratio",
            "tire_stiffness",
        ],
    }

    result = {}

    for section, keys in required.items():

        if section not in parser:
            raise ValueError(
                f"Missing [{section}] section in CarConfig.txt"
            )

        result[section] = {}

        for key in keys:

            if key not in parser[section]:
                raise ValueError(
                    f"Missing '{key}' in [{section}]"
                )

            try:
                result[section][key] = parser.getfloat(section, key)

            except ValueError as exc:
                raise ValueError(
                    f"'{key}' in [{section}] must be numeric."
                ) from exc

    vehicle = result["VEHICLE"]

    if vehicle["total_mass"] <= 0:
        raise ValueError(
            "total_mass must be greater than zero."
        )

    front_dist = vehicle["front_weight_dist"]
    rear_dist = vehicle["rear_weight_dist"]

    if not math.isclose(
        front_dist + rear_dist,
        1.0,
        abs_tol=0.01
    ):
        raise ValueError(
            "front_weight_dist + rear_weight_dist must equal 1.0."
        )

    for axle in ("FRONT", "REAR"):

        values = result[axle]

        for key in (
            "unsprung_mass",
            "motion_ratio",
            "tire_stiffness"
        ):

            if values[key] <= 0:
                raise ValueError(
                    f"{axle} {key} must be greater than zero."
                )

    return result


# =============================================================================
# DAMPER MODEL
# =============================================================================

def scalar_string(archive, key, default=""):

    if key not in archive:
        return default

    value = np.asarray(archive[key])

    if value.size == 0:
        return default

    return str(value.reshape(-1)[0])


class DamperPVPModel:

    """
    PVP damper model with independently selectable compression and rebound
    valve settings.

    Preferred NPZ layout:

        compression_valve_settings:
            (n_compression_settings, 2) [LS, HS]

        rebound_valve_settings:
            (n_rebound_settings, 2) [LS, HS]

        compression_pvp:
            (n_compression_settings, n_test_speeds)

        rebound_pvp:
            (n_rebound_settings, n_test_speeds)

        compression_velocity:
            Same shape as compression_pvp

        rebound_velocity:
            Same shape as rebound_pvp

    A four-column valve_settings array is also accepted:

        [compression LS, compression HS, rebound LS, rebound HS]

    A legacy two-column valve_settings array is accepted as a fallback,
    but it cannot represent independent compression/rebound click matrices.
    """

    REQUIRED = (
        "compression_pvp",
        "rebound_pvp",
        "compression_velocity",
        "rebound_velocity",
        "test_speeds",
    )

    def __init__(self, path: Path):

        self.path = Path(path)

        with np.load(self.path, allow_pickle=False) as archive:

            missing = [
                key for key in self.REQUIRED
                if key not in archive
            ]

            if missing:
                raise ValueError(
                    "The selected NPZ does not contain the expected PVP data.\n"
                    "Missing arrays: " + ", ".join(missing)
                )

            self.compression_force = np.asarray(
                archive["compression_pvp"],
                dtype=float
            )

            self.rebound_force = np.asarray(
                archive["rebound_pvp"],
                dtype=float
            )

            self.compression_velocity = np.asarray(
                archive["compression_velocity"],
                dtype=float
            )

            self.rebound_velocity = np.asarray(
                archive["rebound_velocity"],
                dtype=float
            )

            self.test_speeds = np.asarray(
                archive["test_speeds"],
                dtype=float
            ).reshape(-1)

            self.manufacturer = scalar_string(
                archive,
                "manufacturer",
                "Unknown"
            )

            self.shock_model = scalar_string(
                archive,
                "shock_model",
                "Damper"
            )

            self.shock_number = scalar_string(
                archive,
                "shock_number",
                ""
            )

            # Preferred format: separate compression and rebound settings.
            if (
                "compression_valve_settings" in archive
                and "rebound_valve_settings" in archive
            ):

                self.compression_valve_settings = np.asarray(
                    archive["compression_valve_settings"],
                    dtype=int
                )

                self.rebound_valve_settings = np.asarray(
                    archive["rebound_valve_settings"],
                    dtype=int
                )

                self.settings_are_independent = True

            elif "valve_settings" in archive:

                valve_settings = np.asarray(
                    archive["valve_settings"],
                    dtype=int
                )

                if valve_settings.ndim != 2:
                    raise ValueError(
                        "valve_settings must be a 2D array."
                    )

                if valve_settings.shape[1] == 4:

                    self.compression_valve_settings = (
                        valve_settings[:, :2]
                    )

                    self.rebound_valve_settings = (
                        valve_settings[:, 2:4]
                    )

                    self.settings_are_independent = True

                elif valve_settings.shape[1] == 2:

                    # Legacy format: same LS/HS matrix for both directions.
                    # This is retained for compatibility, but does not provide
                    # independent compression/rebound test matrices.

                    self.compression_valve_settings = (
                        valve_settings.copy()
                    )

                    self.rebound_valve_settings = (
                        valve_settings.copy()
                    )

                    self.settings_are_independent = False

                else:
                    raise ValueError(
                        "valve_settings must have 2 columns [LS, HS] or "
                        "4 columns [Comp LS, Comp HS, Reb LS, Reb HS]."
                    )

            else:
                raise ValueError(
                    "NPZ must contain compression_valve_settings and "
                    "rebound_valve_settings, or valve_settings."
                )

        # Validate settings arrays.
        for name, settings in (
            (
                "compression_valve_settings",
                self.compression_valve_settings
            ),
            (
                "rebound_valve_settings",
                self.rebound_valve_settings
            ),
        ):

            if settings.ndim != 2 or settings.shape[1] != 2:
                raise ValueError(
                    f"{name} must be a 2D array with columns [LS, HS]."
                )

        expected_comp = (
            len(self.compression_valve_settings),
            len(self.test_speeds)
        )

        expected_reb = (
            len(self.rebound_valve_settings),
            len(self.test_speeds)
        )

        comp_arrays = {
            "compression_pvp": self.compression_force,
            "compression_velocity": self.compression_velocity,
        }

        reb_arrays = {
            "rebound_pvp": self.rebound_force,
            "rebound_velocity": self.rebound_velocity,
        }

        for name, array in comp_arrays.items():

            if array.shape != expected_comp:
                raise ValueError(
                    f"{name} shape is {array.shape}; "
                    f"expected {expected_comp}."
                )

        for name, array in reb_arrays.items():

            if array.shape != expected_reb:
                raise ValueError(
                    f"{name} shape is {array.shape}; "
                    f"expected {expected_reb}."
                )

        if len(self.test_speeds) == 0:
            raise ValueError(
                "The selected damper archive contains no test speeds."
            )

        if len(self.compression_valve_settings) == 0:
            raise ValueError(
                "No compression valve settings were found."
            )

        if len(self.rebound_valve_settings) == 0:
            raise ValueError(
                "No rebound valve settings were found."
            )

        self.compression_force = np.abs(
            self.compression_force
        )

        self.rebound_force = np.abs(
            self.rebound_force
        )

        self.compression_velocity = np.abs(
            self.compression_velocity
        )

        self.rebound_velocity = np.abs(
            self.rebound_velocity
        )

    @staticmethod
    def _setting_values(settings, column):

        return sorted(
            set(int(x) for x in settings[:, column])
        )

    @property
    def compression_ls_values(self):

        return self._setting_values(
            self.compression_valve_settings,
            0
        )

    @property
    def compression_hs_values(self):

        return self._setting_values(
            self.compression_valve_settings,
            1
        )

    @property
    def rebound_ls_values(self):

        return self._setting_values(
            self.rebound_valve_settings,
            0
        )

    @property
    def rebound_hs_values(self):

        return self._setting_values(
            self.rebound_valve_settings,
            1
        )

    def compression_setting(self, row):

        ls, hs = self.compression_valve_settings[int(row)]

        return int(ls), int(hs)

    def rebound_setting(self, row):

        ls, hs = self.rebound_valve_settings[int(row)]

        return int(ls), int(hs)

    def _force_at_velocity(
        self,
        velocity_ips,
        row,
        direction
    ):

        if abs(velocity_ips) < 1e-10:
            return 0.0

        if direction == "compression":

            velocities = self.compression_velocity[int(row)]
            forces = self.compression_force[int(row)]
            sign = 1.0

        else:

            velocities = self.rebound_velocity[int(row)]
            forces = self.rebound_force[int(row)]
            sign = -1.0

        valid = (
            np.isfinite(velocities)
            & np.isfinite(forces)
            & (velocities > 1e-8)
            & (forces >= 0)
        )

        velocities = velocities[valid]
        forces = forces[valid]

        if len(velocities) == 0:
            return 0.0

        order = np.argsort(velocities)

        velocities = velocities[order]
        forces = forces[order]

        unique_v, inverse = np.unique(
            velocities,
            return_inverse=True
        )

        if len(unique_v) != len(velocities):

            sums = np.zeros(len(unique_v))
            counts = np.zeros(len(unique_v))

            np.add.at(sums, inverse, forces)
            np.add.at(counts, inverse, 1)

            velocities = unique_v
            forces = sums / counts

        velocities = np.concatenate(
            ([0.0], velocities)
        )

        forces = np.concatenate(
            ([0.0], forces)
        )

        force_magnitude = float(
            np.interp(
                abs(velocity_ips),
                velocities,
                forces
            )
        )

        return sign * force_magnitude

    def force_at_velocity(
        self,
        velocity_ips,
        compression_row,
        rebound_row
    ):

        if velocity_ips >= 0:

            return self._force_at_velocity(
                velocity_ips,
                compression_row,
                "compression"
            )

        return self._force_at_velocity(
            velocity_ips,
            rebound_row,
            "rebound"
        )

    def effective_damping_ratio(
        self,
        direction,
        row,
        spring_rate_lb_ft,
        sprung_mass_slugs,
        motion_ratio
    ):

        """
        Estimate a direction-specific effective damping ratio by fitting
        F = c*v through the origin across the measured PVP speeds.

        PVP force is lbf and velocity is in/s. The fitted coefficient is
        converted to lbf*s/ft, then reflected to the wheel by MR**2.
        """

        if direction == "compression":

            velocities = self.compression_velocity[int(row)]
            forces = self.compression_force[int(row)]

        else:

            velocities = self.rebound_velocity[int(row)]
            forces = self.rebound_force[int(row)]

        valid = (
            np.isfinite(velocities)
            & np.isfinite(forces)
            & (velocities > 1e-8)
            & (forces >= 0)
        )

        v = velocities[valid]
        f = forces[valid]

        if (
            len(v) < 1
            or sprung_mass_slugs <= 0
            or spring_rate_lb_ft <= 0
        ):
            return 0.0

        denominator = float(np.dot(v, v))

        if denominator <= 0:
            return 0.0

        # Slope in lbf/(in/s), converted to lbf/(ft/s).
        slope_lbf_per_ips = float(
            np.dot(v, f) / denominator
        )

        c_shaft = slope_lbf_per_ips * IN_PER_FT

        c_wheel = c_shaft * motion_ratio**2

        critical_damping = 2.0 * math.sqrt(
            spring_rate_lb_ft * sprung_mass_slugs
        )

        if critical_damping <= 0:
            return 0.0

        return c_wheel / critical_damping

    def select_setting(
        self,
        direction,
        target_zeta,
        spring_rate_lb_ft,
        sprung_mass_slugs,
        motion_ratio
    ):

        if target_zeta <= 0:
            raise ValueError(
                "Target damping ratio must be greater than zero."
            )

        if direction == "compression":

            settings = self.compression_valve_settings

        else:

            settings = self.rebound_valve_settings

        candidates = []

        for row in range(len(settings)):

            zeta = self.effective_damping_ratio(
                direction,
                row,
                spring_rate_lb_ft,
                sprung_mass_slugs,
                motion_ratio
            )

            ls, hs = settings[row]

            candidates.append(
                (
                    abs(zeta - target_zeta),
                    row,
                    zeta,
                    int(ls),
                    int(hs)
                )
            )

        if not candidates:
            raise ValueError(
                f"No {direction} valve settings available."
            )

        candidates.sort(
            key=lambda item: item[0]
        )

        _, row, achieved, ls, hs = candidates[0]

        return {
            "row": int(row),
            "ls": ls,
            "hs": hs,
            "target_zeta": float(target_zeta),
            "achieved_zeta": float(achieved),
            "error": float(achieved - target_zeta),
        }


# =============================================================================
# ROAD INPUTS
# =============================================================================

def road_displacement(
    t: float,
    mode: str,
    p: dict
) -> float:

    tau = t - p["start_time"]

    if tau < 0:
        return 0.0

    height_ft = p["height_in"] / IN_PER_FT

    if mode == "Bump":

        speed_fps = (
            p["vehicle_speed_mph"] * 5280.0 / 3600.0
        )

        length = p["bump_length_ft"]

        if speed_fps <= 0 or length <= 0:
            return 0.0

        distance = speed_fps * tau

        if 0.0 <= distance <= length:

            return 0.5 * height_ft * (
                1.0 - math.cos(
                    2.0 * math.pi * distance / length
                )
            )

        return 0.0

    if mode == "Step":

        rise = max(
            p["rise_time"],
            1e-5
        )

        if tau >= rise:
            return height_ft

        x = tau / rise

        return height_ft * x * x * (3.0 - 2.0 * x)

    if mode == "Sine Wave":

        frequency = p["frequency_hz"]

        if frequency <= 0 or tau > p["wave_duration"]:
            return 0.0

        return height_ft * math.sin(
            2.0 * math.pi * frequency * tau
        )

    return 0.0


# =============================================================================
# QUARTER-CAR SIMULATION
# =============================================================================

def run_simulation(
    car,
    axle_name,
    spring_rate_lb_in,
    damper,
    compression_row,
    rebound_row,
    compression_selection,
    rebound_selection,
    road_mode,
    road_params,
    duration,
    output_step
):

    if spring_rate_lb_in <= 0:
        raise ValueError(
            "Spring rate must be greater than zero."
        )

    if duration <= 0 or output_step <= 0:
        raise ValueError(
            "Duration and output interval must be positive."
        )

    axle = car[axle_name]
    vehicle = car["VEHICLE"]

    if axle_name == "FRONT":

        corner_weight = (
            vehicle["total_mass"]
            * vehicle["front_weight_dist"]
            / 2.0
        )

    else:

        corner_weight = (
            vehicle["total_mass"]
            * vehicle["rear_weight_dist"]
            / 2.0
        )

    unsprung_weight = axle["unsprung_mass"]

    sprung_weight = corner_weight - unsprung_weight

    if sprung_weight <= 0:
        raise ValueError(
            f"{axle_name} unsprung mass must be less than "
            "the corner weight."
        )

    ms = sprung_weight / G_FTPS2
    mu = unsprung_weight / G_FTPS2

    motion_ratio = axle["motion_ratio"]

    # Spring rate entered in lb/in.
    # Convert to lb/ft and calculate wheel rate.
    spring_rate_lb_ft = spring_rate_lb_in * IN_PER_FT

    wheel_rate_lb_ft = (
        spring_rate_lb_ft * motion_ratio**2
    )

    tire_rate_lb_ft = axle["tire_stiffness"]

    def equations(t, state):

        zs, zu, vs, vu = state

        damper_velocity_ips = (
            motion_ratio * (vu - vs) * IN_PER_FT
        )

        damper_force = damper.force_at_velocity(
            damper_velocity_ips,
            compression_row,
            rebound_row
        )

        road = road_displacement(
            t,
            road_mode,
            road_params
        )

        spring_force = wheel_rate_lb_ft * (zs - zu)

        tire_force = tire_rate_lb_ft * (zu - road)

        damper_force_on_sprung = (
            damper_force * motion_ratio
        )

        azs = (
            -spring_force + damper_force_on_sprung
        ) / ms

        azu = (
            spring_force
            - damper_force_on_sprung
            - tire_force
        ) / mu

        return [vs, vu, azs, azu]

    t_eval = np.arange(
        0.0,
        duration + output_step * 0.5,
        output_step
    )

    if len(t_eval) < 2:
        t_eval = np.array([0.0, duration])

    solution = solve_ivp(
        equations,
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

    time = solution.t

    road = np.array([
        road_displacement(
            t,
            road_mode,
            road_params
        )
        for t in time
    ])

    damper_velocity = (
        motion_ratio * (vu - vs) * IN_PER_FT
    )

    damper_force = np.array([
        damper.force_at_velocity(
            v,
            compression_row,
            rebound_row
        )
        for v in damper_velocity
    ])

    dynamic_tire_load = (
        tire_rate_lb_ft * (road - zu)
    )

    return {
        "time": time,
        "sprung_in": zs * IN_PER_FT,
        "unsprung_in": zu * IN_PER_FT,
        "road_in": road * IN_PER_FT,
        "travel_in": (zu - zs) * IN_PER_FT,
        "damper_velocity_ips": damper_velocity,
        "damper_force_lbf": damper_force,
        "tire_load_lbf": dynamic_tire_load,
        "sprung_weight_lbf": sprung_weight,
        "unsprung_weight_lbf": unsprung_weight,
        "wheel_rate_lb_in": wheel_rate_lb_ft / IN_PER_FT,
        "spring_rate_lb_in": spring_rate_lb_in,
        "compression_selection": compression_selection,
        "rebound_selection": rebound_selection,
    }


# =============================================================================
# SCROLLABLE SETTINGS PANEL
# =============================================================================

class ScrollableFrame(ttk.Frame):

    def __init__(
        self,
        parent,
        width=350
    ):

        super().__init__(
            parent,
            width=width
        )

        self.pack_propagate(False)

        self.canvas = tk.Canvas(
            self,
            background=APP_BG,
            highlightthickness=0,
            width=width
        )

        scrollbar = ttk.Scrollbar(
            self,
            orient="vertical",
            command=self.canvas.yview
        )

        self.inner = ttk.Frame(self.canvas)

        self.inner.bind(
            "<Configure>",
            lambda _e: self.canvas.configure(
                scrollregion=self.canvas.bbox("all")
            )
        )

        self.window = self.canvas.create_window(
            (0, 0),
            window=self.inner,
            anchor="nw"
        )

        self.canvas.configure(
            yscrollcommand=scrollbar.set
        )

        self.canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )

        self.canvas.bind(
            "<Configure>",
            lambda e: self.canvas.itemconfigure(
                self.window,
                width=e.width
            )
        )

        self.canvas.bind_all(
            "<MouseWheel>",
            self._mousewheel
        )

    def _mousewheel(self, event):

        self.canvas.yview_scroll(
            int(-event.delta / 120),
            "units"
        )


# =============================================================================
# MAIN APPLICATION
# =============================================================================

class QuarterCarApp:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "FSAE Quarter-Car Simulator"
        )

        self.root.geometry("1550x960")
        self.root.minsize(1180, 760)
        self.root.configure(background=APP_BG)

        self.car = read_car_config(CONFIG_FILE)

        self.damper = None
        self.last_result = None
        self.update_job = None
        self._building = True

        self._make_styles()
        self._make_variables()
        self._build_layout()

        self._building = False

        self._mode_changed()
        self._target_mode_changed()
        self._choose_model()

    # -------------------------------------------------------------------------
    # STYLES
    # -------------------------------------------------------------------------

    def _make_styles(self):

        style = ttk.Style()

        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            ".",
            font=("Segoe UI", 9)
        )

        style.configure(
            "TFrame",
            background=APP_BG
        )

        style.configure(
            "TLabel",
            background=APP_BG,
            foreground=TEXT
        )

        style.configure(
            "Title.TLabel",
            font=("Segoe UI", 18, "bold"),
            background=APP_BG,
            foreground="#172536"
        )

        style.configure(
            "Subtitle.TLabel",
            font=("Segoe UI", 9),
            background=APP_BG,
            foreground=MUTED
        )

        style.configure(
            "TLabelframe",
            background=PANEL_BG,
            bordercolor="#d7e0e9",
            relief="solid"
        )

        style.configure(
            "TLabelframe.Label",
            background=PANEL_BG,
            foreground=TEXT,
            font=("Segoe UI", 9, "bold")
        )

        style.configure(
            "TButton",
            padding=(9, 6),
            background="#e4ebf2",
            foreground=TEXT
        )

        style.map(
            "TButton",
            background=[("active", "#d5e1ed")]
        )

        style.configure(
            "Accent.TButton",
            padding=(10, 7),
            background=ACCENT,
            foreground="white",
            font=("Segoe UI", 9, "bold")
        )

        style.map(
            "Accent.TButton",
            background=[("active", "#1d65a8")],
            foreground=[("active", "white")]
        )

        style.configure(
            "TEntry",
            fieldbackground="white",
            padding=4
        )

        style.configure(
            "TCombobox",
            fieldbackground="white",
            padding=4
        )

    # -------------------------------------------------------------------------
    # VARIABLES
    # -------------------------------------------------------------------------

    def _make_variables(self):

        self.axle_var = tk.StringVar(
            value="FRONT"
        )

        self.target_mode_var = tk.StringVar(
            value="Single"
        )

        self.single_target_var = tk.StringVar(
            value="0.70"
        )

        self.compression_target_var = tk.StringVar(
            value="0.65"
        )

        self.rebound_target_var = tk.StringVar(
            value="0.75"
        )

        self.compression_selection_var = tk.StringVar(
            value="Compression: —"
        )

        self.rebound_selection_var = tk.StringVar(
            value="Rebound: —"
        )

        self.mode_var = tk.StringVar(
            value=DEFAULTS["road_mode"]
        )

        self.front_spring_var = tk.StringVar(
            value=str(DEFAULTS["front_spring_rate"])
        )

        self.rear_spring_var = tk.StringVar(
            value=str(DEFAULTS["rear_spring_rate"])
        )

        self.duration_var = tk.StringVar(
            value=str(DEFAULTS["duration"])
        )

        self.step_var = tk.StringVar(
            value=str(DEFAULTS["output_step"])
        )

        self.height_var = tk.StringVar(
            value=str(DEFAULTS["road_height"])
        )

        self.start_var = tk.StringVar(
            value=str(DEFAULTS["road_start"])
        )

        self.bump_length_var = tk.StringVar(
            value=str(DEFAULTS["bump_length"])
        )

        self.speed_var = tk.StringVar(
            value=str(DEFAULTS["vehicle_speed"])
        )

        self.rise_var = tk.StringVar(
            value=str(DEFAULTS["step_rise"])
        )

        self.frequency_var = tk.StringVar(
            value=str(DEFAULTS["sine_frequency"])
        )

        self.wave_duration_var = tk.StringVar(
            value=str(DEFAULTS["sine_duration"])
        )

        self.status_var = tk.StringVar(
            value="Choose a damper model."
        )

        self.model_var = tk.StringVar(
            value="No damper model loaded"
        )

        self.result_vars = {
            "travel": tk.StringVar(value="—"),
            "damper_force": tk.StringVar(value="—"),
            "damper_velocity": tk.StringVar(value="—"),
            "tire_load": tk.StringVar(value="—"),
            "wheel_rate": tk.StringVar(value="—"),
        }

    # -------------------------------------------------------------------------
    # LAYOUT
    # -------------------------------------------------------------------------

    def _build_layout(self):

        root_frame = ttk.Frame(
            self.root,
            padding=(14, 12)
        )

        root_frame.pack(
            fill="both",
            expand=True
        )

        # Header
        header = ttk.Frame(root_frame)

        header.pack(
            fill="x",
            pady=(0, 10)
        )

        title_block = ttk.Frame(header)

        title_block.pack(
            side="left",
            fill="x",
            expand=True
        )

        ttk.Label(
            title_block,
            text="Quarter-Car Simulation",
            style="Title.TLabel"
        ).pack(anchor="w")

        ttk.Label(
            title_block,
            text="FSAE vehicle dynamics • nonlinear damper integration",
            style="Subtitle.TLabel"
        ).pack(
            anchor="w",
            pady=(2, 0)
        )

        header_actions = ttk.Frame(header)

        header_actions.pack(side="right")

        ttk.Label(
            header_actions,
            textvariable=self.model_var,
            style="Subtitle.TLabel"
        ).pack(
            side="left",
            padx=(0, 12)
        )

        ttk.Button(
            header_actions,
            text="Load Damper Model",
            command=self._choose_model
        ).pack(side="left")

        # Main split
        content = ttk.Frame(root_frame)

        content.pack(
            fill="both",
            expand=True
        )

        self.settings = ScrollableFrame(
            content,
            width=350
        )

        self.settings.pack(
            side="left",
            fill="y",
            padx=(0, 12)
        )

        self._build_settings(
            self.settings.inner
        )

        analysis = ttk.Frame(content)

        analysis.pack(
            side="left",
            fill="both",
            expand=True
        )

        # Graph panel
        plot_panel = ttk.Frame(
            analysis,
            padding=10
        )

        plot_panel.pack(
            fill="both",
            expand=True
        )

        plot_header = ttk.Frame(plot_panel)

        plot_header.pack(
            fill="x",
            pady=(0, 6)
        )

        ttk.Label(
            plot_header,
            text="Simulation response",
            font=("Segoe UI", 11, "bold")
        ).pack(side="left")

        ttk.Label(
            plot_header,
            text="Displacement and damper force vs. time",
            style="Subtitle.TLabel"
        ).pack(side="right")

        self.figure = Figure(
            figsize=(10, 7),
            dpi=100,
            facecolor=PANEL_BG
        )

        self.ax_disp = self.figure.add_subplot(211)
        self.ax_force = self.figure.add_subplot(212)

        self.figure.subplots_adjust(
            left=0.085,
            right=0.98,
            top=0.95,
            bottom=0.09,
            hspace=0.34
        )

        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=plot_panel
        )

        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

        # Results
        results = ttk.LabelFrame(
            analysis,
            text="Key simulation results",
            padding=(10, 8)
        )

        results.pack(
            fill="x",
            pady=(10, 0)
        )

        metrics = [
            ("Max suspension travel", "travel", "in"),
            ("Peak damper force", "damper_force", "lbf"),
            ("Peak damper velocity", "damper_velocity", "in/s"),
            ("Peak dynamic tire load", "tire_load", "lbf"),
            ("Wheel spring rate", "wheel_rate", "lb/in"),
        ]

        for column, (label, key, unit) in enumerate(metrics):

            cell = ttk.Frame(
                results,
                padding=(8, 3)
            )

            cell.grid(
                row=0,
                column=column,
                sticky="nsew"
            )

            ttk.Label(
                cell,
                text=label,
                style="Subtitle.TLabel"
            ).pack(anchor="w")

            value_line = ttk.Frame(cell)

            value_line.pack(
                anchor="w",
                pady=(3, 0)
            )

            ttk.Label(
                value_line,
                textvariable=self.result_vars[key],
                font=("Segoe UI", 15, "bold")
            ).pack(side="left")

            ttk.Label(
                value_line,
                text=f" {unit}",
                style="Subtitle.TLabel"
            ).pack(
                side="left",
                pady=(4, 0)
            )

            results.columnconfigure(
                column,
                weight=1
            )

        # Status bar
        status = ttk.Frame(root_frame)

        status.pack(
            fill="x",
            pady=(8, 0)
        )

        ttk.Label(
            status,
            textvariable=self.status_var,
            style="Subtitle.TLabel"
        ).pack(side="left")

    # -------------------------------------------------------------------------
    # SETTINGS PANEL
    # -------------------------------------------------------------------------

    def _section(self, parent, title):

        frame = ttk.LabelFrame(
            parent,
            text=title,
            padding=(10, 8)
        )

        frame.pack(
            fill="x",
            pady=(0, 9),
            padx=(2, 8)
        )

        return frame

    def _add_field(
        self,
        parent,
        label,
        variable,
        unit="",
        width=11
    ):

        row = ttk.Frame(parent)

        row.pack(
            fill="x",
            pady=3
        )

        ttk.Label(
            row,
            text=label
        ).pack(side="left")

        right = ttk.Frame(row)

        right.pack(side="right")

        entry = ttk.Entry(
            right,
            textvariable=variable,
            width=width
        )

        entry.pack(side="left")

        if unit:

            ttk.Label(
                right,
                text=unit,
                style="Subtitle.TLabel"
            ).pack(
                side="left",
                padx=(5, 0)
            )

        entry.bind(
            "<Return>",
            self._schedule_update
        )

        entry.bind(
            "<FocusOut>",
            self._schedule_update
        )

        return entry

    def _build_settings(self, parent):

        # Vehicle
        vehicle = self._section(
            parent,
            "Vehicle"
        )

        self.axle_combo = ttk.Combobox(
            vehicle,
            textvariable=self.axle_var,
            values=("FRONT", "REAR"),
            state="readonly",
            width=14
        )

        self.axle_combo.pack(
            fill="x",
            pady=(0, 6)
        )

        self._add_field(
            vehicle,
            "Front spring rate",
            self.front_spring_var,
            "lb/in"
        )

        self._add_field(
            vehicle,
            "Rear spring rate",
            self.rear_spring_var,
            "lb/in"
        )

        ttk.Label(
            vehicle,
            text=(
                "Spring rates are entered at the coil spring.\n"
                "Motion ratio is applied by the simulation."
            ),
            style="Subtitle.TLabel",
            justify="left"
        ).pack(
            anchor="w",
            pady=(4, 0)
        )

        # Damping target and automatic valve selection
        damper = self._section(
            parent,
            "Damping ratio target"
        )

        self.target_mode_combo = ttk.Combobox(
            damper,
            textvariable=self.target_mode_var,
            values=("Single", "Separate"),
            state="readonly",
            width=14
        )

        self._add_combo_row(
            damper,
            "Target mode",
            self.target_mode_combo
        )

        self.target_input_area = ttk.Frame(damper)
        self.target_input_area.pack(fill="x")

        self.single_target_frame = ttk.Frame(
            self.target_input_area
        )

        self._add_field(
            self.single_target_frame,
            "Damping ratio",
            self.single_target_var,
            "ζ"
        )

        self.separate_target_frame = ttk.Frame(
            self.target_input_area
        )

        self._add_field(
            self.separate_target_frame,
            "Compression target",
            self.compression_target_var,
            "ζ"
        )

        self._add_field(
            self.separate_target_frame,
            "Rebound target",
            self.rebound_target_var,
            "ζ"
        )

        ttk.Separator(damper).pack(
            fill="x",
            pady=7
        )

        ttk.Label(
            damper,
            textvariable=self.compression_selection_var,
            font=("Segoe UI", 9, "bold")
        ).pack(
            anchor="w",
            pady=2
        )

        ttk.Label(
            damper,
            textvariable=self.rebound_selection_var,
            font=("Segoe UI", 9, "bold")
        ).pack(
            anchor="w",
            pady=2
        )

        ttk.Label(
            damper,
            text=(
                "The program selects compression and rebound "
                "valving independently."
            ),
            style="Subtitle.TLabel",
            wraplength=285,
            justify="left"
        ).pack(
            anchor="w",
            pady=(5, 0)
        )

        # Road input
        road = self._section(
            parent,
            "Road input"
        )

        self.mode_combo = ttk.Combobox(
            road,
            textvariable=self.mode_var,
            values=("Bump", "Step", "Sine Wave"),
            state="readonly"
        )

        self._add_combo_row(
            road,
            "Input type",
            self.mode_combo
        )

        self._add_field(
            road,
            "Height / amplitude",
            self.height_var,
            "in"
        )

        self._add_field(
            road,
            "Start time",
            self.start_var,
            "s"
        )

        self.bump_options = ttk.Frame(road)

        self._add_field(
            self.bump_options,
            "Bump length",
            self.bump_length_var,
            "ft"
        )

        self._add_field(
            self.bump_options,
            "Vehicle speed",
            self.speed_var,
            "mph"
        )

        self.step_options = ttk.Frame(road)

        self._add_field(
            self.step_options,
            "Rise time",
            self.rise_var,
            "s"
        )

        self.sine_options = ttk.Frame(road)

        self._add_field(
            self.sine_options,
            "Frequency",
            self.frequency_var,
            "Hz"
        )

        self._add_field(
            self.sine_options,
            "Wave duration",
            self.wave_duration_var,
            "s"
        )

        # Solver
        solver = self._section(
            parent,
            "Simulation"
        )

        self._add_field(
            solver,
            "Total simulation time",
            self.duration_var,
            "s"
        )

        self._add_field(
            solver,
            "Output interval",
            self.step_var,
            "s"
        )

        ttk.Button(
            parent,
            text="UPDATE SIMULATION",
            style="Accent.TButton",
            command=self.update_simulation
        ).pack(
            fill="x",
            padx=(2, 8),
            pady=(1, 6)
        )

        ttk.Button(
            parent,
            text="Reset plot view",
            command=self._reset_plot_view
        ).pack(
            fill="x",
            padx=(2, 8),
            pady=(0, 10)
        )

        self.axle_combo.bind(
            "<<ComboboxSelected>>",
            self._schedule_update
        )

        self.mode_combo.bind(
            "<<ComboboxSelected>>",
            self._mode_changed
        )

        self.target_mode_combo.bind(
            "<<ComboboxSelected>>",
            self._target_mode_changed
        )

    def _add_combo_row(
        self,
        parent,
        label,
        combo
    ):

        row = ttk.Frame(parent)

        row.pack(
            fill="x",
            pady=3
        )

        ttk.Label(
            row,
            text=label
        ).pack(side="left")

        combo.pack(
            side="right",
            fill="x",
            expand=True,
            padx=(10, 0)
        )

    # -------------------------------------------------------------------------
    # UI EVENTS
    # -------------------------------------------------------------------------

    def _mode_changed(self, _event=None):

        for frame in (
            self.bump_options,
            self.step_options,
            self.sine_options
        ):

            frame.pack_forget()

        mode = self.mode_var.get()

        if mode == "Bump":

            self.bump_options.pack(
                fill="x",
                pady=(4, 0)
            )

        elif mode == "Step":

            self.step_options.pack(
                fill="x",
                pady=(4, 0)
            )

        else:

            self.sine_options.pack(
                fill="x",
                pady=(4, 0)
            )

        if not self._building:
            self._schedule_update()

    def _target_mode_changed(self, _event=None):

        self.single_target_frame.pack_forget()
        self.separate_target_frame.pack_forget()

        if self.target_mode_var.get() == "Single":

            self.single_target_frame.pack(
                fill="x",
                pady=(4, 0)
            )

        else:

            self.separate_target_frame.pack(
                fill="x",
                pady=(4, 0)
            )

        if not self._building:
            self._schedule_update()

    def _schedule_update(self, _event=None):

        if self._building or self.damper is None:
            return

        if self.update_job is not None:
            self.root.after_cancel(
                self.update_job
            )

        self.update_job = self.root.after(
            400,
            self.update_simulation
        )

    # -------------------------------------------------------------------------
    # LOAD DAMPER MODEL
    # -------------------------------------------------------------------------

    def _choose_model(self):

        initial = (
            MODEL_DIR
            if MODEL_DIR.exists()
            else REPO_DIR
        )

        filename = filedialog.askopenfilename(
            title="Select damper MODEL_EVAL NPZ file",
            initialdir=initial,
            filetypes=[
                ("NumPy archives", "*.npz"),
                ("All files", "*.*")
            ]
        )

        if not filename:

            if self.damper is None:
                self.status_var.set(
                    "No damper model loaded."
                )

            return

        try:

            model = DamperPVPModel(
                Path(filename)
            )

            self.damper = model

            self.compression_selection_var.set(
                "Compression: awaiting selection"
            )

            self.rebound_selection_var.set(
                "Rebound: awaiting selection"
            )

            label = " ".join(
                part for part in (
                    model.manufacturer,
                    model.shock_model,
                    model.shock_number
                )
                if part
            )

            self.model_var.set(
                f"Loaded: {label} — {Path(filename).name}"
            )

            self.status_var.set(
                f"Damper loaded: "
                f"{len(model.compression_valve_settings)} "
                f"compression settings / "
                f"{len(model.rebound_valve_settings)} "
                f"rebound settings; test speeds: "
                f"{', '.join(f'{x:g}' for x in model.test_speeds)} IPS."
                + (
                    " WARNING: legacy shared valve matrix; independent "
                    "compression/rebound click data was not found."
                    if not model.settings_are_independent
                    else ""
                )
            )

            self.update_simulation()

        except Exception as exc:

            messagebox.showerror(
                "Damper model error",
                str(exc)
            )

    # -------------------------------------------------------------------------
    # SIMULATION
    # -------------------------------------------------------------------------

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

        if self.update_job is not None:

            self.root.after_cancel(
                self.update_job
            )

            self.update_job = None

        if self.damper is None:
            return

        try:

            axle_name = self.axle_var.get()

            spring_var = (
                self.front_spring_var
                if axle_name == "FRONT"
                else self.rear_spring_var
            )

            spring_rate = float(
                spring_var.get()
            )

            if spring_rate <= 0:
                raise ValueError(
                    "Spring rate must be greater than zero."
                )

            # Calculate selected corner's sprung mass and wheel rate.
            vehicle = self.car["VEHICLE"]
            axle = self.car[axle_name]

            if axle_name == "FRONT":

                corner_weight = (
                    vehicle["total_mass"]
                    * vehicle["front_weight_dist"]
                    / 2.0
                )

            else:

                corner_weight = (
                    vehicle["total_mass"]
                    * vehicle["rear_weight_dist"]
                    / 2.0
                )

            sprung_weight = (
                corner_weight - axle["unsprung_mass"]
            )

            if sprung_weight <= 0:
                raise ValueError(
                    f"{axle_name} unsprung mass must be less than "
                    "the corner weight."
                )

            sprung_mass_slugs = (
                sprung_weight / G_FTPS2
            )

            motion_ratio = axle["motion_ratio"]

            wheel_rate_lb_ft = (
                spring_rate
                * IN_PER_FT
                * motion_ratio**2
            )

            # Select independent compression and rebound settings.
            if self.target_mode_var.get() == "Single":

                target = float(
                    self.single_target_var.get()
                )

                compression_target = target
                rebound_target = target

            else:

                compression_target = float(
                    self.compression_target_var.get()
                )

                rebound_target = float(
                    self.rebound_target_var.get()
                )

            if (
                compression_target <= 0
                or rebound_target <= 0
            ):
                raise ValueError(
                    "All target damping ratios must be greater than zero."
                )

            compression_selection = self.damper.select_setting(
                "compression",
                compression_target,
                wheel_rate_lb_ft,
                sprung_mass_slugs,
                motion_ratio
            )

            rebound_selection = self.damper.select_setting(
                "rebound",
                rebound_target,
                wheel_rate_lb_ft,
                sprung_mass_slugs,
                motion_ratio
            )

            self.compression_selection_var.set(
                "Compression: "
                f"LS {compression_selection['ls']} / "
                f"HS {compression_selection['hs']}  |  "
                f"ζ = {compression_selection['achieved_zeta']:.3f}"
            )

            self.rebound_selection_var.set(
                "Rebound: "
                f"LS {rebound_selection['ls']} / "
                f"HS {rebound_selection['hs']}  |  "
                f"ζ = {rebound_selection['achieved_zeta']:.3f}"
            )

            result = run_simulation(
                self.car,
                axle_name,
                spring_rate,
                self.damper,
                compression_selection["row"],
                rebound_selection["row"],
                compression_selection,
                rebound_selection,
                self.mode_var.get(),
                self._road_parameters(),
                float(self.duration_var.get()),
                float(self.step_var.get())
            )

            self.last_result = result

            self._draw_plots(result)
            self._update_metrics(result)

            self.status_var.set(
                f"Simulation complete | {axle_name} | "
                f"Comp LS {compression_selection['ls']} / "
                f"HS {compression_selection['hs']} | "
                f"Reb LS {rebound_selection['ls']} / "
                f"HS {rebound_selection['hs']} | "
                f"Sprung corner weight: "
                f"{sprung_weight:.1f} lb | "
                f"Unsprung: "
                f"{axle['unsprung_mass']:.1f} lb"
            )

        except Exception as exc:

            self.status_var.set(
                f"Simulation error: {exc}"
            )

            messagebox.showerror(
                "Simulation error",
                str(exc)
            )

    # -------------------------------------------------------------------------
    # GRAPHING
    # -------------------------------------------------------------------------

    def _draw_plots(self, result):

        t = result["time"]

        self.ax_disp.clear()
        self.ax_force.clear()

        self.ax_disp.plot(
            t,
            result["sprung_in"],
            label="Sprung mass / chassis",
            linewidth=1.8
        )

        self.ax_disp.plot(
            t,
            result["unsprung_in"],
            label="Unsprung mass / wheel",
            linewidth=1.6
        )

        self.ax_disp.plot(
            t,
            result["road_in"],
            label="Road input",
            linewidth=1.3,
            linestyle="--"
        )

        self.ax_disp.set_title(
            "Vertical displacement",
            loc="left",
            fontsize=10,
            fontweight="bold",
            color=TEXT
        )

        self.ax_disp.set_ylabel(
            "Displacement (in)"
        )

        self.ax_disp.set_xlabel(
            "Time (s)"
        )

        self.ax_disp.grid(
            True,
            color=GRID,
            linewidth=0.7
        )

        self.ax_disp.legend(
            loc="best",
            frameon=False,
            ncol=3,
            fontsize=8
        )

        self.ax_disp.set_facecolor(
            PANEL_BG
        )

        self.ax_disp.tick_params(
            colors=MUTED
        )

        self.ax_force.plot(
            t,
            result["damper_force_lbf"],
            label="Damper force",
            linewidth=1.7,
            color="#d46a36"
        )

        self.ax_force.axhline(
            0,
            color=GRID,
            linewidth=0.8
        )

        self.ax_force.set_title(
            "Damper force",
            loc="left",
            fontsize=10,
            fontweight="bold",
            color=TEXT
        )

        self.ax_force.set_xlabel(
            "Time (s)"
        )

        self.ax_force.set_ylabel(
            "Force (lbf)"
        )

        self.ax_force.grid(
            True,
            color=GRID,
            linewidth=0.7
        )

        self.ax_force.legend(
            loc="best",
            frameon=False,
            fontsize=8
        )

        self.ax_force.set_facecolor(
            PANEL_BG
        )

        self.ax_force.tick_params(
            colors=MUTED
        )

        for ax in (
            self.ax_disp,
            self.ax_force
        ):

            for spine in ax.spines.values():
                spine.set_color(GRID)

        self.canvas.draw_idle()

    # -------------------------------------------------------------------------
    # RESULT METRICS
    # -------------------------------------------------------------------------

    def _update_metrics(self, result):

        max_travel = float(
            np.max(np.abs(result["travel_in"]))
        )

        peak_force = float(
            np.max(np.abs(result["damper_force_lbf"]))
        )

        peak_velocity = float(
            np.max(np.abs(result["damper_velocity_ips"]))
        )

        peak_tire_load = float(
            np.max(np.abs(result["tire_load_lbf"]))
        )

        self.result_vars["travel"].set(
            f"{max_travel:.3f}"
        )

        self.result_vars["damper_force"].set(
            f"{peak_force:.1f}"
        )

        self.result_vars["damper_velocity"].set(
            f"{peak_velocity:.2f}"
        )

        self.result_vars["tire_load"].set(
            f"{peak_tire_load:.1f}"
        )

        self.result_vars["wheel_rate"].set(
            f"{result['wheel_rate_lb_in']:.1f}"
        )

    def _reset_plot_view(self):

        if self.last_result is not None:
            self._draw_plots(
                self.last_result
            )


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():

    root = tk.Tk()

    try:

        QuarterCarApp(root)

    except Exception as exc:

        root.withdraw()

        messagebox.showerror(
            "Quarter-car startup error",
            str(exc)
        )

        root.destroy()
        return

    root.mainloop()


if __name__ == "__main__":
    main()