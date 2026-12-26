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
        style.configure("TLabelframe.Label", background="#f4f6f8",
                        foreground="#263445", font=("Segoe UI", 10, "bold"))