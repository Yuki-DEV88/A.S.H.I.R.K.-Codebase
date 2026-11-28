import glob
import csv
import matplotlib.pyplot as plt

# ==========================================
# CAPTION DETAILS (Edit distance if needed)
# ==========================================
KP_VAL = "0.03"
DEADBAND_VAL = "10 lux"
TARGET_VAL = "200 lux"
DISTANCE_VAL = "~2 cm"  # <-- Update with your exact LED-to-sensor distance
DIFFUSER_VAL = "white paper cylinder (1 layer) with flat paper top cap"
DISTURBANCE_VAL = "external smartphone flashlight shone onto the top paper cap for ~8 s, then removed"
# ==========================================

def find_latest_csv(prefixes):
    if isinstance(prefixes, str):
        prefixes = [prefixes]
    files = []
    for p in prefixes:
        files.extend(glob.glob(f"{p}_*.csv"))
    files = sorted(files)
    if not files:
        raise FileNotFoundError(f"No CSV file found starting with {prefixes}")
    return files[-1]

# --- 1. PLOT OPEN-LOOP SWEEP ---
sweep_file = find_latest_csv("sweep")
duties, lux_sweep = [], []
in_sweep = False

with open(sweep_file, "r") as f:
    for row in csv.reader(f):
        if len(row) >= 2 and "SWEEP duty" in row:
            in_sweep = True
            continue
        if len(row) >= 2 and "SWEEP done" in row:
            break
        if in_sweep and len(row) >= 3 and not str(row[0]).startswith("#"):
            duties.append(int(row[1]))
            lux_sweep.append(float(row[2]))

fig, ax = plt.subplots(figsize=(8, 5.2))
ax.plot(duties, lux_sweep, marker="o", color="#1f77b4", linewidth=2, label="Measured Illuminance (lux)")
ax.set_title("Open-Loop Calibration Curve (PWM Duty vs. Illuminance)", pad=32, fontweight="bold")
ax.set_xlabel("PWM Duty Cycle (0 - 255)")
ax.set_ylabel("Measured Illuminance (lux)")
ax.grid(True, linestyle="--", alpha=0.6)

# Legend outside above plot
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, frameon=True)

caption_1 = (
    f"Figure 1: Open-loop characterization (PWM duty 0–255). "
    f"Setup: LED-to-sensor distance = {DISTANCE_VAL}; diffuser = {DIFFUSER_VAL}. "
    f"(Closed-loop parameters for subsequent tests: KP = {KP_VAL}, deadband = {DEADBAND_VAL}, "
    f"target = {TARGET_VAL}; disturbance = none)."
)
fig.text(0.5, 0.01, caption_1, ha="center", va="bottom", fontsize=8.5, wrap=True)
plt.tight_layout(rect=[0, 0.10, 1, 0.96])
plt.savefig("graph1_sweep.png", dpi=300)
plt.close()

# --- HELPER FOR CLOSED-LOOP FILES ---
def load_closed_loop(filename):
    t, duty, target, lux = [], [], [], []
    t_start = None
    with open(filename, "r") as f:
        for row in csv.reader(f):
            # Columns: [0]=pc_time, [1]=ms, [2]=mode, [3]=duty, [4]=target_lux, [5]=lux
            if len(row) >= 6 and row[2].strip() in ("auto", "manual"):
                sec = float(row[0])
                if t_start is None:
                    t_start = sec
                t.append(sec - t_start)
                duty.append(int(row[3]))
                target.append(float(row[4]))
                lux.append(float(row[5]))
    return t, duty, target, lux

def plot_dual_axis(t, duty, target, lux, title, caption_text, out_png):
    fig, ax1 = plt.subplots(figsize=(8.5, 5.5))

    ax1.plot(t, lux, color="#1f77b4", linewidth=2, label="Measured Lux")
    ax1.plot(t, target, color="#2ca02c", linestyle="--", linewidth=1.5, label=f"Target Lux ({TARGET_VAL})")
    ax1.set_xlabel("Time (seconds)")
    ax1.set_ylabel("Illuminance (lux)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2 = ax1.twinx()
    ax2.step(t, duty, where="post", color="#ff7f0e", linewidth=1.8, alpha=0.85, label="PWM Duty (0-255)")
    ax2.set_ylabel("PWM Duty Cycle", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")
    ax2.set_ylim(-10, 270)

    # Combine legends and place outside above the plot box
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=True
    )

    ax1.set_title(title, pad=34, fontweight="bold")
    fig.text(0.5, 0.01, caption_text, ha="center", va="bottom", fontsize=8.5, wrap=True)
    plt.tight_layout(rect=[0, 0.11, 1, 0.96])
    plt.savefig(out_png, dpi=300)
    plt.close()

# --- 2. PLOT STEP RESPONSE ---
step_file = find_latest_csv(["step200", "step300"])
t_s, d_s, tgt_s, l_s = load_closed_loop(step_file)
caption_2 = (
    f"Figure 2: Closed-loop step response from manual off (m 0) to automatic control. "
    f"Parameters: KP = {KP_VAL}, deadband = ±{DEADBAND_VAL}, target = {TARGET_VAL}, "
    f"LED-to-sensor distance = {DISTANCE_VAL}, diffuser = {DIFFUSER_VAL}, disturbance = none (step command only)."
)
plot_dual_axis(t_s, d_s, tgt_s, l_s, "Closed-Loop Step Response (0 to 200 lux)", caption_2, "graph2_step.png")

# --- 3. PLOT DISTURBANCE RECOVERY ---
dist_file = find_latest_csv("disturb")
t_d, d_d, tgt_d, l_d = load_closed_loop(dist_file)
caption_3 = (
    f"Figure 3: Response to a large external light disturbance and recovery. "
    f"Parameters: KP = {KP_VAL}, deadband = ±{DEADBAND_VAL}, target = {TARGET_VAL}, "
    f"LED-to-sensor distance = {DISTANCE_VAL}, diffuser = {DIFFUSER_VAL}, disturbance = {DISTURBANCE_VAL}."
)
plot_dual_axis(
    t_d, d_d, tgt_d, l_d,
    "Response to a large external light disturbance and recovery.",
    caption_3,
    "graph3_disturb.png"
)

print("Successfully saved: graph1_sweep.png, graph2_step.png, graph3_disturb.png")
