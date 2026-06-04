"""Plot LoRA+ LR-ratio experiment results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

BASE = Path("/data/xun/xun-checkpoint/checkpoints")
OUT  = Path("/data/xun/lora_plus_results.png")

EXPERIMENTS = [
    ("r1",  1,  "#888888", "--"),   # baseline
    ("r2",  2,  "#4393c3", "-"),
    ("r4",  4,  "#2ca02c", "-"),
    ("r8",  8,  "#d62728", "-"),
    ("r16", 16, "#9467bd", "-"),
]

def load(tag):
    path = BASE / f"lora-plus-{tag}" / "loss_metrics.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    steps = [r["step"] for r in rows]
    loss  = [r["loss"] for r in rows]
    mse   = [r.get("mse") or r["loss"] for r in rows]
    return steps, loss, mse

def smooth(y, w=5):
    kernel = np.ones(w) / w
    return np.convolve(y, kernel, mode="same")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("LoRA+  —  LR ratio experiment  (eta_A = eta_B / ratio)", fontsize=13, y=1.01)

ax_loss, ax_mse, ax_summary = axes

# --- per-step loss + smoothed ---
for tag, ratio, color, ls in EXPERIMENTS:
    steps, loss, mse = load(tag)
    label = f"ratio={ratio}" + (" (baseline)" if ratio == 1 else "")
    ax_loss.plot(steps, loss, alpha=0.2, color=color, linewidth=0.8)
    ax_loss.plot(steps, smooth(loss), color=color, linewidth=1.8, linestyle=ls, label=label)
    ax_mse.plot(steps, mse, alpha=0.2, color=color, linewidth=0.8)
    ax_mse.plot(steps, smooth(mse), color=color, linewidth=1.8, linestyle=ls, label=label)

ax_loss.axvline(100, color="gray", linestyle=":", linewidth=1, alpha=0.6, label="step 100 ckpt")
ax_mse.axvline(100,  color="gray", linestyle=":", linewidth=1, alpha=0.6)

ax_loss.set_title("Total loss (smoothed w=5)")
ax_loss.set_xlabel("Step")
ax_loss.set_ylabel("Loss")
ax_loss.legend(fontsize=8)
ax_loss.xaxis.set_major_locator(ticker.MultipleLocator(25))
ax_loss.grid(alpha=0.3)

ax_mse.set_title("MSE loss (smoothed w=5)")
ax_mse.set_xlabel("Step")
ax_mse.set_ylabel("MSE")
ax_mse.legend(fontsize=8)
ax_mse.xaxis.set_major_locator(ticker.MultipleLocator(25))
ax_mse.grid(alpha=0.3)

# --- summary bar: final loss at step 200 & min loss ---
ratios   = []
final100 = []
final200 = []
min_loss = []

for tag, ratio, color, ls in EXPERIMENTS:
    steps, loss, mse = load(tag)
    by_step = dict(zip(steps, loss))
    ratios.append(ratio)
    final100.append(by_step.get(100, float("nan")))
    final200.append(by_step.get(200, float("nan")))
    min_loss.append(min(loss))

x = np.arange(len(ratios))
w = 0.25
bars1 = ax_summary.bar(x - w, final100, w, label="loss @ step 100", color="#aec7e8")
bars2 = ax_summary.bar(x,      final200, w, label="loss @ step 200", color="#1f77b4")
bars3 = ax_summary.bar(x + w,  min_loss, w, label="min loss",        color="#ff7f0e")

ax_summary.set_title("Loss summary by ratio")
ax_summary.set_xlabel("LR ratio  (eta_B / eta_A)")
ax_summary.set_ylabel("Loss")
ax_summary.set_xticks(x)
ax_summary.set_xticklabels([f"ratio={r}" + ("\nbaseline" if r == 1 else "") for r in ratios])
ax_summary.legend(fontsize=8)
ax_summary.grid(axis="y", alpha=0.3)

for bars in (bars1, bars2, bars3):
    for bar in bars:
        h = bar.get_height()
        if not np.isnan(h):
            ax_summary.annotate(f"{h:.4f}", xy=(bar.get_x() + bar.get_width()/2, h),
                                xytext=(0, 2), textcoords="offset points",
                                ha="center", va="bottom", fontsize=6)

plt.tight_layout()
fig.savefig(OUT, dpi=150, bbox_inches="tight")
print(f"Saved → {OUT}")

# --- text summary ---
print("\n=== Loss summary ===")
header = f"{'ratio':>6}  {'@step100':>9}  {'@step200':>9}  {'min':>9}  {'delta_vs_r1':>12}"
print(header)
print("-" * len(header))
baseline200 = None
for tag, ratio, *_ in EXPERIMENTS:
    steps, loss, _ = load(tag)
    by_step = dict(zip(steps, loss))
    s100 = by_step.get(100, float("nan"))
    s200 = by_step.get(200, float("nan"))
    mn   = min(loss)
    if ratio == 1:
        baseline200 = s200
    delta = (s200 - baseline200) if baseline200 is not None else float("nan")
    sign  = "+" if delta >= 0 else ""
    print(f"{ratio:>6}  {s100:>9.5f}  {s200:>9.5f}  {mn:>9.5f}  {sign}{delta:>+11.5f}")
