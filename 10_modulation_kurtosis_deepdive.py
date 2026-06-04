"""
Tool 10: Deep Dive — AdaLN Modulation Kurtosis Pattern
This is a targeted analysis of the explosive kurtosis growth in modulation weights.

Key finding from Tool 01: img_mod kurtosis grows from ~2 (early blocks)
to ~7047 (block 58), and txt_mod peaks at ~2435 (block 49).

This tool:
1. Characterizes the exact weight distribution of early vs late mod blocks
2. Identifies the "outlier" weights responsible for kurtosis
3. Computes the fraction of weights that carry >99% of the signal
4. Visualizes the SV structure of the 6 sub-matrices across depth
5. Tests whether the pattern follows an exponential or power-law curve
6. Investigates whether img_mod and txt_mod develop complementary patterns
"""
import json, re
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.stats import kurtosis as scipy_kurtosis
from safetensors import safe_open
from tqdm import tqdm

MODEL_PATH = "/data/xun/checkpoints/ptv03-qwen-image-260202/ema.safetensors"
OUT_DIR = Path(__file__).parent / "outputs"
FIG_DIR = Path(__file__).parent / "figures"
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HIDDEN_DIM = 3072
N_MOD = 6
MOD_NAMES = ["scale_attn", "shift_attn", "gate_attn", "scale_mlp", "shift_mlp", "gate_mlp"]


def weight_concentration(W: torch.Tensor, threshold_pct=0.99):
    """What fraction of weights carry >threshold of the L1 norm?"""
    flat = W.float().reshape(-1).abs()
    total = flat.sum().item()
    sorted_vals = flat.sort(descending=True).values
    cumsum = sorted_vals.cumsum(0) / total
    cutoff = (cumsum >= threshold_pct).nonzero(as_tuple=True)[0]
    if len(cutoff) > 0:
        return (cutoff[0].item() + 1) / len(flat)
    return 1.0


def top_weight_fraction(W: torch.Tensor, top_pct=0.01):
    """What fraction of total L1 norm do the top 1% weights carry?"""
    flat = W.float().reshape(-1).abs()
    total = flat.sum().item()
    k = max(1, int(len(flat) * top_pct))
    top_k_sum = flat.topk(k).values.sum().item()
    return top_k_sum / (total + 1e-12)


def main():
    print("=" * 70)
    print("MODULATION KURTOSIS DEEP DIVE")
    print("=" * 70)

    with safe_open(MODEL_PATH, framework="pt", device="cpu") as f:
        keys = list(f.keys())

    n_blocks = max(int(re.match(r'transformer_blocks\.(\d+)', k).group(1))
                   for k in keys if k.startswith("transformer_blocks.")) + 1

    # Collect data across all blocks
    img_data = []
    txt_data = []

    print(f"Analyzing {n_blocks} modulation blocks...")
    with safe_open(MODEL_PATH, framework="pt", device=DEVICE) as f:
        for blk in tqdm(range(n_blocks)):
            W_img = f.get_tensor(f"transformer_blocks.{blk}.img_mod.1.weight").to(DEVICE).float()
            W_txt = f.get_tensor(f"transformer_blocks.{blk}.txt_mod.1.weight").to(DEVICE).float()
            b_img = f.get_tensor(f"transformer_blocks.{blk}.img_mod.1.bias").to(DEVICE).float()
            b_txt = f.get_tensor(f"transformer_blocks.{blk}.txt_mod.1.bias").to(DEVICE).float()

            for W, b, store in [(W_img, b_img, img_data), (W_txt, b_txt, txt_data)]:
                flat = W.reshape(-1)
                kurt = (flat - flat.mean()).pow(4).mean() / (flat.std().pow(4) + 1e-12) - 3.0
                std = flat.std().item()
                abs_mean = flat.abs().mean().item()

                # Sub-matrix analysis
                sub_W = W.reshape(N_MOD, HIDDEN_DIM, HIDDEN_DIM)
                sub_kurt = []
                sub_sv_max = []
                for i in range(N_MOD):
                    sw = sub_W[i]
                    sf = sw.reshape(-1)
                    sk = (sf - sf.mean()).pow(4).mean() / (sf.std().pow(4) + 1e-12) - 3.0
                    sub_kurt.append(sk.item())
                    sv = torch.linalg.svdvals(sw)[0].item()
                    sub_sv_max.append(sv)

                # Concentration metrics
                conc_99 = weight_concentration(W, 0.99)  # fraction carrying 99% of L1
                top1_frac = top_weight_fraction(W, 0.01)  # fraction of L1 in top 1%

                # Bias distribution
                b_kurt = (b - b.mean()).pow(4).mean() / (b.std().pow(4) + 1e-12) - 3.0
                b_near_zero = (b.abs() < 1e-3).float().mean().item()

                store.append({
                    "block": blk,
                    "kurtosis": kurt.item(),
                    "std": std,
                    "abs_mean": abs_mean,
                    "sub_kurt": sub_kurt,
                    "sub_sv_max": sub_sv_max,
                    "conc_99": conc_99,
                    "top1_frac": top1_frac,
                    "bias_kurtosis": b_kurt.item(),
                    "bias_near_zero": b_near_zero,
                })
                del flat, sub_W

            del W_img, W_txt, b_img, b_txt
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

    blocks = list(range(n_blocks))
    img_kurt = [d["kurtosis"] for d in img_data]
    txt_kurt = [d["kurtosis"] for d in txt_data]

    # Fit exponential growth
    # For late blocks (30-58): fit log(kurt) ~ a + b*block
    late_blocks = np.array([b for b in range(30, 59)])
    img_late_kurt = np.array([img_kurt[b] for b in late_blocks])
    txt_late_kurt = np.array([txt_kurt[b] for b in late_blocks])

    img_log = np.log(img_late_kurt + 1)
    txt_log = np.log(txt_late_kurt + 1)
    img_fit = np.polyfit(late_blocks, img_log, 1)
    txt_fit = np.polyfit(late_blocks, txt_log, 1)
    img_doubling = np.log(2) / img_fit[0] if img_fit[0] > 0 else float("inf")
    txt_doubling = np.log(2) / txt_fit[0] if txt_fit[0] > 0 else float("inf")

    # ---- Plotting ----
    fig = plt.figure(figsize=(24, 20))
    fig.suptitle("AdaLN Modulation Kurtosis Deep Dive\nptv03-qwen-image-260202 (60 blocks)", fontsize=14)
    gs = plt.GridSpec(4, 4, figure=fig, hspace=0.45, wspace=0.35)

    # 1. Kurtosis trajectory (log scale)
    ax = fig.add_subplot(gs[0, :2])
    ax.semilogy(blocks, [k + 1 for k in img_kurt], label="img_mod", color="#7B1FA2", lw=2.5, marker="o", markersize=3)
    ax.semilogy(blocks, [k + 1 for k in txt_kurt], label="txt_mod", color="#CE93D8", lw=2.5, marker="s", markersize=3, linestyle="--")
    # Overlay exponential fit
    x_fit = np.linspace(30, 59, 100)
    ax.semilogy(x_fit, np.exp(img_fit[0] * x_fit + img_fit[1]), ":", color="#7B1FA2", lw=1.5,
                label=f"img exp fit (doubles every {img_doubling:.1f} blks)")
    ax.semilogy(x_fit, np.exp(txt_fit[0] * x_fit + txt_fit[1]), ":", color="#CE93D8", lw=1.5,
                label=f"txt exp fit (doubles every {txt_doubling:.1f} blks)")
    ax.set_title("Modulation Weight Kurtosis vs Block Index (log scale)\nExplosive growth in late blocks")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Excess kurtosis (log)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 2. Concentration metric (what fraction of weights carry 99% of signal)
    ax = fig.add_subplot(gs[0, 2:])
    ax.plot(blocks, [d["conc_99"] * 100 for d in img_data], label="img_mod", color="#7B1FA2", lw=2)
    ax.plot(blocks, [d["conc_99"] * 100 for d in txt_data], label="txt_mod", color="#CE93D8", lw=2, linestyle="--")
    ax.plot(blocks, [d["top1_frac"] * 100 for d in img_data], label="img: top-1% L1 share", color="#E91E63", lw=2, linestyle=":")
    ax.set_title("Weight Concentration (fraction carrying 99% of |W| signal)\nLow = more concentrated = sparser")
    ax.set_xlabel("Block index")
    ax.set_ylabel("% of weights")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 3. Per-mod-component kurtosis for img
    ax = fig.add_subplot(gs[1, :2])
    colors_mod = ["#E53935", "#1E88E5", "#43A047", "#FF8F00", "#5E35B1", "#00ACC1"]
    for i, name in enumerate(MOD_NAMES):
        vals = [d["sub_kurt"][i] for d in img_data]
        ax.semilogy(blocks, [v + 1 for v in vals], label=name, color=colors_mod[i], lw=1.5)
    ax.set_title("Img Mod: Per-Component Kurtosis (log scale)\n6 sub-matrices: scale/shift/gate × attn/mlp")
    ax.set_xlabel("Block index")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[1, 2:])
    for i, name in enumerate(MOD_NAMES):
        vals = [d["sub_kurt"][i] for d in txt_data]
        ax.semilogy(blocks, [v + 1 for v in vals], label=name, color=colors_mod[i], lw=1.5)
    ax.set_title("Txt Mod: Per-Component Kurtosis (log scale)")
    ax.set_xlabel("Block index")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 4. Bias near-zero fraction
    ax = fig.add_subplot(gs[2, :2])
    ax.plot(blocks, [d["bias_near_zero"] * 100 for d in img_data], label="img_mod bias ~0%", color="#7B1FA2", lw=2)
    ax.plot(blocks, [d["bias_near_zero"] * 100 for d in txt_data], label="txt_mod bias ~0%", color="#CE93D8", lw=2, linestyle="--")
    ax.set_title("Bias Near-Zero Fraction (|b|<1e-3)\n(AdaLN-Zero: biases initialized to 0; non-zero = learned conditioning offset)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("% of biases near zero")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 5. Per-component SV max
    ax = fig.add_subplot(gs[2, 2:])
    for i, name in enumerate(["scale_attn", "gate_attn", "shift_attn"]):
        vals = [d["sub_sv_max"][MOD_NAMES.index(name)] for d in img_data]
        ax.plot(blocks, vals, label=f"img {name}", color=colors_mod[MOD_NAMES.index(name)], lw=1.5)
    ax.set_title("Img Mod Sub-matrix Spectral Norm (σ_max)\nPer conditioning component")
    ax.set_xlabel("Block index")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 6. Weight distribution histograms for selected blocks
    with safe_open(MODEL_PATH, framework="pt", device=DEVICE) as f:
        selected = [0, 10, 30, 50, 58]
        ax = fig.add_subplot(gs[3, :2])
        cmap = plt.cm.plasma(np.linspace(0, 1, len(selected)))
        for ci, blk in enumerate(selected):
            W = f.get_tensor(f"transformer_blocks.{blk}.img_mod.1.weight").float().reshape(-1).cpu().numpy()
            # Plot only middle 99.9%
            p001, p999 = np.percentile(W, 0.05), np.percentile(W, 99.95)
            W_clip = W[(W >= p001) & (W <= p999)]
            ax.hist(W_clip, bins=100, density=True, alpha=0.5, color=cmap[ci], label=f"blk {blk} (k={img_kurt[blk]:.0f})")
        ax.set_title("Img_mod Weight Distribution at Selected Blocks\n(clipped to [0.05%, 99.95%])")
        ax.set_xlabel("Weight value")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    # 7. Img vs Txt mod kurtosis scatter + phase space
    ax = fig.add_subplot(gs[3, 2:])
    sc = ax.scatter(img_kurt, txt_kurt, c=blocks, cmap="viridis", s=60, zorder=3)
    plt.colorbar(sc, ax=ax, label="Block index")
    # Annotate key blocks
    for blk in [0, 10, 20, 30, 40, 50, 59]:
        ax.annotate(f"b{blk}", (img_kurt[blk], txt_kurt[blk]), fontsize=7,
                    xytext=(5, 5), textcoords="offset points")
    ax.set_title("Img vs Txt Mod Kurtosis Phase Space\n(trajectory = block ordering)")
    ax.set_xlabel("img_mod kurtosis")
    ax.set_ylabel("txt_mod kurtosis")
    ax.grid(True, alpha=0.3)

    fig.savefig(FIG_DIR / "10_modulation_kurtosis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {FIG_DIR}/10_modulation_kurtosis.png")

    # Key findings summary
    print("\n=== Modulation Kurtosis Key Findings ===")
    print(f"img_mod exponential doubling rate: every {img_doubling:.1f} blocks (blocks 30-58)")
    print(f"txt_mod exponential doubling rate: every {txt_doubling:.1f} blocks (blocks 30-58)")

    # Concentration at early vs late
    early_conc = np.mean([d["conc_99"] for d in img_data[:10]])
    late_conc = np.mean([d["conc_99"] for d in img_data[50:]])
    print(f"\nimg_mod 99% concentration (fraction of weights needed):")
    print(f"  Early blocks (0-9):  {early_conc*100:.1f}% of weights")
    print(f"  Late blocks (50-59): {late_conc*100:.1f}% of weights")
    print(f"  → {(1-late_conc)/(1-early_conc):.1f}x more concentrated in late blocks")

    # Per-component winner
    print("\nHighest kurtosis sub-component in late blocks:")
    late_img_avg = {}
    for i, name in enumerate(MOD_NAMES):
        late_img_avg[name] = np.mean([d["sub_kurt"][i] for d in img_data[50:]])
    winner = max(late_img_avg, key=late_img_avg.get)
    print(f"  img: {winner} (mean kurtosis {late_img_avg[winner]:.0f})")
    late_txt_avg = {}
    for i, name in enumerate(MOD_NAMES):
        late_txt_avg[name] = np.mean([d["sub_kurt"][i] for d in txt_data[50:]])
    winner_t = max(late_txt_avg, key=late_txt_avg.get)
    print(f"  txt: {winner_t} (mean kurtosis {late_txt_avg[winner_t]:.0f})")

    # Save
    with open(OUT_DIR / "10_modulation_kurtosis.json", "w") as fj:
        json.dump({
            "img_mod": img_data,
            "txt_mod": txt_data,
            "img_exp_fit": {"slope": float(img_fit[0]), "intercept": float(img_fit[1]),
                            "doubling_rate_blocks": float(img_doubling)},
            "txt_exp_fit": {"slope": float(txt_fit[0]), "intercept": float(txt_fit[1]),
                            "doubling_rate_blocks": float(txt_doubling)},
        }, fj, indent=2)
    print(f"Saved: {OUT_DIR}/10_modulation_kurtosis.json")


if __name__ == "__main__":
    main()
