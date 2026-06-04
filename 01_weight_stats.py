"""
Tool 01: Weight Statistics Analysis
Inspired by:
- "Analyzing and Improving the Training Dynamics of Diffusion Models" (Karras et al.)
- "Are Sixteen Heads Really Better than One?" (Michel et al.)
- "Understanding the Failure Modes of Out-of-Distribution Generalization"

Computes per-layer: mean, std, L1/L2 norms, sparsity, kurtosis, skewness,
and plots layer-wise statistics to reveal training dynamics.
"""
import sys, json, re
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from safetensors import safe_open
from tqdm import tqdm

MODEL_PATH = "/data/xun/checkpoints/ptv03-qwen-image-260202/ema.safetensors"
OUT_DIR = Path(__file__).parent / "outputs"
FIG_DIR = Path(__file__).parent / "figures"
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def compute_stats(tensor: torch.Tensor):
    t = tensor.float()
    flat = t.reshape(-1)
    n = flat.numel()
    mean = flat.mean().item()
    std = flat.std().item()
    abs_mean = flat.abs().mean().item()
    rms = flat.pow(2).mean().sqrt().item()
    l1 = flat.abs().sum().item() / n
    l2 = flat.pow(2).sum().sqrt().item()
    frob = l2
    sparsity = (flat.abs() < 1e-6).float().mean().item()
    # kurtosis and skewness
    if std > 1e-12:
        centered = flat - mean
        skew = (centered.pow(3).mean() / std**3).item()
        kurt = (centered.pow(4).mean() / std**4).item() - 3.0  # excess kurtosis
    else:
        skew = 0.0
        kurt = 0.0
    return {
        "mean": mean, "std": std, "abs_mean": abs_mean, "rms": rms,
        "l1_per_elem": l1, "frob_norm": frob,
        "sparsity": sparsity, "skewness": skew, "excess_kurtosis": kurt,
        "n_params": n,
    }


def main():
    print("=" * 70)
    print("WEIGHT STATISTICS ANALYSIS")
    print("=" * 70)

    with safe_open(MODEL_PATH, framework="pt", device="cpu") as f:
        keys = list(f.keys())

    # Focus on weight matrices (not biases/norms) in transformer blocks
    weight_keys = [k for k in keys if k.endswith(".weight") and "transformer_blocks" in k]
    bias_keys = [k for k in keys if k.endswith(".bias") and "transformer_blocks" in k]
    norm_keys = [k for k in keys if "norm" in k and "transformer_blocks" in k]

    all_stats = {}

    print(f"\nComputing stats for {len(weight_keys)} weight matrices...")
    with safe_open(MODEL_PATH, framework="pt", device=DEVICE) as f:
        for k in tqdm(weight_keys + bias_keys):
            t = f.get_tensor(k).to(DEVICE)
            all_stats[k] = compute_stats(t)
            del t
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # Organize by block
    block_data = {}
    for k, stats in all_stats.items():
        m = re.match(r'transformer_blocks\.(\d+)\.(.+)', k)
        if m:
            blk = int(m.group(1))
            rest = m.group(2)
            if blk not in block_data:
                block_data[blk] = {}
            block_data[blk][rest] = stats

    n_blocks = max(block_data.keys()) + 1

    # Aggregate per block: separate img attn, txt attn, img mlp, txt mlp, modulation
    categories = {
        "img_q": lambda k: "attn.to_q" in k and k.endswith(".weight"),
        "img_k": lambda k: "attn.to_k" in k and k.endswith(".weight"),
        "img_v": lambda k: "attn.to_v" in k and k.endswith(".weight"),
        "img_out": lambda k: "attn.to_out" in k and k.endswith(".weight"),
        "txt_q": lambda k: "attn.add_q_proj" in k and k.endswith(".weight"),
        "txt_k": lambda k: "attn.add_k_proj" in k and k.endswith(".weight"),
        "txt_v": lambda k: "attn.add_v_proj" in k and k.endswith(".weight"),
        "txt_out": lambda k: "attn.to_add_out" in k and k.endswith(".weight"),
        "img_mlp_up": lambda k: "img_mlp.net.0" in k and k.endswith(".weight"),
        "img_mlp_down": lambda k: "img_mlp.net.2" in k and k.endswith(".weight"),
        "txt_mlp_up": lambda k: "txt_mlp.net.0" in k and k.endswith(".weight"),
        "txt_mlp_down": lambda k: "txt_mlp.net.2" in k and k.endswith(".weight"),
        "img_mod": lambda k: "img_mod" in k and k.endswith(".weight"),
        "txt_mod": lambda k: "txt_mod" in k and k.endswith(".weight"),
    }

    block_layer_stats = {cat: {"std": [], "abs_mean": [], "sparsity": [], "skewness": [], "kurtosis": []}
                         for cat in categories}

    for blk in range(n_blocks):
        d = block_data.get(blk, {})
        for cat, pred in categories.items():
            matching = [s for key, s in d.items() if pred(key)]
            if matching:
                s = matching[0]
                block_layer_stats[cat]["std"].append(s["std"])
                block_layer_stats[cat]["abs_mean"].append(s["abs_mean"])
                block_layer_stats[cat]["sparsity"].append(s["sparsity"])
                block_layer_stats[cat]["skewness"].append(s["skewness"])
                block_layer_stats[cat]["kurtosis"].append(s["excess_kurtosis"])
            else:
                for metric in block_layer_stats[cat]:
                    block_layer_stats[cat][metric].append(float("nan"))

    # ---- Plotting ----
    blocks = list(range(n_blocks))
    colors = {
        "img_q": "#1f77b4", "img_k": "#aec7e8", "img_v": "#2196F3", "img_out": "#0d47a1",
        "txt_q": "#d62728", "txt_k": "#f5a4a4", "txt_v": "#e91e63", "txt_out": "#b71c1c",
        "img_mlp_up": "#2ca02c", "img_mlp_down": "#98df8a",
        "txt_mlp_up": "#ff7f0e", "txt_mlp_down": "#ffbb78",
        "img_mod": "#9467bd", "txt_mod": "#c5b0d5",
    }

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle("Weight Statistics Across 60 DiT Blocks\n(ptv03-qwen-image-260202)", fontsize=14)

    # 1. Weight std per layer (proxy for scale)
    ax = axes[0, 0]
    for cat in ["img_q", "img_out", "img_mlp_up", "img_mlp_down", "img_mod"]:
        vals = block_layer_stats[cat]["std"]
        ax.plot(blocks, vals, label=cat, color=colors[cat], linewidth=1.5, alpha=0.85)
    ax.set_title("Img Stream — Weight Std per Block")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Std")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    for cat in ["txt_q", "txt_out", "txt_mlp_up", "txt_mlp_down", "txt_mod"]:
        vals = block_layer_stats[cat]["std"]
        ax.plot(blocks, vals, label=cat, color=colors[cat], linewidth=1.5, alpha=0.85)
    ax.set_title("Txt Stream — Weight Std per Block")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Std")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 2. Abs mean
    ax = axes[0, 2]
    for cat in ["img_q", "img_out", "img_mlp_up", "img_mlp_down"]:
        ax.plot(blocks, block_layer_stats[cat]["abs_mean"], label=cat, color=colors[cat], linewidth=1.5)
    for cat in ["txt_q", "txt_out", "txt_mlp_up", "txt_mlp_down"]:
        ax.plot(blocks, block_layer_stats[cat]["abs_mean"], label=cat, color=colors[cat], linewidth=1.5, linestyle="--")
    ax.set_title("|Weight| Mean per Block (solid=img, dash=txt)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("|mean|")
    ax.legend(fontsize=6)
    ax.grid(True, alpha=0.3)

    # 3. Sparsity
    ax = axes[1, 0]
    for cat in ["img_mlp_up", "img_mlp_down", "img_q", "img_mod"]:
        ax.plot(blocks, block_layer_stats[cat]["sparsity"], label=cat, color=colors[cat], linewidth=1.5)
    ax.set_title("Weight Sparsity (|w|<1e-6) — Img Stream")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Fraction near-zero")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 4. Excess Kurtosis
    ax = axes[1, 1]
    for cat in ["img_q", "img_mlp_up", "img_mod", "txt_q", "txt_mlp_up", "txt_mod"]:
        ax.plot(blocks, block_layer_stats[cat]["kurtosis"], label=cat, color=colors[cat], linewidth=1.5)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8, label="Gaussian (0)")
    ax.set_title("Excess Kurtosis (tail heaviness) per Block")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Excess kurtosis")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 5. Modulation (AdaLN) std comparison
    ax = axes[1, 2]
    ax.plot(blocks, block_layer_stats["img_mod"]["std"], label="img_mod", color=colors["img_mod"], linewidth=2)
    ax.plot(blocks, block_layer_stats["txt_mod"]["std"], label="txt_mod", color=colors["txt_mod"], linewidth=2, linestyle="--")
    ax.set_title("AdaLN Modulation Weight Std\n(higher = stronger timestep conditioning)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Std")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_weight_stats.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {FIG_DIR}/01_weight_stats.png")

    # Summary statistics table
    print("\n=== Global Weight Statistics Summary ===")
    print(f"{'Component':<20} {'mean_std':>10} {'mean_abs':>10} {'mean_kurtosis':>15} {'mean_sparsity':>15}")
    for cat in categories:
        stds = [v for v in block_layer_stats[cat]["std"] if not np.isnan(v)]
        abms = [v for v in block_layer_stats[cat]["abs_mean"] if not np.isnan(v)]
        kurts = [v for v in block_layer_stats[cat]["kurtosis"] if not np.isnan(v)]
        spars = [v for v in block_layer_stats[cat]["sparsity"] if not np.isnan(v)]
        if stds:
            print(f"  {cat:<18} {np.mean(stds):>10.4f} {np.mean(abms):>10.4f} "
                  f"{np.mean(kurts):>15.3f} {np.mean(spars):>15.4f}")

    # Save output
    with open(OUT_DIR / "01_weight_stats.json", "w") as f:
        json.dump({
            "per_tensor": all_stats,
            "block_layer_stats": {k: {m: [float(x) for x in v] for m, v in sv.items()}
                                  for k, sv in block_layer_stats.items()},
        }, f, indent=2)
    print(f"Saved: {OUT_DIR}/01_weight_stats.json")


if __name__ == "__main__":
    main()
