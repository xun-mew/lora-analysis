"""
Tool 07: Weight Space Geometry & Depth-wise Progression
Inspired by:
- "Deep Learning and the Information Bottleneck Principle" (Tishby & Schwartz-Ziv 2015)
- "On the Geometry of Generalization and Memorization in Deep Neural Networks"
- "Fantastic Generalization Measures and Where to Find Them" (Jiang et al. 2019)
- "Understanding Deep Neural Networks with Rectified Linear Units" (Arora et al.)
- "Neural Collapse Under MSE Loss: Proximity to and Dynamics on the Central Path" (Han et al.)

Analyses:
1. Weight norm progression: how does ||W||_F evolve from input to output?
2. Principal angle analysis between consecutive blocks (depth-wise gradient)
3. Gram matrix analysis: W^T W eigenvalue spread per block
4. Weight matrix condition number
5. Nuclear norm vs Frobenius norm ratio (compressibility proxy)
6. Block-wise "plasticity": how much the weight norms vary within a block
"""
import sys, json, re
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from safetensors import safe_open
from tqdm import tqdm

MODEL_PATH = "/data/xun/checkpoints/ptv03-qwen-image-260202/ema.safetensors"
OUT_DIR = Path(__file__).parent / "outputs"
FIG_DIR = Path(__file__).parent / "figures"
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def condition_number(W: torch.Tensor) -> float:
    """σ_max / σ_min — large = ill-conditioned."""
    W = W.float()
    if W.dim() > 2:
        W = W.reshape(W.shape[0], -1)
    sv = torch.linalg.svdvals(W)
    sv_nonzero = sv[sv > 1e-10]
    if len(sv_nonzero) < 2:
        return float("inf")
    return (sv_nonzero[0] / sv_nonzero[-1]).item()


def nuclear_to_frob_ratio(W: torch.Tensor) -> float:
    """Nuclear / Frobenius ratio. Low = compressible (energy concentrated in few SVs)."""
    W = W.float()
    if W.dim() > 2:
        W = W.reshape(W.shape[0], -1)
    sv = torch.linalg.svdvals(W)
    nuclear = sv.sum().item()
    frob = sv.pow(2).sum().sqrt().item()
    return nuclear / (frob + 1e-12)


def sv_entropy(W: torch.Tensor) -> float:
    """Entropy of normalized squared singular values — measures how spread energy is."""
    W = W.float()
    if W.dim() > 2:
        W = W.reshape(W.shape[0], -1)
    sv = torch.linalg.svdvals(W)
    sv_sq = sv.pow(2)
    total = sv_sq.sum().item()
    if total < 1e-12:
        return 0.0
    p = sv_sq / total
    p = p[p > 1e-12]
    return -(p * p.log()).sum().item()


def main():
    print("=" * 70)
    print("WEIGHT SPACE GEOMETRY ANALYSIS")
    print("=" * 70)

    with safe_open(MODEL_PATH, framework="pt", device="cpu") as f:
        keys = list(f.keys())

    n_blocks = max(int(re.match(r'transformer_blocks\.(\d+)', k).group(1))
                   for k in keys if k.startswith("transformer_blocks.")) + 1

    component_map = {
        "img_Q": "attn.to_q.weight",
        "img_K": "attn.to_k.weight",
        "img_V": "attn.to_v.weight",
        "img_O": "attn.to_out.0.weight",
        "txt_Q": "attn.add_q_proj.weight",
        "txt_O": "attn.to_add_out.weight",
        "img_mlp_up": "img_mlp.net.0.proj.weight",
        "img_mlp_dn": "img_mlp.net.2.weight",
        "txt_mlp_up": "txt_mlp.net.0.proj.weight",
        "img_mod": "img_mod.1.weight",
    }

    results = []
    print(f"Analyzing weight geometry in {n_blocks} blocks...")
    with safe_open(MODEL_PATH, framework="pt", device=DEVICE) as f:
        for blk in tqdm(range(n_blocks)):
            r = {"block": blk}
            for comp, key_suffix in component_map.items():
                full_key = f"transformer_blocks.{blk}.{key_suffix}"
                W = f.get_tensor(full_key).to(DEVICE)
                r[f"cond_{comp}"] = condition_number(W)
                r[f"nfr_{comp}"] = nuclear_to_frob_ratio(W)
                r[f"sve_{comp}"] = sv_entropy(W)
                r[f"frob_{comp}"] = W.float().norm().item()
                del W
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            results.append(r)

    blocks = list(range(n_blocks))

    def series(key):
        return [r[key] for r in results]

    # ---- Plotting ----
    fig = plt.figure(figsize=(24, 20))
    fig.suptitle("Weight Space Geometry Analysis\nptv03-qwen-image-260202 (60 blocks)", fontsize=14)
    gs = plt.GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.35)

    colors = {
        "img_Q": "#1565C0", "img_K": "#42A5F5", "img_V": "#1E88E5", "img_O": "#0D47A1",
        "txt_Q": "#B71C1C", "txt_O": "#880E4F",
        "img_mlp_up": "#2E7D32", "img_mlp_dn": "#81C784",
        "img_mod": "#7B1FA2",
    }

    # 1. Condition number (log scale)
    ax = fig.add_subplot(gs[0, :2])
    for comp in ["img_Q", "img_O", "img_mlp_up", "img_mlp_dn"]:
        vals = series(f"cond_{comp}")
        # Clip extreme values for display
        vals_clipped = [min(v, 1e6) for v in vals]
        ax.semilogy(blocks, vals_clipped, label=comp, color=colors[comp], lw=1.5)
    for comp in ["txt_Q", "txt_O", "txt_mlp_up"]:
        if f"cond_{comp}" in results[0]:
            vals = series(f"cond_{comp}")
            vals_clipped = [min(v, 1e6) for v in vals]
            ax.semilogy(blocks, vals_clipped, label=comp, color=colors.get(comp, "gray"), lw=1.5, linestyle="--")
    ax.set_title("Condition Number (σ_max/σ_min) — Log Scale\n(high = ill-conditioned, training instability risk)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Condition number (log)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 2. Nuclear/Frobenius ratio (compressibility)
    ax = fig.add_subplot(gs[0, 2])
    for comp in ["img_Q", "img_O", "img_mlp_up", "txt_Q"]:
        vals = series(f"nfr_{comp}")
        ax.plot(blocks, vals, label=comp, color=colors[comp], lw=1.5)
    ax.set_title("Nuclear/Frobenius Ratio\n(lower = more compressible/low-rank)")
    ax.set_xlabel("Block index")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 3. SV Entropy (information spread)
    ax = fig.add_subplot(gs[1, :2])
    for comp in ["img_Q", "img_O", "img_mlp_up", "img_mod"]:
        vals = series(f"sve_{comp}")
        ax.plot(blocks, vals, label=comp, color=colors[comp], lw=2)
    for comp in ["txt_Q", "txt_O", "txt_mlp_up"]:
        if f"sve_{comp}" in results[0]:
            vals = series(f"sve_{comp}")
            ax.plot(blocks, vals, label=comp, color=colors.get(comp, "gray"), lw=2, linestyle="--")
    ax.set_title("Singular Value Entropy per Block\n(higher = more diffuse spectrum, lower = concentrated energy)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Entropy (nats)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 4. Frobenius norm depth profile
    ax = fig.add_subplot(gs[1, 2])
    for comp in ["img_Q", "img_O", "img_mlp_up", "img_mlp_dn", "img_mod"]:
        vals = series(f"frob_{comp}")
        ax.plot(blocks, vals, label=comp, color=colors[comp], lw=1.5)
    ax.set_title("Frobenius Norm Depth Profile\n(img stream)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("|W|_F")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 5. Gradient of Frobenius norm (block-to-block change rate)
    ax = fig.add_subplot(gs[2, :2])
    for comp in ["img_Q", "img_mlp_up", "img_mod", "txt_Q"]:
        vals = np.array(series(f"frob_{comp}"))
        grad = np.diff(vals)  # finite difference
        ax.plot(range(n_blocks - 1), grad, label=comp, color=colors.get(comp, "gray"), lw=1.5, alpha=0.8)
    ax.axhline(0, color="black", linestyle="--", lw=0.8)
    ax.set_title("Block-to-Block Frobenius Norm Change\n(large swings = rapid specialization)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Δ|W|_F")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 6. Condition number heatmap (component × block)
    ax = fig.add_subplot(gs[2, 2])
    comp_labels = ["img_Q", "img_O", "img_mlp_up", "txt_Q", "txt_O"]
    hm = []
    for comp in comp_labels:
        key = f"cond_{comp}"
        if key in results[0]:
            vals = [min(r.get(key, 0), 1e5) for r in results]
            hm.append(vals)
    if hm:
        hm_arr = np.log1p(np.array(hm))
        im = ax.imshow(hm_arr, aspect="auto", cmap="hot_r")
        ax.set_yticks(range(len(comp_labels[:len(hm)])))
        ax.set_yticklabels(comp_labels[:len(hm)], fontsize=8)
        ax.set_xlabel("Block index")
        ax.set_title("Log(Condition Number) Heatmap")
        plt.colorbar(im, ax=ax, fraction=0.04)

    fig.savefig(FIG_DIR / "07_weight_geometry.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {FIG_DIR}/07_weight_geometry.png")

    # Summary
    print("\n=== Geometry Summary ===")
    for comp in ["img_Q", "img_O", "img_mlp_up", "txt_Q"]:
        cond_vals = [min(r.get(f"cond_{comp}", 0), 1e6) for r in results]
        nfr_vals = [r.get(f"nfr_{comp}", 0) for r in results]
        print(f"  {comp:<15}: cond_num mean={np.mean(cond_vals):.1f}  "
              f"nfr_ratio mean={np.mean(nfr_vals):.3f}")

    with open(OUT_DIR / "07_weight_geometry.json", "w") as fj:
        json.dump({"results": [{k: float(v) if k != "block" else v for k, v in r.items()}
                               for r in results]}, fj, indent=2)
    print(f"Saved: {OUT_DIR}/07_weight_geometry.json")


if __name__ == "__main__":
    main()
