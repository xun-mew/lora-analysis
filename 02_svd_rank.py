"""
Tool 02: SVD & Effective Rank Analysis
Inspired by:
- "Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning" (Aghajanyan et al. 2021)
- "LoRA: Low-Rank Adaptation of Large Language Models" (Hu et al. 2022)
- "Measuring the Intrinsic Dimension of Objective Landscapes" (Li et al. 2018)
- "The Singular Values of Convolutional Layers" (Sedghi et al. 2019)
- "Stable Rank Normalization for Improved Generalization" (Sanyal et al.)

Metrics computed:
- Singular value spectrum (sorted σ_i)
- Stable rank: ||W||_F^2 / ||W||_2^2 = sum(σ_i^2) / max(σ_i)^2
- Effective rank (Roy & Vetterli): exp(-sum(p_i log p_i)) where p_i = σ_i / sum(σ_i)
- Nuclear norm: sum(σ_i)
- Spectral norm: max(σ_i)
- Cumulative energy: 90% / 95% / 99% singular value cutoffs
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


def svd_metrics(W: torch.Tensor):
    """Compute SVD-based metrics for weight matrix W."""
    if W.dim() > 2:
        W = W.reshape(W.shape[0], -1)
    W = W.float()
    # Use randomized SVD for very large matrices; full SVD for smaller
    m, n = W.shape
    k = min(m, n)
    try:
        sv = torch.linalg.svdvals(W)  # sorted descending
    except Exception:
        # Fallback: numpy
        sv = torch.from_numpy(np.linalg.svd(W.cpu().numpy(), compute_uv=False))
    sv = sv[:k]
    sv_sq = sv.pow(2)
    frob_sq = sv_sq.sum().item()
    spectral = sv[0].item()
    stable_rank = frob_sq / (spectral**2 + 1e-12)

    # Effective rank (Roy & Vetterli 2007)
    sv_abs = sv.abs()
    sv_sum = sv_abs.sum().item()
    if sv_sum > 1e-12:
        p = sv_abs / sv_sum
        p = p[p > 1e-12]
        effective_rank = torch.exp(-(p * p.log()).sum()).item()
    else:
        effective_rank = 0.0

    nuclear_norm = sv_abs.sum().item()

    # Cumulative energy thresholds
    total_energy = sv_sq.sum().item()
    cumulative = sv_sq.cumsum(0) / total_energy
    def rank_at(threshold):
        idx = (cumulative >= threshold).nonzero(as_tuple=True)[0]
        return int(idx[0].item()) + 1 if len(idx) > 0 else k

    r90 = rank_at(0.90)
    r95 = rank_at(0.95)
    r99 = rank_at(0.99)

    return {
        "stable_rank": stable_rank,
        "effective_rank": effective_rank,
        "spectral_norm": spectral,
        "nuclear_norm": nuclear_norm,
        "frob_norm": frob_sq**0.5,
        "rank_90": r90,
        "rank_95": r95,
        "rank_99": r99,
        "full_rank": k,
        "sv_top10": sv[:10].tolist(),
    }


def main():
    print("=" * 70)
    print("SVD & EFFECTIVE RANK ANALYSIS")
    print("=" * 70)
    print(f"Device: {DEVICE}")

    with safe_open(MODEL_PATH, framework="pt", device="cpu") as f:
        keys = list(f.keys())

    # Only analyze 2D weight matrices in transformer blocks
    target_keys = []
    for k in keys:
        if not k.endswith(".weight"):
            continue
        if "transformer_blocks" not in k:
            continue
        if "norm" in k:
            continue
        target_keys.append(k)

    print(f"Analyzing {len(target_keys)} weight matrices...")

    all_svd = {}
    with safe_open(MODEL_PATH, framework="pt", device="cpu") as f:
        for k in tqdm(target_keys):
            W = f.get_tensor(k).to(DEVICE)
            if W.dim() < 2:
                continue
            metrics = svd_metrics(W)
            all_svd[k] = metrics
            del W
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

    # Organize by block and component type
    block_metrics = {}  # block_idx -> component -> metrics
    for k, m in all_svd.items():
        match = re.match(r'transformer_blocks\.(\d+)\.(.+)', k)
        if match:
            blk = int(match.group(1))
            rest = match.group(2)
            if blk not in block_metrics:
                block_metrics[blk] = {}
            block_metrics[blk][rest] = m

    n_blocks = max(block_metrics.keys()) + 1
    blocks = list(range(n_blocks))

    # Component groupings for plotting
    component_groups = {
        "img_attn_Q": "attn.to_q.weight",
        "img_attn_K": "attn.to_k.weight",
        "img_attn_V": "attn.to_v.weight",
        "img_attn_O": "attn.to_out.0.weight",
        "txt_attn_Q": "attn.add_q_proj.weight",
        "txt_attn_K": "attn.add_k_proj.weight",
        "txt_attn_V": "attn.add_v_proj.weight",
        "txt_attn_O": "attn.to_add_out.weight",
        "img_mlp_up": "img_mlp.net.0.proj.weight",
        "img_mlp_down": "img_mlp.net.2.weight",
        "txt_mlp_up": "txt_mlp.net.0.proj.weight",
        "txt_mlp_down": "txt_mlp.net.2.weight",
        "img_mod": "img_mod.1.weight",
        "txt_mod": "txt_mod.1.weight",
    }

    def get_metric_series(comp_key, metric_name):
        series = []
        for blk in blocks:
            d = block_metrics.get(blk, {})
            m = d.get(comp_key, {})
            series.append(m.get(metric_name, float("nan")))
        return series

    # ---- Plotting ----
    fig, axes = plt.subplots(3, 3, figsize=(22, 18))
    fig.suptitle("SVD & Effective Rank Analysis Across 60 DiT Blocks\nptv03-qwen-image-260202 (20.43B params)", fontsize=13)

    colors_img = {"Q": "#1565C0", "K": "#42A5F5", "V": "#1E88E5", "O": "#0D47A1"}
    colors_txt = {"Q": "#B71C1C", "K": "#EF9A9A", "V": "#E53935", "O": "#880E4F"}
    colors_mlp = {"img_up": "#2E7D32", "img_down": "#81C784", "txt_up": "#E65100", "txt_down": "#FFAB40"}

    # 1. Stable rank - attention
    ax = axes[0, 0]
    for label, key, c in [("img_Q", "img_attn_Q", colors_img["Q"]),
                           ("img_K", "img_attn_K", colors_img["K"]),
                           ("img_V", "img_attn_V", colors_img["V"]),
                           ("img_O", "img_attn_O", colors_img["O"])]:
        ax.plot(blocks, get_metric_series(component_groups[key], "stable_rank"), label=label, color=c, lw=1.5)
    ax.set_title("Stable Rank — Img Attention")
    ax.set_xlabel("Block")
    ax.set_ylabel("Stable rank")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    for label, key, c in [("txt_Q", "txt_attn_Q", colors_txt["Q"]),
                           ("txt_K", "txt_attn_K", colors_txt["K"]),
                           ("txt_V", "txt_attn_V", colors_txt["V"]),
                           ("txt_O", "txt_attn_O", colors_txt["O"])]:
        ax.plot(blocks, get_metric_series(component_groups[key], "stable_rank"), label=label, color=c, lw=1.5)
    ax.set_title("Stable Rank — Txt Attention")
    ax.set_xlabel("Block")
    ax.set_ylabel("Stable rank")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 2. Effective rank
    ax = axes[0, 2]
    for label, key, c in [("img_Q", "img_attn_Q", colors_img["Q"]),
                           ("img_O", "img_attn_O", colors_img["O"]),
                           ("txt_Q", "txt_attn_Q", colors_txt["Q"]),
                           ("txt_O", "txt_attn_O", colors_txt["O"])]:
        ax.plot(blocks, get_metric_series(component_groups[key], "effective_rank"), label=label, color=c, lw=1.5)
    ax.set_title("Effective Rank (Roy & Vetterli)")
    ax.set_xlabel("Block")
    ax.set_ylabel("Effective rank")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 3. Spectral norm
    ax = axes[1, 0]
    for label, key, c in [("img_Q", "img_attn_Q", colors_img["Q"]),
                           ("img_O", "img_attn_O", colors_img["O"]),
                           ("img_mlp_up", "img_mlp_up", colors_mlp["img_up"]),
                           ("img_mlp_dn", "img_mlp_down", colors_mlp["img_down"])]:
        ax.plot(blocks, get_metric_series(component_groups[key], "spectral_norm"), label=label, color=c, lw=1.5)
    ax.set_title("Spectral Norm (σ_max) — Img Stream")
    ax.set_xlabel("Block")
    ax.set_ylabel("σ_max")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    for label, key, c in [("txt_Q", "txt_attn_Q", colors_txt["Q"]),
                           ("txt_O", "txt_attn_O", colors_txt["O"]),
                           ("txt_mlp_up", "txt_mlp_up", colors_mlp["txt_up"]),
                           ("txt_mlp_dn", "txt_mlp_down", colors_mlp["txt_down"])]:
        ax.plot(blocks, get_metric_series(component_groups[key], "spectral_norm"), label=label, color=c, lw=1.5)
    ax.set_title("Spectral Norm (σ_max) — Txt Stream")
    ax.set_xlabel("Block")
    ax.set_ylabel("σ_max")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 4. rank_99 / full_rank ratio (effective compression)
    ax = axes[1, 2]
    for label, key, c in [("img_Q", "img_attn_Q", colors_img["Q"]),
                           ("img_O", "img_attn_O", colors_img["O"]),
                           ("txt_Q", "txt_attn_Q", colors_txt["Q"]),
                           ("txt_O", "txt_attn_O", colors_txt["O"]),
                           ("img_mlp_up", "img_mlp_up", colors_mlp["img_up"]),
                           ("txt_mlp_up", "txt_mlp_up", colors_mlp["txt_up"])]:
        r99 = get_metric_series(component_groups[key], "rank_99")
        full = get_metric_series(component_groups[key], "full_rank")
        ratio = [r / (fu + 1e-8) for r, fu in zip(r99, full)]
        ax.plot(blocks, ratio, label=label, color=c, lw=1.5)
    ax.set_title("Rank-99% / Full Rank\n(lower = more compressible)")
    ax.set_xlabel("Block")
    ax.set_ylabel("Compression ratio")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 5. MLP stable rank
    ax = axes[2, 0]
    ax.plot(blocks, get_metric_series(component_groups["img_mlp_up"], "stable_rank"), label="img_mlp_up", color=colors_mlp["img_up"], lw=2)
    ax.plot(blocks, get_metric_series(component_groups["img_mlp_down"], "stable_rank"), label="img_mlp_down", color=colors_mlp["img_down"], lw=2)
    ax.plot(blocks, get_metric_series(component_groups["txt_mlp_up"], "stable_rank"), label="txt_mlp_up", color=colors_mlp["txt_up"], lw=2, linestyle="--")
    ax.plot(blocks, get_metric_series(component_groups["txt_mlp_down"], "stable_rank"), label="txt_mlp_down", color=colors_mlp["txt_down"], lw=2, linestyle="--")
    ax.set_title("Stable Rank — MLP Layers")
    ax.set_xlabel("Block")
    ax.set_ylabel("Stable rank")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 6. AdaLN modulation effective rank
    ax = axes[2, 1]
    ax.plot(blocks, get_metric_series(component_groups["img_mod"], "effective_rank"), label="img_mod", color="#7B1FA2", lw=2)
    ax.plot(blocks, get_metric_series(component_groups["txt_mod"], "effective_rank"), label="txt_mod", color="#CE93D8", lw=2, linestyle="--")
    ax.plot(blocks, get_metric_series(component_groups["img_mod"], "stable_rank"), label="img_mod stable", color="#7B1FA2", lw=2, linestyle=":")
    ax.plot(blocks, get_metric_series(component_groups["txt_mod"], "stable_rank"), label="txt_mod stable", color="#CE93D8", lw=2, linestyle="-.")
    ax.set_title("Modulation (AdaLN) Rank")
    ax.set_xlabel("Block")
    ax.set_ylabel("Rank")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 7. Singular value spectra for selected blocks (early/mid/late)
    ax = axes[2, 2]
    selected_blocks = [0, 10, 20, 30, 40, 50, 59]
    cmap = plt.cm.viridis(np.linspace(0, 1, len(selected_blocks)))
    for i, blk in enumerate(selected_blocks):
        sv = block_metrics.get(blk, {}).get("attn.to_q.weight", {}).get("sv_top10", [])
        if sv:
            sv_arr = np.array(sv)
            ax.semilogy(range(len(sv_arr)), sv_arr / (sv_arr[0] + 1e-12),
                       color=cmap[i], label=f"blk {blk}", lw=1.5, marker="o", markersize=4)
    ax.set_title("Normalized SV Spectrum (img_Q)\nTop-10 singular values")
    ax.set_xlabel("Singular value index")
    ax.set_ylabel("σ_i / σ_0 (log scale)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_svd_rank.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {FIG_DIR}/02_svd_rank.png")

    # Print top findings
    print("\n=== Key SVD Findings ===")
    for comp_label, comp_key in [("img_Q", "img_attn_Q"), ("img_O", "img_attn_O"),
                                  ("img_mlp_up", "img_mlp_up"), ("txt_Q", "txt_attn_Q")]:
        stbl = get_metric_series(component_groups[comp_key], "stable_rank")
        eff = get_metric_series(component_groups[comp_key], "effective_rank")
        stbl = [v for v in stbl if not np.isnan(v)]
        eff = [v for v in eff if not np.isnan(v)]
        if stbl:
            print(f"  {comp_label:<15}: stable_rank mean={np.mean(stbl):.1f}  "
                  f"eff_rank mean={np.mean(eff):.1f}  "
                  f"range=[{min(stbl):.1f}, {max(stbl):.1f}]")

    # Save
    with open(OUT_DIR / "02_svd_rank.json", "w") as fj:
        json.dump(all_svd, fj, indent=2)
    print(f"Saved: {OUT_DIR}/02_svd_rank.json")


if __name__ == "__main__":
    main()
