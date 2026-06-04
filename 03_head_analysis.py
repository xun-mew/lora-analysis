"""
Tool 03: Attention Head Analysis
Inspired by:
- "Are Sixteen Heads Really Better than One?" (Michel et al. 2019)
- "What Does BERT Look at? An Analysis of BERT's Attention" (Clark et al. 2019)
- "Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting" (Voita et al. 2019)
- "Attention is not only a weight: Understanding Parameter Importance in Transformer" (He et al.)

Metrics:
- Per-head weight norm (proxy for head importance)
- Head redundancy: pairwise cosine similarity between Q/K projections (per block)
- Head diversity: how distinct are different heads' subspaces
- Head anisotropy: within each head, how spread is the energy across dimensions
- Img heads vs Txt heads comparison
"""
import sys, json, re
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from safetensors import safe_open
from tqdm import tqdm

MODEL_PATH = "/data/xun/checkpoints/ptv03-qwen-image-260202/ema.safetensors"
OUT_DIR = Path(__file__).parent / "outputs"
FIG_DIR = Path(__file__).parent / "figures"
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HIDDEN_DIM = 3072
HEAD_DIM = 128
N_HEADS = HIDDEN_DIM // HEAD_DIM  # 24


def analyze_heads_in_block(W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor):
    """
    W_q: [hidden, hidden] = [3072, 3072]
    Split into N_HEADS heads along output dim.
    Returns per-head metrics and cross-head similarity matrix.
    """
    W_q = W_q.float()
    W_k = W_k.float()
    W_v = W_v.float()

    # Reshape to [n_heads, head_dim, in_dim]
    W_q_heads = W_q.reshape(N_HEADS, HEAD_DIM, -1)  # [24, 128, 3072]
    W_k_heads = W_k.reshape(N_HEADS, HEAD_DIM, -1)
    W_v_heads = W_v.reshape(N_HEADS, HEAD_DIM, -1)

    # Per-head Frobenius norm (importance proxy)
    q_norms = W_q_heads.reshape(N_HEADS, -1).norm(dim=1)  # [24]
    k_norms = W_k_heads.reshape(N_HEADS, -1).norm(dim=1)
    v_norms = W_v_heads.reshape(N_HEADS, -1).norm(dim=1)

    # Head redundancy: pairwise cosine similarity between Q heads
    # Each head as a flat vector
    q_flat = W_q_heads.reshape(N_HEADS, -1)
    q_flat_norm = q_flat / (q_flat.norm(dim=1, keepdim=True) + 1e-12)
    cosine_sim = (q_flat_norm @ q_flat_norm.T)  # [24, 24]

    # Off-diagonal mean cosine similarity (redundancy score)
    mask = ~torch.eye(N_HEADS, dtype=torch.bool, device=W_q.device)
    mean_redundancy = cosine_sim[mask].abs().mean().item()

    # Head importance: singular value of each head's Q projection
    head_sv_max = []
    head_stable_rank = []
    for h in range(N_HEADS):
        wh = W_q_heads[h]  # [128, 3072]
        sv = torch.linalg.svdvals(wh)
        head_sv_max.append(sv[0].item())
        sr = wh.pow(2).sum().item() / (sv[0].item()**2 + 1e-12)
        head_stable_rank.append(sr)

    return {
        "q_norms": q_norms.tolist(),
        "k_norms": k_norms.tolist(),
        "v_norms": v_norms.tolist(),
        "mean_redundancy": mean_redundancy,
        "head_sv_max": head_sv_max,
        "head_stable_rank": head_stable_rank,
        "cosine_sim_matrix": cosine_sim.cpu().tolist(),
    }


def main():
    print("=" * 70)
    print("ATTENTION HEAD ANALYSIS")
    print("=" * 70)
    print(f"Device: {DEVICE} | N_HEADS={N_HEADS} HEAD_DIM={HEAD_DIM}")

    with safe_open(MODEL_PATH, framework="pt", device="cpu") as f:
        keys = list(f.keys())

    n_blocks = max(int(re.match(r'transformer_blocks\.(\d+)', k).group(1))
                   for k in keys if k.startswith("transformer_blocks.")) + 1

    img_results = []
    txt_results = []

    print(f"Analyzing attention heads in {n_blocks} blocks...")
    with safe_open(MODEL_PATH, framework="pt", device=DEVICE) as f:
        for blk in tqdm(range(n_blocks)):
            # Image stream heads
            Wq = f.get_tensor(f"transformer_blocks.{blk}.attn.to_q.weight").to(DEVICE)
            Wk = f.get_tensor(f"transformer_blocks.{blk}.attn.to_k.weight").to(DEVICE)
            Wv = f.get_tensor(f"transformer_blocks.{blk}.attn.to_v.weight").to(DEVICE)
            img_results.append(analyze_heads_in_block(Wq, Wk, Wv))
            del Wq, Wk, Wv

            # Text stream heads
            Wq = f.get_tensor(f"transformer_blocks.{blk}.attn.add_q_proj.weight").to(DEVICE)
            Wk = f.get_tensor(f"transformer_blocks.{blk}.attn.add_k_proj.weight").to(DEVICE)
            Wv = f.get_tensor(f"transformer_blocks.{blk}.attn.add_v_proj.weight").to(DEVICE)
            txt_results.append(analyze_heads_in_block(Wq, Wk, Wv))
            del Wq, Wk, Wv

            if DEVICE == "cuda":
                torch.cuda.empty_cache()

    blocks = list(range(n_blocks))
    img_redundancy = [r["mean_redundancy"] for r in img_results]
    txt_redundancy = [r["mean_redundancy"] for r in txt_results]
    img_sv_max_mean = [np.mean(r["head_sv_max"]) for r in img_results]
    txt_sv_max_mean = [np.mean(r["head_sv_max"]) for r in txt_results]
    img_stable_rank_mean = [np.mean(r["head_stable_rank"]) for r in img_results]
    txt_stable_rank_mean = [np.mean(r["head_stable_rank"]) for r in txt_results]

    # Per-head norm heatmaps (block x head)
    img_q_norms = np.array([r["q_norms"] for r in img_results])  # [60, 24]
    txt_q_norms = np.array([r["q_norms"] for r in txt_results])
    img_sr_mat = np.array([r["head_stable_rank"] for r in img_results])
    txt_sr_mat = np.array([r["head_stable_rank"] for r in txt_results])

    # ---- Plotting ----
    fig = plt.figure(figsize=(24, 20))
    fig.suptitle("Attention Head Analysis — 60 Blocks × 24 Heads\nptv03-qwen-image-260202", fontsize=14)

    gs = plt.GridSpec(3, 4, figure=fig, hspace=0.35, wspace=0.35)

    # 1. Head redundancy per block
    ax = fig.add_subplot(gs[0, :2])
    ax.plot(blocks, img_redundancy, label="img stream", color="#1565C0", lw=2)
    ax.plot(blocks, txt_redundancy, label="txt stream", color="#B71C1C", lw=2, linestyle="--")
    ax.axhline(np.mean(img_redundancy), color="#1565C0", alpha=0.4, linestyle=":")
    ax.axhline(np.mean(txt_redundancy), color="#B71C1C", alpha=0.4, linestyle=":")
    ax.set_title("Head Redundancy: Mean |Cosine Similarity| Between Q Heads\n(higher = more redundant heads)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Mean |cosine sim|")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Head Q-norm spread (std across heads per block) — head diversity
    img_q_norm_std = img_q_norms.std(axis=1)
    txt_q_norm_std = txt_q_norms.std(axis=1)
    ax = fig.add_subplot(gs[0, 2:])
    ax.plot(blocks, img_q_norm_std, label="img Q norm std", color="#1565C0", lw=2)
    ax.plot(blocks, txt_q_norm_std, label="txt Q norm std", color="#B71C1C", lw=2, linestyle="--")
    ax.set_title("Head Q-Projection Norm Std Across Heads per Block\n(higher = more specialized heads)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Std of head norms")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Heatmap: img head Q-norms (block × head)
    ax = fig.add_subplot(gs[1, :2])
    im = ax.imshow(img_q_norms.T, aspect="auto", cmap="viridis")
    ax.set_title("Img Stream: Q-Projection Norm per (Block, Head)\n(each column = one block)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Head index")
    plt.colorbar(im, ax=ax)

    # 4. Heatmap: txt head Q-norms
    ax = fig.add_subplot(gs[1, 2:])
    im = ax.imshow(txt_q_norms.T, aspect="auto", cmap="plasma")
    ax.set_title("Txt Stream: Q-Projection Norm per (Block, Head)\n(each column = one block)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Head index")
    plt.colorbar(im, ax=ax)

    # 5. Cosine similarity matrix for early/mid/late blocks
    selected = [0, 29, 59]
    for i, blk in enumerate(selected):
        ax = fig.add_subplot(gs[2, i])
        csm = np.array(img_results[blk]["cosine_sim_matrix"])
        sns.heatmap(np.abs(csm), ax=ax, vmin=0, vmax=1, cmap="Blues",
                    xticklabels=False, yticklabels=False, cbar=True)
        ax.set_title(f"Img Head Cosine Similarity\nBlock {blk}")

    ax = fig.add_subplot(gs[2, 3])
    ax.plot(blocks, img_stable_rank_mean, label="img mean head stable_rank", color="#1565C0", lw=2)
    ax.plot(blocks, txt_stable_rank_mean, label="txt mean head stable_rank", color="#B71C1C", lw=2, linestyle="--")
    ax.set_title("Mean Per-Head Stable Rank\n(Q projection, 128×3072)")
    ax.set_xlabel("Block index")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.savefig(FIG_DIR / "03_head_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {FIG_DIR}/03_head_analysis.png")

    # Summary
    print("\n=== Head Analysis Summary ===")
    print(f"Img stream mean redundancy: {np.mean(img_redundancy):.4f} "
          f"(range [{min(img_redundancy):.3f}, {max(img_redundancy):.3f}])")
    print(f"Txt stream mean redundancy: {np.mean(txt_redundancy):.4f} "
          f"(range [{min(txt_redundancy):.3f}, {max(txt_redundancy):.3f}])")

    # Identify most redundant blocks
    print("\nTop-5 most redundant img blocks:")
    top5_img = sorted(range(n_blocks), key=lambda i: img_redundancy[i], reverse=True)[:5]
    for i in top5_img:
        print(f"  Block {i:2d}: redundancy={img_redundancy[i]:.4f}")

    print("\nTop-5 most redundant txt blocks:")
    top5_txt = sorted(range(n_blocks), key=lambda i: txt_redundancy[i], reverse=True)[:5]
    for i in top5_txt:
        print(f"  Block {i:2d}: redundancy={txt_redundancy[i]:.4f}")

    # Save
    out_data = {
        "img_results": [{k: v for k, v in r.items() if k != "cosine_sim_matrix"} for r in img_results],
        "txt_results": [{k: v for k, v in r.items() if k != "cosine_sim_matrix"} for r in txt_results],
        "img_redundancy": img_redundancy,
        "txt_redundancy": txt_redundancy,
    }
    with open(OUT_DIR / "03_head_analysis.json", "w") as fj:
        json.dump(out_data, fj, indent=2)
    print(f"Saved: {OUT_DIR}/03_head_analysis.json")


if __name__ == "__main__":
    main()
