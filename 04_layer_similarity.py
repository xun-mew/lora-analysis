"""
Tool 04: Cross-Layer Similarity via CKA & SVD-based SVCCA
Inspired by:
- "Similarity of Neural Network Representations Revisited" (Kornblith et al. 2019) [CKA]
- "SVCCA: Singular Vector Canonical Correlation Analysis" (Raghu et al. 2017)
- "Insights on Representational Similarity in Neural Networks with Centered Kernel Alignment"
- "Knowledge Distillation via the Target-aware Transformer"

We compare weight-space similarity (without activations):
- SVD-based subspace alignment: compare top-k singular vectors between layers
- Vectorized weight cosine similarity between same-type layers across blocks
- Identifies which blocks learn similar transformations (plateaus = redundant depth)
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
TOP_K_SV = 64  # number of singular vectors to compare


def subspace_similarity(W1: torch.Tensor, W2: torch.Tensor, k: int = TOP_K_SV) -> float:
    """
    Grassmann distance proxy: compare top-k left singular subspaces.
    Returns similarity in [0, 1], where 1 = identical subspace.
    """
    W1 = W1.float()
    W2 = W2.float()
    if W1.dim() > 2:
        W1 = W1.reshape(W1.shape[0], -1)
    if W2.dim() > 2:
        W2 = W2.reshape(W2.shape[0], -1)

    # Truncated SVD → top-k left singular vectors
    U1, _, _ = torch.linalg.svd(W1, full_matrices=False)
    U2, _, _ = torch.linalg.svd(W2, full_matrices=False)
    k1 = min(k, U1.shape[1])
    k2 = min(k, U2.shape[1])
    kk = min(k1, k2)
    U1 = U1[:, :kk]
    U2 = U2[:, :kk]

    # Squared Frobenius of cross-gram: ||U1^T U2||_F^2 / k
    M = U1.T @ U2
    sim = M.pow(2).sum().item() / kk
    return float(np.clip(sim, 0, 1))


def weight_cosine_sim(W1: torch.Tensor, W2: torch.Tensor) -> float:
    """Cosine similarity between flattened weight vectors."""
    v1 = W1.float().reshape(-1)
    v2 = W2.float().reshape(-1)
    norm1 = v1.norm().item()
    norm2 = v2.norm().item()
    if norm1 < 1e-12 or norm2 < 1e-12:
        return 0.0
    return (v1 @ v2).item() / (norm1 * norm2)


def main():
    print("=" * 70)
    print("CROSS-LAYER SIMILARITY ANALYSIS")
    print("=" * 70)
    print(f"Device: {DEVICE} | Top-k SVs: {TOP_K_SV}")

    with safe_open(MODEL_PATH, framework="pt", device="cpu") as f:
        keys = list(f.keys())

    n_blocks = max(int(re.match(r'transformer_blocks\.(\d+)', k).group(1))
                   for k in keys if k.startswith("transformer_blocks.")) + 1
    print(f"Blocks: {n_blocks}")

    # Component pairs to analyze
    components = {
        "img_Q": "attn.to_q.weight",
        "img_O": "attn.to_out.0.weight",
        "img_mlp_up": "img_mlp.net.0.proj.weight",
        "txt_Q": "attn.add_q_proj.weight",
        "txt_O": "attn.to_add_out.weight",
        "txt_mlp_up": "txt_mlp.net.0.proj.weight",
        "img_mod": "img_mod.1.weight",
    }

    # Load all target weights into memory (GPU if available)
    # For each component, build [n_blocks, ...] list
    print("\nLoading weight matrices...")
    weights = {comp: [] for comp in components}
    with safe_open(MODEL_PATH, framework="pt", device=DEVICE) as f:
        for blk in tqdm(range(n_blocks)):
            for comp, key_suffix in components.items():
                full_key = f"transformer_blocks.{blk}.{key_suffix}"
                W = f.get_tensor(full_key).to(DEVICE)
                weights[comp].append(W)

    # Build pairwise similarity matrices — OPTIMIZED: precompute SVDs first
    sim_matrices = {}
    print("\nComputing pairwise subspace similarities (precomputed SVD)...")
    for comp, Ws in weights.items():
        print(f"  {comp}: precomputing SVDs...")
        # Precompute top-k left singular vectors for each block
        Us = []
        for W in Ws:
            W_f = W.float()
            if W_f.dim() > 2:
                W_f = W_f.reshape(W_f.shape[0], -1)
            U, _, _ = torch.linalg.svd(W_f, full_matrices=False)
            k = min(TOP_K_SV, U.shape[1])
            Us.append(U[:, :k])
            del W_f

        print(f"  {comp}: computing {n_blocks*(n_blocks-1)//2} similarities...")
        sim = np.zeros((n_blocks, n_blocks))
        np.fill_diagonal(sim, 1.0)
        for i in range(n_blocks):
            for j in range(i + 1, n_blocks):
                kk = min(Us[i].shape[1], Us[j].shape[1])
                M = Us[i][:, :kk].T @ Us[j][:, :kk]
                s = float(np.clip(M.pow(2).sum().item() / kk, 0, 1))
                sim[i, j] = s
                sim[j, i] = s
        sim_matrices[comp] = sim
        del Us
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # Also compute consecutive-block similarity (layer-to-next similarity)
    consec_sim = {comp: [] for comp in components}
    for comp, Ws in weights.items():
        for i in range(n_blocks - 1):
            s = weight_cosine_sim(Ws[i], Ws[i + 1])
            consec_sim[comp].append(s)

    # Clean up GPU memory
    del weights
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # ---- Plotting ----
    fig = plt.figure(figsize=(26, 20))
    fig.suptitle("Cross-Layer Weight Similarity Analysis\nptv03-qwen-image-260202 (60 blocks)", fontsize=14)
    gs = plt.GridSpec(3, 4, figure=fig, hspace=0.4, wspace=0.35)

    # Similarity heatmaps for key components
    heatmap_comps = ["img_Q", "img_O", "img_mlp_up", "txt_Q", "txt_O", "txt_mlp_up"]
    cmap_list = ["Blues", "Greens", "Oranges", "Reds", "Purples", "YlOrRd"]
    positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]

    for (row, col), comp, cmap in zip(positions, heatmap_comps, cmap_list):
        ax = fig.add_subplot(gs[row, col])
        sim = sim_matrices[comp]
        im = ax.imshow(sim, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        ax.set_title(f"Subspace Similarity: {comp}", fontsize=9)
        ax.set_xlabel("Block")
        ax.set_ylabel("Block")
        plt.colorbar(im, ax=ax, fraction=0.04)

    # Img_mod similarity
    ax = fig.add_subplot(gs[0, 3])
    im = ax.imshow(sim_matrices["img_mod"], vmin=0, vmax=1, cmap="Greys", aspect="auto")
    ax.set_title("Subspace Similarity: img_mod\n(AdaLN conditioning)", fontsize=9)
    ax.set_xlabel("Block")
    ax.set_ylabel("Block")
    plt.colorbar(im, ax=ax, fraction=0.04)

    # Consecutive block similarity
    ax = fig.add_subplot(gs[1, 3])
    blocks_mid = list(range(n_blocks - 1))
    colors_map = {"img_Q": "#1565C0", "img_O": "#42A5F5", "img_mlp_up": "#2E7D32",
                  "txt_Q": "#B71C1C", "txt_O": "#E53935", "txt_mlp_up": "#E65100"}
    for comp in ["img_Q", "img_O", "img_mlp_up", "txt_Q", "txt_O", "txt_mlp_up"]:
        ax.plot(blocks_mid, consec_sim[comp], label=comp, color=colors_map[comp], lw=1.5, alpha=0.8)
    ax.set_title("Consecutive Block Cosine Similarity\n(weight-space; higher = redundant depth)")
    ax.set_xlabel("Block")
    ax.set_ylabel("Cosine sim")
    ax.legend(fontsize=6)
    ax.grid(True, alpha=0.3)

    # Diagonal vs off-diagonal analysis (block distance similarity decay)
    ax = fig.add_subplot(gs[2, :2])
    distances = range(1, 20)  # block distance
    for comp in ["img_Q", "img_mlp_up", "txt_Q", "txt_mlp_up"]:
        sim = sim_matrices[comp]
        mean_at_dist = []
        for d in distances:
            diag_vals = [sim[i, i+d] for i in range(n_blocks - d)]
            mean_at_dist.append(np.mean(diag_vals))
        ax.plot(list(distances), mean_at_dist, label=comp,
                color=colors_map.get(comp, "gray"), lw=2, marker="o", markersize=4)
    ax.set_title("Subspace Similarity vs Block Distance\n(decay rate indicates functional differentiation)")
    ax.set_xlabel("Block distance")
    ax.set_ylabel("Mean similarity")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Identify "plateu regions" in the network using clustering of similarity
    ax = fig.add_subplot(gs[2, 2:])
    sim = sim_matrices["img_Q"]
    # Plot row-mean similarity as function of block (high = surrounded by similar blocks)
    row_mean = sim.mean(axis=1)
    ax.plot(range(n_blocks), row_mean, color="#1565C0", lw=2, label="img_Q row-mean sim")
    sim2 = sim_matrices["txt_Q"]
    row_mean2 = sim2.mean(axis=1)
    ax.plot(range(n_blocks), row_mean2, color="#B71C1C", lw=2, linestyle="--", label="txt_Q row-mean sim")
    ax.set_title("Block's Mean Similarity to All Other Blocks\n(high = generic block, low = specialized)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Mean similarity")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.savefig(FIG_DIR / "04_layer_similarity.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {FIG_DIR}/04_layer_similarity.png")

    # Summary
    print("\n=== Cross-Layer Similarity Summary ===")
    for comp in components:
        sim = sim_matrices[comp]
        mask = ~np.eye(n_blocks, dtype=bool)
        off_diag = sim[mask]
        consec = consec_sim[comp]
        print(f"  {comp:<15}: mean_sim={np.mean(off_diag):.3f}  "
              f"consec_mean={np.mean(consec):.3f}  "
              f"first-vs-last={sim[0, n_blocks-1]:.3f}")

    # Save
    with open(OUT_DIR / "04_layer_similarity.json", "w") as fj:
        json.dump({
            "sim_matrices": {k: v.tolist() for k, v in sim_matrices.items()},
            "consec_sim": {k: [float(x) for x in v] for k, v in consec_sim.items()},
        }, fj, indent=2)
    print(f"Saved: {OUT_DIR}/04_layer_similarity.json")


if __name__ == "__main__":
    main()
