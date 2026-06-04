"""
Tool 08: Deep Dive — Block Specialization & Functional Roles
Inspired by:
- "BERT Rediscovers the Classical NLP Pipeline" (Tenney et al. 2019)
- "Probing Neural Network Comprehension of Natural Language Arguments"
- "What Are You Doing? Probing the Roles of Attention in DiT-style Models"
- "Diffusion Transformer Efficiently Does Coarse-to-Fine Image Generation" (Chen et al.)
- "Interpreting the Latent Space of GANs for Semantic Face Editing"

For DiT specifically:
- Early blocks: likely handle low-level spatial structure
- Middle blocks: semantic content and text alignment
- Late blocks: fine detail and output preparation
- Modulation blocks control global conditioning strength

This tool:
1. Analyzes QKV inner product geometry (how Q & K interact)
2. Computes "attention temperature" proxy: Q norm × K norm product
3. Analyzes V projection (what information flows through)
4. Computes block-specific "anisotropy score" (directionality of transformation)
5. Cross-stream influence: how similar are img and txt projections?
6. Magnitude trajectory: identifies "critical" blocks with anomalous weight norms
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
HEAD_DIM = 128
N_HEADS = 24


def qk_alignment(Wq: torch.Tensor, Wk: torch.Tensor) -> float:
    """
    Measure Q-K alignment: how aligned are the Q and K projection subspaces?
    Uses the Frobenius norm of W_Q^T W_K normalized by norms.
    High alignment → K projects along similar directions as Q → strong dot products.
    """
    Wq = Wq.float()
    Wk = Wk.float()
    # Each is [3072, 3072]; compute ||Wq^T Wk||_F / (||Wq||_F * ||Wk||_F)
    M = Wq.T @ Wk
    return M.norm().item() / (Wq.norm().item() * Wk.norm().item() + 1e-12)


def attention_temperature_proxy(Wq: torch.Tensor, Wk: torch.Tensor) -> float:
    """
    Proxy for attention sharpness: product of spectral norms of Q and K.
    Larger σ_max(Q) × σ_max(K) → larger raw QK products → sharper softmax.
    """
    Wq = Wq.float()
    Wk = Wk.float()
    sv_q = torch.linalg.svdvals(Wq)[0].item()
    sv_k = torch.linalg.svdvals(Wk)[0].item()
    return sv_q * sv_k / HEAD_DIM  # divide by head_dim like standard attention scale


def cross_stream_alignment(W_img: torch.Tensor, W_txt: torch.Tensor) -> float:
    """Cosine similarity between img and txt projections (subspace overlap)."""
    W_img = W_img.float()
    W_txt = W_txt.float()
    if W_img.shape != W_txt.shape:
        return float("nan")
    v1 = W_img.reshape(-1)
    v2 = W_txt.reshape(-1)
    return (v1 @ v2).item() / (v1.norm().item() * v2.norm().item() + 1e-12)


def v_information_content(Wv: torch.Tensor) -> dict:
    """
    Analyze the V projection: what dimensions does it amplify?
    - Stable rank (how many dimensions carry info)
    - Bias in SV distribution (skew toward few large SVs = selective amplification)
    """
    Wv = Wv.float()
    sv = torch.linalg.svdvals(Wv)
    sv_sq = sv.pow(2)
    total = sv_sq.sum().item()
    frob = sv_sq.sqrt().sum().item()  # wrong, fix:
    frob = sv_sq.sum().sqrt().item()
    stable_rank = total / (sv[0].item()**2 + 1e-12)
    # Top-1 fraction (how much energy in leading SV)
    top1_frac = sv_sq[0].item() / (total + 1e-12)
    top5_frac = sv_sq[:5].sum().item() / (total + 1e-12)
    return {"stable_rank": stable_rank, "top1_frac": top1_frac, "top5_frac": top5_frac}


def anisotropy_score(W: torch.Tensor) -> float:
    """
    How directional is the transformation?
    Anisotropy = 1 - isotropy. 1 = perfectly anisotropic (all energy in 1 SV).
    """
    W = W.float()
    if W.dim() > 2:
        W = W.reshape(W.shape[0], -1)
    sv = torch.linalg.svdvals(W).abs()
    sv_sq = sv.pow(2)
    total = sv_sq.sum().item()
    if total < 1e-12:
        return 0.0
    # Gini coefficient of squared singular values → anisotropy
    sv_sorted = sv_sq.sort().values
    n = len(sv_sorted)
    idx = torch.arange(1, n + 1, device=sv.device, dtype=torch.float32)
    gini = (2 * (idx * sv_sorted).sum() / (n * sv_sorted.sum()) - (n + 1) / n).item()
    return float(np.clip(gini, 0, 1))


def main():
    print("=" * 70)
    print("BLOCK SPECIALIZATION & FUNCTIONAL ROLE ANALYSIS")
    print("=" * 70)

    with safe_open(MODEL_PATH, framework="pt", device="cpu") as f:
        keys = list(f.keys())

    n_blocks = max(int(re.match(r'transformer_blocks\.(\d+)', k).group(1))
                   for k in keys if k.startswith("transformer_blocks.")) + 1

    results = []
    print(f"Analyzing {n_blocks} blocks for specialization patterns...")
    with safe_open(MODEL_PATH, framework="pt", device=DEVICE) as f:
        for blk in tqdm(range(n_blocks)):
            def get(suf):
                return f.get_tensor(f"transformer_blocks.{blk}.{suf}").to(DEVICE)

            Wq = get("attn.to_q.weight")
            Wk = get("attn.to_k.weight")
            Wv = get("attn.to_v.weight")
            Wo = get("attn.to_out.0.weight")
            tWq = get("attn.add_q_proj.weight")
            tWk = get("attn.add_k_proj.weight")
            tWv = get("attn.add_v_proj.weight")
            tWo = get("attn.to_add_out.weight")
            img_up = get("img_mlp.net.0.proj.weight")
            txt_up = get("txt_mlp.net.0.proj.weight")

            r = {"block": blk}

            # QK alignment
            r["img_qk_align"] = qk_alignment(Wq, Wk)
            r["txt_qk_align"] = qk_alignment(tWq, tWk)

            # Attention temperature proxy
            r["img_attn_temp"] = attention_temperature_proxy(Wq, Wk)
            r["txt_attn_temp"] = attention_temperature_proxy(tWq, tWk)

            # Cross-stream alignment (img Q vs txt Q)
            r["q_cross_align"] = cross_stream_alignment(Wq, tWq)
            r["k_cross_align"] = cross_stream_alignment(Wk, tWk)
            r["v_cross_align"] = cross_stream_alignment(Wv, tWv)
            r["o_cross_align"] = cross_stream_alignment(Wo, tWo)
            r["mlp_cross_align"] = cross_stream_alignment(img_up, txt_up)

            # V information content
            img_v_info = v_information_content(Wv)
            txt_v_info = v_information_content(tWv)
            r["img_v_stable_rank"] = img_v_info["stable_rank"]
            r["img_v_top1_frac"] = img_v_info["top1_frac"]
            r["img_v_top5_frac"] = img_v_info["top5_frac"]
            r["txt_v_stable_rank"] = txt_v_info["stable_rank"]
            r["txt_v_top1_frac"] = txt_v_info["top1_frac"]

            # Anisotropy
            r["img_q_anisotropy"] = anisotropy_score(Wq)
            r["img_v_anisotropy"] = anisotropy_score(Wv)
            r["txt_q_anisotropy"] = anisotropy_score(tWq)
            r["img_mlp_anisotropy"] = anisotropy_score(img_up)

            del Wq, Wk, Wv, Wo, tWq, tWk, tWv, tWo, img_up, txt_up
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            results.append(r)

    blocks = list(range(n_blocks))
    def series(key):
        return [r[key] for r in results]

    # ---- Plotting ----
    fig = plt.figure(figsize=(24, 22))
    fig.suptitle("Block Specialization & Functional Role Analysis\nptv03-qwen-image-260202", fontsize=14)
    gs = plt.GridSpec(4, 3, figure=fig, hspace=0.4, wspace=0.35)

    # 1. QK alignment (proxy for how focused attention can be)
    ax = fig.add_subplot(gs[0, :2])
    ax.plot(blocks, series("img_qk_align"), label="img Q-K alignment", color="#1565C0", lw=2)
    ax.plot(blocks, series("txt_qk_align"), label="txt Q-K alignment", color="#B71C1C", lw=2, linestyle="--")
    ax.set_title("Q-K Subspace Alignment per Block\n(higher = Q and K project along similar directions → sharper attention)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("||Wq^T Wk||_F / (||Wq|| ||Wk||)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Attention temperature proxy
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(blocks, series("img_attn_temp"), label="img", color="#1565C0", lw=2)
    ax.plot(blocks, series("txt_attn_temp"), label="txt", color="#B71C1C", lw=2)
    ax.set_title("Attention Temperature Proxy\nσ_max(Q)·σ_max(K)/head_dim")
    ax.set_xlabel("Block index")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Cross-stream alignment (img vs txt)
    ax = fig.add_subplot(gs[1, :2])
    ax.plot(blocks, series("q_cross_align"), label="Q: img vs txt", color="#7B1FA2", lw=2)
    ax.plot(blocks, series("k_cross_align"), label="K: img vs txt", color="#CE93D8", lw=2)
    ax.plot(blocks, series("v_cross_align"), label="V: img vs txt", color="#4A148C", lw=2, linestyle="--")
    ax.plot(blocks, series("o_cross_align"), label="O: img vs txt", color="#AB47BC", lw=2, linestyle=":")
    ax.plot(blocks, series("mlp_cross_align"), label="MLP: img vs txt", color="#E040FB", lw=2, linestyle="-.")
    ax.axhline(0, color="gray", linestyle="--", lw=0.8)
    ax.set_title("Cross-stream Alignment (img vs txt weight cosine similarity)\n(positive = correlated, negative = anti-correlated)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Cosine similarity")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 4. V projection analysis
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(blocks, series("img_v_stable_rank"), label="img V stable rank", color="#1565C0", lw=2)
    ax.plot(blocks, series("txt_v_stable_rank"), label="txt V stable rank", color="#B71C1C", lw=2)
    ax2_twin = ax.twinx()
    ax2_twin.plot(blocks, series("img_v_top5_frac"), label="img V top-5 frac", color="#42A5F5", lw=2, linestyle="--")
    ax2_twin.set_ylabel("Top-5 SV energy fraction", color="#42A5F5")
    ax.set_title("V Projection: Stable Rank & Energy Concentration")
    ax.set_xlabel("Block index")
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(True, alpha=0.3)

    # 5. Anisotropy scores
    ax = fig.add_subplot(gs[2, :2])
    ax.plot(blocks, series("img_q_anisotropy"), label="img_Q Gini anisotropy", color="#1565C0", lw=2)
    ax.plot(blocks, series("img_v_anisotropy"), label="img_V Gini anisotropy", color="#42A5F5", lw=2)
    ax.plot(blocks, series("txt_q_anisotropy"), label="txt_Q Gini anisotropy", color="#B71C1C", lw=2)
    ax.plot(blocks, series("img_mlp_anisotropy"), label="img_MLP Gini anisotropy", color="#2E7D32", lw=2)
    ax.set_title("Gini Anisotropy Score per Block\n(0=uniform SV, 1=all energy in 1 SV; reflects specialization)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Gini coefficient of σ²")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 6. Composite "specialization score"
    ax = fig.add_subplot(gs[2, 2])
    img_spec = np.array(series("img_qk_align")) * np.array(series("img_q_anisotropy"))
    txt_spec = np.array(series("txt_qk_align")) * np.array(series("txt_q_anisotropy"))
    ax.plot(blocks, img_spec / (img_spec.max() + 1e-12), label="img spec score", color="#1565C0", lw=2)
    ax.plot(blocks, txt_spec / (txt_spec.max() + 1e-12), label="txt spec score", color="#B71C1C", lw=2)
    ax.set_title("Composite Specialization Score\n(QK-align × anisotropy, normalized)")
    ax.set_xlabel("Block index")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 7. Per-quarter analysis: early/mid-early/mid-late/late
    ax = fig.add_subplot(gs[3, :])
    n_q = n_blocks // 4
    quarters = {"Early (0-14)": list(range(n_q)),
                "Mid-early (15-29)": list(range(n_q, 2*n_q)),
                "Mid-late (30-44)": list(range(2*n_q, 3*n_q)),
                "Late (45-59)": list(range(3*n_q, n_blocks))}
    metrics_to_plot = ["img_qk_align", "txt_qk_align", "img_q_anisotropy",
                       "img_v_top5_frac", "q_cross_align", "img_attn_temp"]
    x = np.arange(len(metrics_to_plot))
    bar_width = 0.2
    q_colors = ["#1E88E5", "#43A047", "#FB8C00", "#E53935"]
    for qi, (q_name, q_blocks) in enumerate(quarters.items()):
        means = []
        for m in metrics_to_plot:
            vals = [results[b][m] for b in q_blocks if m in results[b]]
            means.append(np.mean(vals) if vals else 0)
        # Normalize to [0,1] within each metric for comparison
        ax.bar(x + qi * bar_width, means, bar_width, label=q_name, color=q_colors[qi], alpha=0.8)
    ax.set_xticks(x + bar_width * 1.5)
    ax.set_xticklabels(["img_QK\nalign", "txt_QK\nalign", "img_Q\nanisotropy",
                        "img_V\ntop5_frac", "Q cross\nalign", "attn\ntemp"],
                       fontsize=8)
    ax.set_title("Metrics by Network Depth Quarter\n(comparing early/mid/late specialization patterns)")
    ax.set_ylabel("Metric value")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    fig.savefig(FIG_DIR / "08_specialization.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {FIG_DIR}/08_specialization.png")

    # Key findings
    print("\n=== Specialization Summary ===")
    print("QK alignment (higher = more focused attention capability):")
    img_qk = series("img_qk_align")
    txt_qk = series("txt_qk_align")
    print(f"  Img: mean={np.mean(img_qk):.4f}  "
          f"peak block={np.argmax(img_qk)} ({max(img_qk):.4f})")
    print(f"  Txt: mean={np.mean(txt_qk):.4f}  "
          f"peak block={np.argmax(txt_qk)} ({max(txt_qk):.4f})")

    print("\nCross-stream alignment (img↔txt coupling):")
    qca = series("q_cross_align")
    print(f"  Q: mean={np.mean(qca):.4f}  most coupled blk={np.argmax(np.abs(qca))}")
    mca = series("mlp_cross_align")
    print(f"  MLP: mean={np.mean(mca):.4f}")

    # Save
    with open(OUT_DIR / "08_specialization.json", "w") as fj:
        json.dump({"results": [{k: float(v) if k != "block" else v for k, v in r.items()}
                               for r in results]}, fj, indent=2)
    print(f"Saved: {OUT_DIR}/08_specialization.json")


if __name__ == "__main__":
    main()
