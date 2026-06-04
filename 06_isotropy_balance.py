"""
Tool 06: Isotropy, Img/Txt Stream Balance & Layer Importance
Inspired by:
- "Isotropy in the Contextual Embedding Space: Clusters and Manifolds" (Ethayarajh 2019)
- "All Bark and No Bite: Rethinking the Activation Functions of Large Language Models"
- "Measuring and Improving Consistency in Pretrained Language Models"
- "Layer-Wise Analysis of a Self-supervised Speech Representation Model" (Pasad et al. 2021)

Metrics:
1. Weight isotropy: how uniformly distributed are singular values?
   isotropy = (1/d * sum(exp(σ_i))) / (1/d * sum(σ_i))  [per Ethayarajh]
   Or simpler: variance of normalized singular values (lower = more isotropic)

2. Img/Txt stream balance:
   - At each block, how do the img vs txt weight norms compare?
   - Ratio of img_attn_norm / txt_attn_norm per block

3. MLP/Attention balance:
   - Ratio of MLP Frobenius norm vs Attention Frobenius norm per block
   - Tells us whether attention or MLP dominates each block

4. Input/Output norm ratio:
   - Ratio of up-proj vs down-proj norms
   - In MLP: gate/up norms vs down norms

5. Gradient-free layer importance proxy:
   - Frobenius norm × effective rank (both needed for useful transformation)
   - "magnitude-rank product" as importance score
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


def compute_isotropy(W: torch.Tensor) -> float:
    """Isotropy: 1.0 = perfectly isotropic (uniform singular values), < 1.0 = anisotropic."""
    W = W.float()
    if W.dim() > 2:
        W = W.reshape(W.shape[0], -1)
    sv = torch.linalg.svdvals(W).abs()
    sv = sv[sv > 1e-12]
    if len(sv) < 2:
        return 0.0
    # Normalized coefficient of variation: lower CV = more isotropic
    mean = sv.mean().item()
    std = sv.std().item()
    cv = std / (mean + 1e-12)
    # Convert to isotropy score in [0,1]: 1/(1+CV)
    return 1.0 / (1.0 + cv)


def frob_norm(W: torch.Tensor) -> float:
    return W.float().norm().item()


def importance_score(W: torch.Tensor) -> float:
    """Magnitude-rank product: Frobenius norm × effective rank."""
    W = W.float()
    if W.dim() > 2:
        W = W.reshape(W.shape[0], -1)
    frob = W.norm().item()
    sv = torch.linalg.svdvals(W).abs()
    sv_sum = sv.sum().item()
    if sv_sum > 1e-12:
        p = sv / sv_sum
        p = p[p > 1e-12]
        eff_rank = torch.exp(-(p * p.log()).sum()).item()
    else:
        eff_rank = 0.0
    return frob * eff_rank


def main():
    print("=" * 70)
    print("ISOTROPY, STREAM BALANCE & LAYER IMPORTANCE")
    print("=" * 70)

    with safe_open(MODEL_PATH, framework="pt", device="cpu") as f:
        keys = list(f.keys())

    n_blocks = max(int(re.match(r'transformer_blocks\.(\d+)', k).group(1))
                   for k in keys if k.startswith("transformer_blocks.")) + 1

    results = []
    print(f"Analyzing {n_blocks} blocks...")

    with safe_open(MODEL_PATH, framework="pt", device=DEVICE) as f:
        for blk in tqdm(range(n_blocks)):
            def get(key):
                return f.get_tensor(f"transformer_blocks.{blk}.{key}").to(DEVICE)

            # Load all key weights
            img_q = get("attn.to_q.weight")
            img_k = get("attn.to_k.weight")
            img_v = get("attn.to_v.weight")
            img_o = get("attn.to_out.0.weight")
            txt_q = get("attn.add_q_proj.weight")
            txt_k = get("attn.add_k_proj.weight")
            txt_v = get("attn.add_v_proj.weight")
            txt_o = get("attn.to_add_out.weight")
            img_mlp_up = get("img_mlp.net.0.proj.weight")
            img_mlp_dn = get("img_mlp.net.2.weight")
            txt_mlp_up = get("txt_mlp.net.0.proj.weight")
            txt_mlp_dn = get("txt_mlp.net.2.weight")
            img_mod = get("img_mod.1.weight")
            txt_mod = get("txt_mod.1.weight")

            r = {}

            # Isotropy
            r["iso_img_q"] = compute_isotropy(img_q)
            r["iso_img_o"] = compute_isotropy(img_o)
            r["iso_txt_q"] = compute_isotropy(txt_q)
            r["iso_txt_o"] = compute_isotropy(txt_o)
            r["iso_img_mlp_up"] = compute_isotropy(img_mlp_up)
            r["iso_img_mlp_dn"] = compute_isotropy(img_mlp_dn)
            r["iso_img_mod"] = compute_isotropy(img_mod)

            # Stream balance (img vs txt norms)
            img_attn_norm = frob_norm(img_q) + frob_norm(img_k) + frob_norm(img_v) + frob_norm(img_o)
            txt_attn_norm = frob_norm(txt_q) + frob_norm(txt_k) + frob_norm(txt_v) + frob_norm(txt_o)
            img_mlp_norm = frob_norm(img_mlp_up) + frob_norm(img_mlp_dn)
            txt_mlp_norm = frob_norm(txt_mlp_up) + frob_norm(txt_mlp_dn)

            r["img_attn_norm"] = img_attn_norm
            r["txt_attn_norm"] = txt_attn_norm
            r["img_mlp_norm"] = img_mlp_norm
            r["txt_mlp_norm"] = txt_mlp_norm
            r["img_mod_norm"] = frob_norm(img_mod)
            r["txt_mod_norm"] = frob_norm(txt_mod)

            # Balance ratios
            r["img_txt_attn_ratio"] = img_attn_norm / (txt_attn_norm + 1e-12)
            r["img_txt_mlp_ratio"] = img_mlp_norm / (txt_mlp_norm + 1e-12)
            r["attn_mlp_ratio_img"] = img_attn_norm / (img_mlp_norm + 1e-12)
            r["attn_mlp_ratio_txt"] = txt_attn_norm / (txt_mlp_norm + 1e-12)

            # MLP up/down norm ratio (asymmetry)
            r["mlp_up_dn_ratio_img"] = frob_norm(img_mlp_up) / (frob_norm(img_mlp_dn) + 1e-12)
            r["mlp_up_dn_ratio_txt"] = frob_norm(txt_mlp_up) / (frob_norm(txt_mlp_dn) + 1e-12)

            # Importance scores
            r["imp_img_q"] = importance_score(img_q)
            r["imp_img_o"] = importance_score(img_o)
            r["imp_txt_q"] = importance_score(txt_q)
            r["imp_img_mlp_up"] = importance_score(img_mlp_up)
            r["imp_img_mod"] = importance_score(img_mod)

            # Total block importance (sum of all components)
            r["block_importance_img"] = r["imp_img_q"] + r["imp_img_o"] + r["imp_img_mlp_up"]
            r["block_importance_txt"] = r["imp_txt_q"] + importance_score(txt_o) + importance_score(txt_mlp_up)

            # Clean up
            del img_q, img_k, img_v, img_o, txt_q, txt_k, txt_v, txt_o
            del img_mlp_up, img_mlp_dn, txt_mlp_up, txt_mlp_dn, img_mod, txt_mod
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

            results.append(r)

    blocks = list(range(n_blocks))

    def series(key):
        return [r[key] for r in results]

    # ---- Plotting ----
    fig = plt.figure(figsize=(24, 22))
    fig.suptitle("Isotropy, Stream Balance & Layer Importance\nptv03-qwen-image-260202", fontsize=14)
    gs = plt.GridSpec(4, 3, figure=fig, hspace=0.4, wspace=0.35)

    # 1. Isotropy per block
    ax = fig.add_subplot(gs[0, :2])
    ax.plot(blocks, series("iso_img_q"), label="img_Q", color="#1565C0", lw=2)
    ax.plot(blocks, series("iso_img_o"), label="img_O", color="#42A5F5", lw=2, linestyle="--")
    ax.plot(blocks, series("iso_txt_q"), label="txt_Q", color="#B71C1C", lw=2)
    ax.plot(blocks, series("iso_txt_o"), label="txt_O", color="#EF9A9A", lw=2, linestyle="--")
    ax.plot(blocks, series("iso_img_mlp_up"), label="img_mlp_up", color="#2E7D32", lw=2, linestyle=":")
    ax.set_title("Weight Isotropy per Block\n(1=uniform SV distribution, lower=more structured/anisotropic)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Isotropy score")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    # 2. Img vs Txt modulation isotropy
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(blocks, series("iso_img_mod"), label="img_mod", color="#7B1FA2", lw=2)
    ax.set_title("Modulation (AdaLN) Isotropy\n(low = conditioning is highly structured)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Isotropy")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 3. Img/Txt stream balance
    ax = fig.add_subplot(gs[1, :2])
    ax.plot(blocks, series("img_txt_attn_ratio"), label="img/txt attn norm ratio", color="#1565C0", lw=2)
    ax.plot(blocks, series("img_txt_mlp_ratio"), label="img/txt mlp norm ratio", color="#2E7D32", lw=2)
    ax.axhline(1.0, color="black", linestyle="--", lw=1, label="balanced (=1)")
    ax.set_title("Img/Txt Stream Weight Norm Ratio per Block\n(>1 = img dominant, <1 = txt dominant)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Img norm / Txt norm")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 4. Attention/MLP balance
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(blocks, series("attn_mlp_ratio_img"), label="img: attn/mlp", color="#1565C0", lw=2)
    ax.plot(blocks, series("attn_mlp_ratio_txt"), label="txt: attn/mlp", color="#B71C1C", lw=2)
    ax.axhline(1.0, color="black", linestyle="--", lw=1)
    ax.set_title("Attention/MLP Norm Ratio per Block")
    ax.set_xlabel("Block index")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 5. Layer importance scores
    ax = fig.add_subplot(gs[2, :2])
    imp_img = series("block_importance_img")
    imp_txt = series("block_importance_txt")
    # Normalize
    imp_img_n = np.array(imp_img) / max(imp_img)
    imp_txt_n = np.array(imp_txt) / max(imp_txt)
    x = np.array(blocks)
    width = 0.4
    ax.bar(x - width/2, imp_img_n, width, label="img stream", color="#1565C0", alpha=0.7)
    ax.bar(x + width/2, imp_txt_n, width, label="txt stream", color="#B71C1C", alpha=0.7)
    ax.set_title("Relative Block Importance (Frob×EffRank)\nNormalized to max=1")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Relative importance")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    # 6. MLP up/down asymmetry
    ax = fig.add_subplot(gs[2, 2])
    ax.plot(blocks, series("mlp_up_dn_ratio_img"), label="img: up/down ratio", color="#2E7D32", lw=2)
    ax.plot(blocks, series("mlp_up_dn_ratio_txt"), label="txt: up/down ratio", color="#E65100", lw=2)
    ax.axhline(1.0, color="black", linestyle="--", lw=1)
    ax.set_title("MLP Up/Down Weight Norm Ratio\n(!=1 = asymmetric encoding/decoding)")
    ax.set_xlabel("Block index")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 7. Combined heatmap of importance scores
    ax = fig.add_subplot(gs[3, :])
    metrics = ["imp_img_q", "imp_img_o", "imp_txt_q", "imp_img_mlp_up", "imp_img_mod"]
    metric_labels = ["img_Q", "img_O", "txt_Q", "img_mlp_up", "img_mod"]
    hm_data = np.array([series(m) for m in metrics])
    # Normalize each row
    hm_data_n = hm_data / (hm_data.max(axis=1, keepdims=True) + 1e-12)
    im = ax.imshow(hm_data_n, aspect="auto", cmap="hot")
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels(metric_labels, fontsize=9)
    ax.set_xlabel("Block index")
    ax.set_title("Component Importance Heatmap (normalized by row max)\nHot=high importance")
    plt.colorbar(im, ax=ax, fraction=0.02)

    fig.savefig(FIG_DIR / "06_isotropy_balance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {FIG_DIR}/06_isotropy_balance.png")

    # Summary findings
    print("\n=== Isotropy Summary ===")
    for key, label in [("iso_img_q", "img_Q"), ("iso_txt_q", "txt_Q"),
                        ("iso_img_mlp_up", "img_mlp"), ("iso_img_mod", "img_mod")]:
        vals = series(key)
        print(f"  {label:<15}: mean={np.mean(vals):.3f}  min={min(vals):.3f} at blk {np.argmin(vals)}")

    print("\n=== Block Importance (Top-10 Img Stream) ===")
    imp_img = series("block_importance_img")
    top10 = sorted(range(n_blocks), key=lambda i: imp_img[i], reverse=True)[:10]
    for blk in top10:
        print(f"  Block {blk:2d}: score={imp_img[blk]:.2f}")

    print("\n=== Stream Balance ===")
    ratios = series("img_txt_attn_ratio")
    print(f"  Img/Txt attn ratio: mean={np.mean(ratios):.3f}  "
          f"min blk={np.argmin(ratios)} ({min(ratios):.3f})  "
          f"max blk={np.argmax(ratios)} ({max(ratios):.3f})")

    # Save
    with open(OUT_DIR / "06_isotropy_balance.json", "w") as fj:
        json.dump({"block_results": [{k: float(v) for k, v in r.items()} for r in results]}, fj, indent=2)
    print(f"Saved: {OUT_DIR}/06_isotropy_balance.json")


if __name__ == "__main__":
    main()
