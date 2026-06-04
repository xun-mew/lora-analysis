"""
Tool 05: AdaLN Modulation & Timestep Conditioning Analysis
Inspired by:
- "DiT: Scalable Diffusion Models with Transformers" (Peebles & Xie 2023)
- "Analyzing Diffusion as Serial Reproduction"
- "Elucidating the Design Space of Diffusion-Based Generative Models" (Karras et al. 2022)
- "SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis"

AdaLN-Zero modulation in Flux-style DiT:
  img_mod output: [scale_attn, shift_attn, gate_attn, scale_mlp, shift_mlp, gate_mlp]
  Shape: [18432, 3072] → splits into 6 × [3072, 3072]

Analysis:
- Which blocks have the strongest modulation response (high-norm mod weights)
- Decompose shift vs scale vs gate contributions
- Compare img_mod vs txt_mod across blocks
- Singular spectrum of each modulation sub-matrix
- Identifies "conditioning-heavy" vs "autonomous" blocks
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
N_MOD = 6  # AdaLN outputs: scale_attn, shift_attn, gate_attn, scale_mlp, shift_mlp, gate_mlp
MOD_NAMES = ["scale_attn", "shift_attn", "gate_attn", "scale_mlp", "shift_mlp", "gate_mlp"]


def analyze_modulation(W: torch.Tensor, b: torch.Tensor):
    """
    W: [18432, 3072] → 6 × [3072, 3072] sub-matrices
    b: [18432] → 6 × [3072] bias vectors
    """
    W = W.float()
    b = b.float()

    # Split into 6 sub-matrices
    sub_W = W.reshape(N_MOD, HIDDEN_DIM, HIDDEN_DIM)  # [6, 3072, 3072]
    sub_b = b.reshape(N_MOD, HIDDEN_DIM)  # [6, 3072]

    results = {}
    for i, name in enumerate(MOD_NAMES):
        ww = sub_W[i]  # [3072, 3072]
        bb = sub_b[i]  # [3072]

        # Frobenius norm of weight
        w_frob = ww.norm().item()
        # Bias norm and mean
        b_norm = bb.norm().item()
        b_mean = bb.mean().item()
        b_std = bb.std().item()

        # Spectral norm (max singular value)
        sv = torch.linalg.svdvals(ww)
        spectral = sv[0].item()
        stable_rank = ww.pow(2).sum().item() / (spectral**2 + 1e-12)

        # Effective rank
        sv_sum = sv.abs().sum().item()
        if sv_sum > 1e-12:
            p = sv.abs() / sv_sum
            p = p[p > 1e-12]
            eff_rank = torch.exp(-(p * p.log()).sum()).item()
        else:
            eff_rank = 0.0

        results[name] = {
            "w_frob": w_frob,
            "b_norm": b_norm,
            "b_mean": b_mean,
            "b_std": b_std,
            "spectral": spectral,
            "stable_rank": stable_rank,
            "eff_rank": eff_rank,
            "sv_top10": sv[:10].tolist(),
        }

    # Overall modulation strength: ratio of scale+gate norms to shift norms
    scale_strength = np.mean([results["scale_attn"]["w_frob"], results["scale_mlp"]["w_frob"]])
    gate_strength = np.mean([results["gate_attn"]["w_frob"], results["gate_mlp"]["w_frob"]])
    shift_strength = np.mean([results["shift_attn"]["w_frob"], results["shift_mlp"]["w_frob"]])

    results["_summary"] = {
        "scale_strength": scale_strength,
        "gate_strength": gate_strength,
        "shift_strength": shift_strength,
        "total_frob": W.norm().item(),
    }
    return results


def main():
    print("=" * 70)
    print("ADAALN MODULATION ANALYSIS")
    print("=" * 70)

    with safe_open(MODEL_PATH, framework="pt", device="cpu") as f:
        keys = list(f.keys())

    n_blocks = max(int(re.match(r'transformer_blocks\.(\d+)', k).group(1))
                   for k in keys if k.startswith("transformer_blocks.")) + 1

    img_mod_results = []
    txt_mod_results = []

    print(f"Analyzing AdaLN modulation in {n_blocks} blocks...")
    with safe_open(MODEL_PATH, framework="pt", device=DEVICE) as f:
        for blk in tqdm(range(n_blocks)):
            W_img = f.get_tensor(f"transformer_blocks.{blk}.img_mod.1.weight").to(DEVICE)
            b_img = f.get_tensor(f"transformer_blocks.{blk}.img_mod.1.bias").to(DEVICE)
            img_mod_results.append(analyze_modulation(W_img, b_img))
            del W_img, b_img

            W_txt = f.get_tensor(f"transformer_blocks.{blk}.txt_mod.1.weight").to(DEVICE)
            b_txt = f.get_tensor(f"transformer_blocks.{blk}.txt_mod.1.bias").to(DEVICE)
            txt_mod_results.append(analyze_modulation(W_txt, b_txt))
            del W_txt, b_txt

            if DEVICE == "cuda":
                torch.cuda.empty_cache()

    blocks = list(range(n_blocks))

    def get_series(results, key, sub_key):
        return [r.get(key, {}).get(sub_key, float("nan")) for r in results]

    # ---- Plotting ----
    fig = plt.figure(figsize=(24, 22))
    fig.suptitle("AdaLN Modulation Analysis — 60 DiT Blocks\nptv03-qwen-image-260202", fontsize=14)
    gs = plt.GridSpec(4, 3, figure=fig, hspace=0.4, wspace=0.35)

    # 1. Total modulation strength (Frob norm)
    ax = fig.add_subplot(gs[0, :2])
    img_total = [r["_summary"]["total_frob"] for r in img_mod_results]
    txt_total = [r["_summary"]["total_frob"] for r in txt_mod_results]
    ax.plot(blocks, img_total, label="img_mod total |W|_F", color="#7B1FA2", lw=2)
    ax.plot(blocks, txt_total, label="txt_mod total |W|_F", color="#CE93D8", lw=2, linestyle="--")
    ax.set_title("AdaLN Modulation Weight Frobenius Norm per Block\n(higher = stronger timestep conditioning)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("|W|_F")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Scale vs Shift vs Gate breakdown
    ax = fig.add_subplot(gs[0, 2])
    img_scale = [r["_summary"]["scale_strength"] for r in img_mod_results]
    img_gate = [r["_summary"]["gate_strength"] for r in img_mod_results]
    img_shift = [r["_summary"]["shift_strength"] for r in img_mod_results]
    ax.plot(blocks, img_scale, label="scale", color="#E53935", lw=2)
    ax.plot(blocks, img_gate, label="gate", color="#43A047", lw=2)
    ax.plot(blocks, img_shift, label="shift", color="#1E88E5", lw=2)
    ax.set_title("Img Mod: Scale/Gate/Shift Decomposition\n(Frob norm per component)")
    ax.set_xlabel("Block index")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 3. Per-mod component norms (img)
    ax = fig.add_subplot(gs[1, :2])
    colors_mod = ["#E53935", "#1E88E5", "#43A047", "#FF8F00", "#5E35B1", "#00ACC1"]
    for i, name in enumerate(MOD_NAMES):
        vals = get_series(img_mod_results, name, "w_frob")
        ax.plot(blocks, vals, label=name, color=colors_mod[i], lw=1.5)
    ax.set_title("Img Stream: Per-Component Modulation Weight Norm")
    ax.set_xlabel("Block index")
    ax.set_ylabel("|W|_F")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[1, 2])
    for i, name in enumerate(MOD_NAMES):
        vals = get_series(txt_mod_results, name, "w_frob")
        ax2.plot(blocks, vals, label=name, color=colors_mod[i], lw=1.5)
    ax2.set_title("Txt Stream: Per-Component Modulation Weight Norm")
    ax2.set_xlabel("Block index")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # 4. Bias analysis (biases init at zero for AdaLN-Zero; divergence = learned)
    ax = fig.add_subplot(gs[2, :2])
    for i, name in enumerate(MOD_NAMES):
        img_b_std = get_series(img_mod_results, name, "b_std")
        ax.plot(blocks, img_b_std, label=name, color=colors_mod[i], lw=1.5)
    ax.set_title("Img Mod Bias Std (deviation from zero init)\n(non-zero = learned conditioning offset)")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Bias std")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 5. Effective rank of modulation matrices
    ax = fig.add_subplot(gs[2, 2])
    for i, name in enumerate(["scale_attn", "gate_attn", "shift_attn"]):
        img_eff = get_series(img_mod_results, name, "eff_rank")
        ax.plot(blocks, img_eff, label=f"img_{name}", color=colors_mod[i], lw=1.5)
    for i, name in enumerate(["scale_attn", "gate_attn", "shift_attn"]):
        txt_eff = get_series(txt_mod_results, name, "eff_rank")
        ax.plot(blocks, txt_eff, label=f"txt_{name}", color=colors_mod[i], lw=1.5, linestyle="--")
    ax.set_title("Effective Rank of Modulation Sub-matrices\n(lower = more specialized conditioning)")
    ax.set_xlabel("Block index")
    ax.legend(fontsize=6)
    ax.grid(True, alpha=0.3)

    # 6. Heatmap: modulation strength by (block, component)
    ax = fig.add_subplot(gs[3, :])
    img_heatmap = np.array([[r[name]["w_frob"] for name in MOD_NAMES] for r in img_mod_results]).T  # [6, 60]
    txt_heatmap = np.array([[r[name]["w_frob"] for name in MOD_NAMES] for r in txt_mod_results]).T
    combined = np.vstack([img_heatmap, np.zeros((1, n_blocks)) * np.nan, txt_heatmap])
    im = ax.imshow(combined, aspect="auto", cmap="magma")
    ax.set_yticks(list(range(6)) + [7] + list(range(7, 13)))
    labels = [f"img_{n}" for n in MOD_NAMES] + ["---"] + [f"txt_{n}" for n in MOD_NAMES]
    ax.set_yticks(list(range(6)) + list(range(7, 13)))
    ax.set_yticklabels([f"img_{n}" for n in MOD_NAMES] + [f"txt_{n}" for n in MOD_NAMES], fontsize=7)
    ax.set_xlabel("Block index")
    ax.set_title("Modulation Weight Norms Heatmap (img top, txt bottom)")
    plt.colorbar(im, ax=ax, fraction=0.02)

    fig.savefig(FIG_DIR / "05_modulation_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {FIG_DIR}/05_modulation_analysis.png")

    # Summary
    print("\n=== Modulation Analysis Summary ===")
    print("Img stream:")
    for name in MOD_NAMES:
        vals = get_series(img_mod_results, name, "w_frob")
        print(f"  {name:<15}: mean={np.mean(vals):.3f}  max={max(vals):.3f} at blk {np.argmax(vals)}")
    print("\nImg scale/gate/shift ratio:")
    for r_name in ["scale_strength", "gate_strength", "shift_strength"]:
        vals = [r["_summary"][r_name] for r in img_mod_results]
        print(f"  {r_name:<20}: mean={np.mean(vals):.3f}")

    # Save
    with open(OUT_DIR / "05_modulation_analysis.json", "w") as fj:
        # Remove sv lists to keep file compact
        def clean(r):
            return {k: ({kk: vv for kk, vv in v.items() if kk != "sv_top10"} if isinstance(v, dict) else v)
                    for k, v in r.items()}
        json.dump({
            "img_mod": [clean(r) for r in img_mod_results],
            "txt_mod": [clean(r) for r in txt_mod_results],
        }, fj, indent=2)
    print(f"Saved: {OUT_DIR}/05_modulation_analysis.json")


if __name__ == "__main__":
    main()
