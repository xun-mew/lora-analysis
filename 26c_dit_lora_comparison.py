"""
Experiment 26c: Multi-LoRA Comparative Analysis — DiT/mmdit26a Format
Compares 6 DiT LoRAs trained on ptv03-qwen-image.

LoRAs:
  1. moody       — 2002866821560184642                             rank-64 α32 user
  2. natural     — 1991223937943347371_8bb2b0d7a7dcb8e416182e41440f44  rank-128 no-α OFFICIAL
  3. sketch      — 1991619357296944001_24cf2f22f1bfe7847519d42a128da3  rank-64 α32 user
  4. dudu_DiT    — 1992193636839617686                             rank-64 α32 user
  5. dudu_chibi  — 1992899429860819474                             rank-64 α32 user
  6. monet       — 1991918955661703330                             rank-64 α32 user
"""

import os, re, json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from safetensors.torch import load_file
from scipy.stats import spearmanr, kruskal

LORA_DIR = "/data/xun/lora_checkpoints"
OUT_DIR  = "/data/xun/github_mew/trans_tools"
NUM_BLOCKS = 60
ALPHA = 32.0   # default for user LoRAs
RANK  = 64     # default for user LoRAs

# (filename, label, rank, alpha)  alpha=None → scale=1.0 (official LoRA convention)
LORAS = [
    ("2002866821560184642.safetensors",                                        "moody",      64,  32.0),
    ("1991223937943347371_8bb2b0d7a7dcb8e416182e41440f44.safetensors",         "natural",   128,  None),  # OFFICIAL
    ("1991619357296944001_24cf2f22f1bfe7847519d42a128da3.safetensors",         "sketch",    64,  32.0),
    ("1992193636839617686.safetensors",                                        "dudu_DiT",  64,  32.0),
    ("1992899429860819474.safetensors",                                        "dudu_chibi", 64,  32.0),
    ("1991918955661703330.safetensors",                                        "monet",     64,  32.0),
]

IMG_ATTN = ['attn.to_q', 'attn.to_k', 'attn.to_v', 'attn.to_out.0']
TXT_ATTN = ['attn.add_q_proj', 'attn.add_k_proj', 'attn.add_v_proj', 'attn.to_add_out']
IMG_MLP  = ['img_mlp.net.0.proj', 'img_mlp.net.2']
TXT_MLP  = ['txt_mlp.net.0.proj', 'txt_mlp.net.2']
IMG_MOD  = ['img_mod.1']
TXT_MOD  = ['txt_mod.1']
MODULE_GROUPS = {
    'img_attn': IMG_ATTN, 'txt_attn': TXT_ATTN,
    'img_mlp': IMG_MLP,   'txt_mlp':  TXT_MLP,
    'img_mod': IMG_MOD,   'txt_mod':  TXT_MOD,
}
GROUP_COLORS = {
    'img_attn':'steelblue','txt_attn':'cornflowerblue',
    'img_mlp':'firebrick', 'txt_mlp':'salmon',
    'img_mod':'darkorange','txt_mod':'gold',
}

os.makedirs(f"{OUT_DIR}/outputs", exist_ok=True)
os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)


# ──────────────────────── helpers (same as exp26) ───────────────────────────

def _AB(sd, block, module):
    prefix = f"transformer.transformer_blocks.{block}.{module}"
    # Support both diffusers "default" format and plain format
    for suffix_a, suffix_b in [
        ("lora_A.default.weight", "lora_B.default.weight"),
        ("lora_A.weight",         "lora_B.weight"),
    ]:
        ka, kb = f"{prefix}.{suffix_a}", f"{prefix}.{suffix_b}"
        if ka in sd and kb in sd:
            return sd[ka].float(), sd[kb].float()
    return None, None

def _core_svd(A, B):
    _, R_B = torch.linalg.qr(B)
    _, R_A = torch.linalg.qr(A.T)
    return torch.linalg.svdvals(R_B @ R_A.T).abs()

def frob_from_sv(sv):
    return float((sv**2).sum().sqrt())

def effective_rank(sv, thresh=0.01):
    sv = sv[sv > 0]
    return 0 if len(sv)==0 else int((sv >= thresh*sv[0]).sum())

def spectral_decay(sv, top_k=32):
    sv = sv[:top_k]
    if sv[0] > 0: sv = sv/sv[0]
    return sv.cpu().numpy()

def group_frob(sd, block, mods, scale):
    total = 0.0
    for m in mods:
        A, B = _AB(sd, block, m)
        if A is not None:
            total += scale * frob_from_sv(_core_svd(A, B))
    return total

def group_eff_rank(sd, block, mods):
    ranks = []
    for m in mods:
        A, B = _AB(sd, block, m)
        if A is not None:
            ranks.append(effective_rank(_core_svd(A, B)))
    return float(np.mean(ranks)) if ranks else 0.0


def analyze_one(path, rank, alpha):
    sd = load_file(path, device='cpu')
    scale = (alpha / rank) if alpha is not None else 1.0
    blocks = list(range(NUM_BLOCKS))
    norms  = {g: [group_frob(sd, b, mods, scale)   for b in blocks] for g, mods in MODULE_GROUPS.items()}
    eranks = {g: [group_eff_rank(sd, b, mods)       for b in blocks] for g, mods in MODULE_GROUPS.items()}
    spectra = {}
    for b in [0, 10, 20, 30, 40, 50, 59]:
        A, B = _AB(sd, b, 'img_mod.1')
        if A is not None:
            spectra[b] = spectral_decay(_core_svd(A, B), top_k=rank)
    return {'norms': norms, 'eranks': eranks, 'spectra': spectra,
            'rank': rank, 'alpha': alpha, 'scale': scale}


# ──────────────────────── main ───────────────────────────────────────────────

def main():
    print("="*70)
    print("Experiment 26c: DiT LoRA Comparison (rank-64, alpha-32)")
    print("="*70)

    results = {}
    for fname, label, rank, alpha in LORAS:
        path = os.path.join(LORA_DIR, fname)
        if not os.path.exists(path):
            print(f"  MISSING: {path}"); continue
        tag = "OFFICIAL" if alpha is None else f"rank={rank} α={alpha}"
        print(f"  Analyzing {label} ({tag})  {fname[:30]}...")
        results[label] = analyze_one(path, rank, alpha)
    labels = list(results.keys())

    # ── 1. Total norm per group per LoRA ─────────────────────────────────
    print("\n" + "="*100)
    print("RANK / ALPHA / SCALE / TOTAL NORMS per LoRA  (sum over all 60 blocks)")
    print("="*100)
    print(f"{'':>14}{'rank':>6}{'alpha':>7}{'scale':>7}", end='')
    for g in MODULE_GROUPS: print(f"{g:>12}", end='')
    print()
    print("-"*100)
    for lbl in labels:
        r = results[lbl]
        alpha_str = f"{r['alpha']:.0f}" if r['alpha'] is not None else "None"
        print(f"  {lbl:>12}  {r['rank']:>4}  {alpha_str:>5}  {r['scale']:>5.3f}", end='')
        for g in MODULE_GROUPS:
            tot = sum(r['norms'][g])
            print(f"  {tot:10.1f}", end='')
        print()

    # ── 2. Block-level statistics ─────────────────────────────────────────
    print("\n" + "="*80)
    print("CROSS-LORA VARIATION (std across LoRAs, mean over blocks) per group")
    print("="*80)
    for g in MODULE_GROUPS:
        arr = np.array([results[lbl]['norms'][g] for lbl in labels])  # (n_loras, 60)
        inter_std = arr.mean(axis=1).std()   # std of per-lora block-means
        intra_std = arr.std(axis=0).mean()   # mean of per-block cross-lora stds
        peak_block = int(np.argmax(arr.std(axis=0)))
        print(f"  {g:12s}: between-LoRA std={inter_std:.3f}  "
              f"within-block std={intra_std:.3f}  "
              f"most-variable block={peak_block}")

    # ── 3. Spearman correlation on img_mod profile ─────────────────────
    print("\n" + "="*80)
    print("SPEARMAN CORR (img_mod norms, 60 blocks)")
    print("="*80)
    vecs = {lbl: np.array(results[lbl]['norms']['img_mod']) for lbl in labels}
    hdr = f"{'':>14}" + "".join(f"{lbl:>14}" for lbl in labels)
    print(hdr)
    for li in labels:
        row = f"  {li:>12}"
        for lj in labels:
            rho, _ = spearmanr(vecs[li], vecs[lj])
            row += f"  {rho:12.3f}"
        print(row)

    # ── 4. Kruskal-Wallis ─────────────────────────────────────────────
    print("\n" + "="*80)
    print("KRUSKAL-WALLIS: are group norm distributions different across LoRAs?")
    print("="*80)
    for g in MODULE_GROUPS:
        groups_data = [results[lbl]['norms'][g] for lbl in labels]
        stat, p = kruskal(*groups_data)
        sig = "*** p<0.05" if p < 0.05 else "   n.s."
        print(f"  {g:12s}: H={stat:6.2f}  p={p:.4f}  {sig}")

    # ── 5. Late-block dead-zone check (txt_mlp, blk 55-59) ───────────
    print("\n" + "="*80)
    print("TXT_MLP LATE-BLOCK NORM (predicted dead-zone: blk 55-59)")
    print("="*80)
    print(f"{'blk':>5}", end='')
    for lbl in labels: print(f"{lbl:>14}", end='')
    print()
    for b in [50, 53, 55, 56, 57, 58, 59]:
        marker = " <-- dead?" if b >= 55 else ""
        print(f"  {b:3d}", end='')
        for lbl in labels:
            v = results[lbl]['norms']['txt_mlp'][b]
            print(f"  {v:12.4f}", end='')
        print(marker)

    # ── 6. Effective rank summary ─────────────────────────────────────
    print("\n" + "="*80)
    print("MEAN EFFECTIVE RANK (over 60 blocks) per group")
    print("="*80)
    print(f"{'':>14}", end='')
    for g in MODULE_GROUPS: print(f"{g:>12}", end='')
    print()
    for lbl in labels:
        print(f"  {lbl:>12}", end='')
        for g in MODULE_GROUPS:
            mean_er = float(np.mean(results[lbl]['eranks'][g]))
            print(f"  {mean_er:10.1f}", end='')
        print()

    # ──────────── PLOTS ────────────────────────────────────────────────

    blocks = list(range(NUM_BLOCKS))
    n = len(labels)
    cmap = [f'C{i}' for i in range(n)]

    # Plot 1: Norm profiles for each group (line per LoRA)
    fig, axes = plt.subplots(3, 2, figsize=(18, 16))
    fig.suptitle('Exp 26c: DiT LoRA Norm Profiles per Block\n'
                 '(rank=64, α=32, 5 LoRAs)', fontsize=13, fontweight='bold')
    for ax, g in zip(axes.flatten(), MODULE_GROUPS):
        for i, lbl in enumerate(labels):
            ax.plot(blocks, results[lbl]['norms'][g], lw=1.8, alpha=0.85,
                    color=cmap[i], label=lbl)
        ax.set_title(g, fontsize=10, fontweight='bold')
        ax.set_ylabel('||scale·B@A||_F')
        ax.set_xlabel('Block')
        ax.axvspan(55, 59, alpha=0.1, color='red', label='dead zone')
        ax.set_xlim(-1, 60); ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26c_dit_norms.png"
    plt.savefig(p, dpi=120, bbox_inches='tight'); plt.close()
    print(f"\nSaved: {p}")

    # Plot 2: Effective rank profiles
    fig, axes = plt.subplots(3, 2, figsize=(18, 16))
    fig.suptitle('Exp 26c: Effective Rank per Block (≥1% of σ_max, out of 64)',
                 fontsize=13, fontweight='bold')
    for ax, g in zip(axes.flatten(), MODULE_GROUPS):
        for i, lbl in enumerate(labels):
            ax.plot(blocks, results[lbl]['eranks'][g], lw=1.8, alpha=0.85,
                    color=cmap[i], label=lbl)
        ax.axhline(RANK, color='gray', ls='--', lw=1, alpha=0.5, label='max=64')
        ax.set_title(g, fontsize=10, fontweight='bold')
        ax.set_ylabel('Effective rank'); ax.set_xlabel('Block')
        ax.axvspan(55, 59, alpha=0.1, color='red')
        ax.set_xlim(-1, 60); ax.set_ylim(0, RANK+4)
        ax.grid(alpha=0.25); ax.legend(fontsize=8)
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26c_dit_eranks.png"
    plt.savefig(p, dpi=120, bbox_inches='tight'); plt.close()
    print(f"Saved: {p}")

    # Plot 3: Correlation heatmap (all groups)
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('Exp 26c: Cross-LoRA Norm Correlation (Pearson, per group)',
                 fontsize=12, fontweight='bold')
    for ax, g in zip(axes.flatten(), MODULE_GROUPS):
        mat = np.array([results[lbl]['norms'][g] for lbl in labels])
        corr = np.corrcoef(mat)
        im = ax.imshow(corr, vmin=-1, vmax=1, cmap='RdBu_r')
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=40, ha='right', fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_title(g, fontsize=10, fontweight='bold')
        plt.colorbar(im, ax=ax, shrink=0.8)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f'{corr[i,j]:.2f}', ha='center', va='center', fontsize=8)
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26c_dit_correlation.png"
    plt.savefig(p, dpi=120, bbox_inches='tight'); plt.close()
    print(f"Saved: {p}")

    # Plot 4: Overview heatmap (LoRAs × groups, normalized mean norm)
    fig, ax = plt.subplots(figsize=(14, 5))
    group_list = list(MODULE_GROUPS.keys())
    matrix = np.zeros((n, len(group_list)))
    for i, lbl in enumerate(labels):
        for j, g in enumerate(group_list):
            matrix[i, j] = np.mean(results[lbl]['norms'][g])
    for j in range(len(group_list)):
        col_max = matrix[:, j].max() or 1
        matrix[:, j] /= col_max
    im = ax.imshow(matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label='Norm (col-normalized)')
    ax.set_xticks(range(len(group_list))); ax.set_xticklabels(group_list, rotation=30, ha='right')
    ax.set_yticks(range(n)); ax.set_yticklabels(labels)
    ax.set_title('Exp 26c: Mean LoRA Update Intensity per Group\n'
                 '(each column normalized to its max)', fontsize=11, fontweight='bold')
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26c_dit_overview_heatmap.png"
    plt.savefig(p, dpi=120, bbox_inches='tight'); plt.close()
    print(f"Saved: {p}")

    # Plot 5: Spectral decay at block 0, img_mod
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, lbl in enumerate(labels):
        sv = results[lbl]['spectra'].get(0)
        if sv is not None:
            ax.plot(np.arange(1, len(sv)+1), sv, lw=2, color=cmap[i], label=lbl)
    ax.axhline(0.01, color='gray', ls='--', lw=1, label='1% threshold')
    ax.set_title('Exp 26c: Spectral Decay — block 0, img_mod.1', fontsize=11, fontweight='bold')
    ax.set_xlabel('Singular value index'); ax.set_ylabel('σᵢ/σ₁')
    ax.set_ylim(0, 1.05); ax.grid(alpha=0.3); ax.legend()
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26c_dit_spectral_decay.png"
    plt.savefig(p, dpi=120, bbox_inches='tight'); plt.close()
    print(f"Saved: {p}")

    # Plot 6: Block-level std across LoRAs (where do LoRAs diverge most?)
    fig, axes = plt.subplots(3, 2, figsize=(18, 14))
    fig.suptitle('Exp 26c: Cross-LoRA Std per Block\n'
                 '(high = this block looks different across LoRAs)', fontsize=12, fontweight='bold')
    for ax, g in zip(axes.flatten(), MODULE_GROUPS):
        arr = np.array([results[lbl]['norms'][g] for lbl in labels])
        std_per_block = arr.std(axis=0)
        ax.bar(blocks, std_per_block, color=GROUP_COLORS[g], alpha=0.75)
        ax.set_title(f'{g} — cross-LoRA std', fontsize=10, fontweight='bold')
        ax.set_ylabel('Std across 5 LoRAs'); ax.set_xlabel('Block')
        ax.axvspan(55, 59, alpha=0.1, color='red')
        ax.set_xlim(-1, 60); ax.grid(alpha=0.25)
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26c_dit_block_divergence.png"
    plt.savefig(p, dpi=120, bbox_inches='tight'); plt.close()
    print(f"Saved: {p}")

    # ── Save JSON ────────────────────────────────────────────────────────
    save = {
        'loras': [{'fname': f, 'label': l, 'rank': rk, 'alpha': al} for f, l, rk, al in LORAS],
        'per_lora': {
            lbl: {
                'norms':  {g: [float(x) for x in v] for g, v in results[lbl]['norms'].items()},
                'eranks': {g: [float(x) for x in v] for g, v in results[lbl]['eranks'].items()},
            } for lbl in labels
        }
    }
    out = f"{OUT_DIR}/outputs/26c_dit_lora_comparison.json"
    with open(out, 'w') as f: json.dump(save, f, indent=2)
    print(f"\nSaved JSON: {out}")
    print("Experiment 26c complete.")


if __name__ == "__main__":
    main()
