"""
Experiment 26b: Multi-LoRA Comparative Analysis — FLUX LoRA Format
Analyzes 6 FLUX LoRAs (rank-32, alpha-16, double+single blocks) from the same
production period and compares them statistically.

LoRAs correspond to ID ranges near:
  1989342886163655470 (Dark Painterly Male - USER_MULTI_LORA)
  1991224148554349023 (More Natural Images - MULTI_LORA)
  1991427002287173061 (dudu boy DiT - USER_MULTI_LORA)
  1997164849039242276 (ダウナー強化 - USER_MULTI_LORA)
  2002866821610516295 (moody illustrative - USER_MULTI_LORA)
  2004312376128170832 (koihaou Artist Style - USER_MULTI_LORA)
"""

import os
import re
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from safetensors.torch import load_file
from scipy.stats import spearmanr, kruskal, f_oneway
from scipy.spatial.distance import pdist, squareform

# ──────────────── Config ────────────────────────────────────────────────────
LORA_DIR  = "/data/xun/lora_checkpoints"
OUT_DIR   = "/data/xun/github_mew/trans_tools"
NUM_DOUBLE = 12
NUM_SINGLE = 24

LORA_FILES = [
    "1989002620728449988.safetensors",  # ~1989342xxx range
    "1991224955297924482.safetensors",  # ~1991224xxx range
    "1991427002253618623.safetensors",  # ~1991427xxx range
    "1997002936699435275.safetensors",  # ~1997164xxx range
    "2002000795886750075.safetensors",  # ~2002866xxx range
    "2004000413505534788.safetensors",  # ~2004312xxx range
]
LORA_LABELS = [f.replace('.safetensors', '') for f in LORA_FILES]
SHORT_LABELS = ['L1989', 'L1991a', 'L1991b', 'L1997', 'L2002', 'L2004']

# FLUX double-block module groups
DBL_GROUPS = {
    'img_attn':  ['img_attn.qkv', 'img_attn.proj'],
    'txt_attn':  ['txt_attn.qkv', 'txt_attn.proj'],
    'img_mlp':   ['img_mlp.fc1', 'img_mlp.fc2'],
    'txt_mlp':   ['txt_mlp.0', 'txt_mlp.2'],
    'img_mod':   ['img_mod.lin'],
    'txt_mod':   ['txt_mod.lin'],
}
SGL_GROUPS = {
    'linear':    ['linear1', 'linear2'],
    'modulation': ['modulation.lin'],
}
GROUP_COLORS = {
    'img_attn': 'steelblue', 'txt_attn': 'cornflowerblue',
    'img_mlp':  'firebrick',  'txt_mlp':  'salmon',
    'img_mod':  'darkorange', 'txt_mod':  'gold',
    'linear':   'mediumpurple', 'modulation': 'hotpink',
}
os.makedirs(f"{OUT_DIR}/outputs", exist_ok=True)
os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)


# ─────────────────────────── helpers ────────────────────────────────────────

def _AB_flux(sd, block_type, block, module):
    """Return (A, B, alpha) for a FLUX block/module, or (None, None, None)."""
    prefix = f"diffusion_model.{block_type}.{block}.{module}"
    key_a = f"{prefix}.lora_A.weight"
    key_b = f"{prefix}.lora_B.weight"
    key_alpha = f"{prefix}.alpha"
    if key_a not in sd or key_b not in sd:
        return None, None, 1.0
    alpha = float(sd[key_alpha]) if key_alpha in sd else 1.0
    return sd[key_a].float(), sd[key_b].float(), alpha


def _core_svd(A, B):
    """SVD of (B @ A) without forming the full matrix. Cost O(r^2 * max(in,out))."""
    _, R_B = torch.linalg.qr(B)
    _, R_A = torch.linalg.qr(A.T)
    M = R_B @ R_A.T
    return torch.linalg.svdvals(M).abs()


def frob_from_sv(sv):
    return float((sv ** 2).sum().sqrt())


def effective_rank(sv, thresh=0.01):
    sv = sv[sv > 0]
    if len(sv) == 0: return 0
    return int((sv >= thresh * sv[0]).sum())


def spectral_decay(sv, top_k=32):
    sv = sv[:top_k]
    if sv[0] > 0: sv = sv / sv[0]
    return sv.cpu().numpy()


def compute_group_norms_eranks(sd, groups, block_type, num_blocks):
    """Compute per-block Frobenius norm and effective rank for all module groups."""
    norms  = {g: [] for g in groups}
    eranks = {g: [] for g in groups}
    for b in range(num_blocks):
        for g, mods in groups.items():
            total_frob, ranks = 0.0, []
            for m in mods:
                A, B, alpha = _AB_flux(sd, block_type, b, m)
                if A is not None:
                    rank = A.shape[0]
                    scale = alpha / rank
                    sv = _core_svd(A, B)
                    total_frob += scale * frob_from_sv(sv)
                    ranks.append(effective_rank(sv))
            norms[g].append(total_frob)
            eranks[g].append(float(np.mean(ranks)) if ranks else 0.0)
    return norms, eranks


def load_and_analyze(path):
    print(f"  Loading {os.path.basename(path)}...")
    sd = load_file(path, device='cpu')
    rank = None
    for k, v in sd.items():
        if 'lora_A' in k and v.ndim == 2:
            rank = v.shape[0]; break
    alpha_vals = [float(sd[k]) for k in sd if 'alpha' in k and sd[k].ndim == 0]
    alpha = float(np.median(alpha_vals)) if alpha_vals else 1.0
    scale = alpha / rank if rank else 1.0

    dbl_norms, dbl_eranks = compute_group_norms_eranks(sd, DBL_GROUPS, 'double_blocks', NUM_DOUBLE)
    sgl_norms, sgl_eranks = compute_group_norms_eranks(sd, SGL_GROUPS, 'single_blocks', NUM_SINGLE)

    # Per-block spectra at representative blocks
    spectra = {}
    for b in [0, 3, 6, 9, 11]:
        A, B, al = _AB_flux(sd, 'double_blocks', b, 'img_attn.qkv')
        if A is not None:
            sv = _core_svd(A, B)
            spectra[b] = spectral_decay(sv, top_k=rank or 32)

    return {
        'rank': rank, 'alpha': alpha, 'scale': scale,
        'dbl_norms': dbl_norms, 'dbl_eranks': dbl_eranks,
        'sgl_norms': sgl_norms, 'sgl_eranks': sgl_eranks,
        'spectra': spectra,
        'total_params': sum(v.numel() for v in sd.values()),
    }


# ─────────────────────────── main ───────────────────────────────────────────

def main():
    print("=" * 70)
    print("Experiment 26b: FLUX Multi-LoRA Comparison")
    print("=" * 70)

    results = {}
    for fname in LORA_FILES:
        path = os.path.join(LORA_DIR, fname)
        if not os.path.exists(path):
            print(f"  MISSING: {path}")
            continue
        results[fname] = load_and_analyze(path)

    names = list(results.keys())
    if not names:
        print("No LoRAs loaded. Exiting.")
        return

    # ── 1. Summary table ──────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("RANK / ALPHA / TOTAL NORMS per LoRA")
    print("=" * 80)
    print(f"{'LoRA':>26} | {'rank':>5} | {'alpha':>6} | {'scale':>7} "
          f"| {'tot_dbl_norm':>13} | {'tot_sgl_norm':>13}")
    print("-" * 80)
    for fname, r in results.items():
        tot_dbl = sum(sum(v) for v in r['dbl_norms'].values())
        tot_sgl = sum(sum(v) for v in r['sgl_norms'].values())
        short = fname[:20]
        print(f"  {short:>24} | {r['rank']:>5} | {r['alpha']:>6.1f} | {r['scale']:>7.4f} "
              f"| {tot_dbl:>13.2f} | {tot_sgl:>13.2f}")

    # ── 2. Cross-LoRA statistics for each group ───────────────────────────
    print("\n" + "=" * 80)
    print("PER-GROUP STATISTICS (mean ± std across all blocks, across all 6 LoRAs)")
    print("=" * 80)
    all_groups = list(DBL_GROUPS.keys()) + list(SGL_GROUPS.keys())
    block_source = {g: ('dbl' if g in DBL_GROUPS else 'sgl') for g in all_groups}

    group_stats = {}
    for g in all_groups:
        src = block_source[g]
        norms_per_lora = []
        for fname in names:
            r = results[fname]
            vals = r[f'{src}_norms'][g]
            norms_per_lora.append(vals)
        arr = np.array(norms_per_lora)  # (n_loras, n_blocks)
        across_blocks_mean = arr.mean(axis=1)   # mean per lora across blocks
        across_loras_mean  = arr.mean(axis=0)   # mean per block across loras
        group_stats[g] = {
            'per_lora_mean': across_blocks_mean.tolist(),
            'block_mean': across_loras_mean.tolist(),
            'inter_lora_std': float(across_blocks_mean.std()),
            'intra_block_std': float(arr.std(axis=0).mean()),
        }
        lora_range = across_blocks_mean.max() - across_blocks_mean.min()
        print(f"  {g:12s}: per-lora means = {across_blocks_mean.round(3).tolist()}  "
              f"range={lora_range:.3f}")

    # ── 3. Spearman correlations between LoRA profiles ───────────────────
    print("\n" + "=" * 80)
    print("SPEARMAN CORRELATION MATRIX (img_attn.qkv norms across double blocks)")
    print("=" * 80)
    vec_mat = []
    for fname in names:
        r = results[fname]
        vec = np.array(r['dbl_norms']['img_attn'])
        vec_mat.append(vec)
    vec_mat = np.array(vec_mat)
    short_labels = [f.split('_')[0][:6] for f in SHORT_LABELS]
    print(f"  {'':>10}", end='')
    for sl in SHORT_LABELS: print(f"{sl:>10}", end='')
    print()
    for i, fname_i in enumerate(names):
        print(f"  {SHORT_LABELS[i]:>10}", end='')
        for j, fname_j in enumerate(names):
            rho, _ = spearmanr(vec_mat[i], vec_mat[j])
            print(f"  {rho:8.3f}", end='')
        print()

    # ── 4. Kruskal-Wallis test for group differences ──────────────────────
    print("\n" + "=" * 80)
    print("KRUSKAL-WALLIS TEST: is img_attn norm distribution different across LoRAs?")
    print("=" * 80)
    for g in ['img_attn', 'img_mlp', 'txt_attn', 'img_mod']:
        src = 'dbl'
        groups_data = [results[fname][f'{src}_norms'][g] for fname in names]
        stat, p = kruskal(*groups_data)
        sig = "*** SIGNIFICANT" if p < 0.05 else "   not significant"
        print(f"  {g:12s}: H={stat:.2f}  p={p:.4f}  {sig}")

    # ── 5. Block-level dominant pattern ──────────────────────────────────
    print("\n" + "=" * 80)
    print("WHICH BLOCKS HAVE HIGHEST NORM SPREAD (most variable across LoRAs)")
    print("Metric: std across LoRAs for img_attn double block")
    print("=" * 80)
    spreads = np.std(vec_mat, axis=0)
    top_blocks = np.argsort(spreads)[::-1][:5]
    for b in top_blocks:
        vals = [results[n]['dbl_norms']['img_attn'][b] for n in names]
        print(f"  double_block {b:2d}: std={spreads[b]:.4f}  "
              f"values={[round(v, 3) for v in vals]}")

    # ─── PLOTS ───────────────────────────────────────────────────────────────

    # ── Plot 1: Per-group norms per LoRA (double blocks only) ──
    fig, axes = plt.subplots(3, 2, figsize=(18, 14))
    fig.suptitle('Exp 26b: FLUX LoRA Double-Block Update Norms\n'
                 '6 LoRAs from ID ranges 1989–2004 (rank-32, alpha-16)',
                 fontsize=12, fontweight='bold')
    blocks_d = list(range(NUM_DOUBLE))
    for ax, g in zip(axes.flatten(), DBL_GROUPS.keys()):
        color = GROUP_COLORS[g]
        for i, fname in enumerate(names):
            vals = results[fname]['dbl_norms'][g]
            offset = (i - 2.5) * 0.12
            ax.bar([b + offset for b in blocks_d], vals, width=0.12,
                   color=color, alpha=0.5 + i * 0.08, label=SHORT_LABELS[i])
        ax.set_title(f'{g}', fontsize=10, fontweight='bold')
        ax.set_ylabel('||scale·B@A||_F')
        ax.set_xlabel('Double block')
        ax.set_xlim(-0.5, NUM_DOUBLE - 0.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, ncol=3)
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26b_flux_norms_double.png"
    plt.savefig(p, dpi=120, bbox_inches='tight'); plt.close()
    print(f"\nSaved: {p}")

    # ── Plot 2: Single-block norms ──
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle('Exp 26b: FLUX LoRA Single-Block Update Norms', fontsize=12, fontweight='bold')
    blocks_s = list(range(NUM_SINGLE))
    for ax, g in zip(axes, SGL_GROUPS.keys()):
        color = GROUP_COLORS[g]
        for i, fname in enumerate(names):
            vals = results[fname]['sgl_norms'][g]
            ax.plot(blocks_s, vals, marker='o', ms=4, lw=1.5, alpha=0.75,
                    color=f'C{i}', label=SHORT_LABELS[i])
        ax.set_title(f'{g}', fontsize=10, fontweight='bold')
        ax.set_ylabel('||scale·B@A||_F')
        ax.set_xlabel('Single block')
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26b_flux_norms_single.png"
    plt.savefig(p, dpi=120, bbox_inches='tight'); plt.close()
    print(f"Saved: {p}")

    # ── Plot 3: Correlation heatmap between LoRAs ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, g in zip(axes, ['img_attn', 'img_mlp']):
        src = 'dbl'
        mat = np.array([results[fname][f'{src}_norms'][g] for fname in names])
        corr = np.corrcoef(mat)
        im = ax.imshow(corr, vmin=-1, vmax=1, cmap='RdBu_r')
        ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
        ax.set_xticklabels(SHORT_LABELS, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(SHORT_LABELS, fontsize=8)
        ax.set_title(f'Correlation ({g})', fontsize=10, fontweight='bold')
        plt.colorbar(im, ax=ax, shrink=0.8)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f'{corr[i,j]:.2f}', ha='center', va='center', fontsize=7)
    fig.suptitle('Exp 26b: Per-block Norm Correlation Between LoRAs', fontsize=11, fontweight='bold')
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26b_flux_lora_correlation.png"
    plt.savefig(p, dpi=120, bbox_inches='tight'); plt.close()
    print(f"Saved: {p}")

    # ── Plot 4: Overview heatmap (all groups × LoRAs, normalized) ──
    fig, axes = plt.subplots(1, 2, figsize=(20, 6))
    for ax, (block_type, groups, num_b, src) in zip(axes, [
        ('double_blocks', DBL_GROUPS, NUM_DOUBLE, 'dbl'),
        ('single_blocks', SGL_GROUPS, NUM_SINGLE, 'sgl'),
    ]):
        group_names = list(groups.keys())
        matrix = np.zeros((len(names), len(group_names)))
        for i, fname in enumerate(names):
            for j, g in enumerate(group_names):
                vals = np.array(results[fname][f'{src}_norms'][g])
                matrix[i, j] = vals.mean()
        # Normalize per column (group)
        for j in range(len(group_names)):
            col_max = matrix[:, j].max() or 1
            matrix[:, j] /= col_max
        im = ax.imshow(matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, label='Norm (col-normalized)')
        ax.set_xticks(range(len(group_names)))
        ax.set_xticklabels(group_names, rotation=45, ha='right', fontsize=8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(SHORT_LABELS, fontsize=8)
        ax.set_title(f'{block_type}: mean norm per group\n(each column normalized to max)',
                     fontsize=9, fontweight='bold')
    fig.suptitle('Exp 26b: LoRA Update Intensity — Double vs Single Blocks', fontsize=11)
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26b_flux_overview_heatmap.png"
    plt.savefig(p, dpi=120, bbox_inches='tight'); plt.close()
    print(f"Saved: {p}")

    # ── Plot 5: Effective rank profiles ──
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Exp 26b: FLUX LoRA Effective Rank per Block (double_blocks)',
                 fontsize=12, fontweight='bold')
    for ax, g in zip(axes.flatten(), DBL_GROUPS.keys()):
        for i, fname in enumerate(names):
            vals = results[fname]['dbl_eranks'][g]
            ax.plot(blocks_d, vals, marker='s', ms=4, lw=1.5,
                    color=f'C{i}', alpha=0.8, label=SHORT_LABELS[i])
        ax.set_title(f'{g} — eff. rank', fontsize=9, fontweight='bold')
        ax.set_ylabel('Effective rank')
        ax.set_xlabel('Double block')
        rank_val = results[names[0]]['rank'] or 32
        ax.axhline(rank_val, color='gray', ls='--', lw=1, alpha=0.5, label=f'max={rank_val}')
        ax.set_xlim(-0.5, NUM_DOUBLE - 0.5)
        ax.set_ylim(0, rank_val + 2)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26b_flux_eranks.png"
    plt.savefig(p, dpi=120, bbox_inches='tight'); plt.close()
    print(f"Saved: {p}")

    # ── Plot 6: Spectral decay comparison at block 0 ──
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, fname in enumerate(names):
        sv = results[fname]['spectra'].get(0)
        if sv is not None:
            ax.plot(np.arange(1, len(sv) + 1), sv, lw=2, color=f'C{i}',
                    label=SHORT_LABELS[i])
    ax.axhline(0.01, color='gray', ls='--', lw=1, label='1% threshold')
    ax.set_title('Exp 26b: Spectral Decay at double_block 0 (img_attn.qkv)',
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('Singular value index')
    ax.set_ylabel('σᵢ / σ₁')
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26b_flux_spectral_decay.png"
    plt.savefig(p, dpi=120, bbox_inches='tight'); plt.close()
    print(f"Saved: {p}")

    # ─── Save JSON results ────────────────────────────────────────────────
    save = {
        'lora_files': LORA_FILES,
        'short_labels': SHORT_LABELS,
        'per_lora': {
            fname: {
                'rank': results[fname]['rank'],
                'alpha': results[fname]['alpha'],
                'scale': results[fname]['scale'],
                'dbl_norms': {g: [float(x) for x in v]
                              for g, v in results[fname]['dbl_norms'].items()},
                'dbl_eranks': {g: [float(x) for x in v]
                               for g, v in results[fname]['dbl_eranks'].items()},
                'sgl_norms': {g: [float(x) for x in v]
                              for g, v in results[fname]['sgl_norms'].items()},
                'sgl_eranks': {g: [float(x) for x in v]
                               for g, v in results[fname]['sgl_eranks'].items()},
            }
            for fname in names
        },
        'group_stats': group_stats,
    }
    out_path = f"{OUT_DIR}/outputs/26b_flux_lora_comparison.json"
    with open(out_path, 'w') as f:
        json.dump(save, f, indent=2)
    print(f"\nSaved JSON: {out_path}")
    print("Experiment 26b complete.")


if __name__ == "__main__":
    main()
