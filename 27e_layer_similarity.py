"""
27e_layer_similarity.py — Intra-LoRA layer-layer similarity

For each module type, measure how similar different transformer blocks are
*within* the same LoRA, then average over 100 LoRAs.

Matrix types:
  A      -> right singular vectors  (input directions the layer reads from)
  B      -> left  singular vectors  (output directions the layer writes to)
  dW=B@A -> both left (output) and right (input) singular vectors

Similarity metric:  S_ij = (1/k) * ||M_i^T M_j||_F^2  in [0, 1]
  1 = identical subspace,  0 = orthogonal

Run:
  cd /data/xun/github_mew/trans_tools
  PYTHONPATH=/data/xun/job_deps /opt/venv/bin/python3 27e_layer_similarity.py
"""

import csv, os, json, time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from safetensors import safe_open

# ── config ────────────────────────────────────────────────────────────────────
LORA_DIR = '/data/xun/lora_checkpoints/new'
CSV_PATH = '/data/xun/lora_checkpoints/lora_list/sqllab_untitled_query_1_20260513T092006.csv'
OUT_DIR  = Path(__file__).parent / 'outputs'
FIG_DIR  = Path(__file__).parent / 'figures' / '27e'
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

NUM_BLOCKS = 60
K_SIM      = 8    # top-k singular vectors used for subspace similarity

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')

MODULE_GROUPS = {
    'img_attn': ['attn.to_q', 'attn.to_k', 'attn.to_v', 'attn.to_out.0'],
    'txt_attn': ['attn.add_q_proj', 'attn.add_k_proj', 'attn.add_v_proj', 'attn.to_add_out'],
    'img_mlp':  ['img_mlp.net.0.proj', 'img_mlp.net.2'],
    'txt_mlp':  ['txt_mlp.net.0.proj', 'txt_mlp.net.2'],
    'img_mod':  ['img_mod.1'],
    'txt_mod':  ['txt_mod.1'],
}
ALL_MODULES = [m for mods in MODULE_GROUPS.values() for m in mods]

SHORT = {
    'attn.to_q': 'to_q',          'attn.to_k': 'to_k',
    'attn.to_v': 'to_v',          'attn.to_out.0': 'to_out',
    'attn.add_q_proj': 'add_q',   'attn.add_k_proj': 'add_k',
    'attn.add_v_proj': 'add_v',   'attn.to_add_out': 'add_out',
    'img_mlp.net.0.proj': 'img_ff1', 'img_mlp.net.2': 'img_ff2',
    'txt_mlp.net.0.proj': 'txt_ff1', 'txt_mlp.net.2': 'txt_ff2',
    'img_mod.1': 'img_mod',        'txt_mod.1': 'txt_mod',
}

TYPE_LABELS = {
    'A_V':  'A  (right SVs — input directions)',
    'B_U':  'B  (left SVs — output directions)',
    'dW_U': 'dW=BA  (left SVs — output)',
    'dW_V': 'dW=BA  (right SVs — input)',
}


# ── I/O ───────────────────────────────────────────────────────────────────────

def get_unique_lora_paths():
    seen = {}
    with open(CSV_PATH) as f:
        for row in csv.DictReader(f):
            mid   = row['modelid'].strip()
            s3key = row['s3_key'].strip()
            fname = os.path.basename(s3key)   # e.g. "2004132658314038474.safetensors"
            if mid not in seen:
                p = os.path.join(LORA_DIR, fname)
                if os.path.exists(p):
                    seen[mid] = p
    return list(seen.values())


def is_dit_lora(sf):
    return any('transformer_blocks' in k and 'lora_A' in k for k in sf.keys())


def get_AB(sf, block, module):
    for suffix in ['default.weight', 'weight']:
        ka = f'transformer.transformer_blocks.{block}.{module}.lora_A.{suffix}'
        kb = f'transformer.transformer_blocks.{block}.{module}.lora_B.{suffix}'
        if ka in sf.keys() and kb in sf.keys():
            A = sf.get_tensor(ka).float()
            B = sf.get_tensor(kb).float()
            return A, B
    return None, None


# ── randomized SVD ────────────────────────────────────────────────────────────

def randomized_svd_top_k(M, k, n_oversample=8, n_power_iter=2):
    """
    Randomized SVD (Halko 2011).  M: float32 on DEVICE.
    Returns U (m×k) and Vt (k×n).
    """
    m, n = M.shape
    k_eff = min(k + n_oversample, min(m, n))
    Omega = torch.randn(n, k_eff, device=M.device)
    Y = M @ Omega
    for _ in range(n_power_iter):
        Q, _ = torch.linalg.qr(Y)
        Z    = M.T @ Q
        Q2, _ = torch.linalg.qr(Z)
        Y    = M @ Q2
    Q, _  = torch.linalg.qr(Y)
    B_    = Q.T @ M
    Ub, _, Vt = torch.linalg.svd(B_, full_matrices=False)
    return (Q @ Ub)[:, :k], Vt[:k, :]


def top_k_svd(M, k):
    """Return U[:,  :k] and Vt[:k, :].  Exact for small matrices, randomized otherwise."""
    m, n = M.shape
    if min(m, n) <= 128:
        U, _, Vt = torch.linalg.svd(M, full_matrices=False)
        return U[:, :k], Vt[:k, :]
    return randomized_svd_top_k(M, k)


# ── similarity kernel ─────────────────────────────────────────────────────────

def principal_angle_sim(vecs):
    """
    vecs : (L, dim, k) — orthonormal columns (from SVD).
    Returns (L, L) float32 numpy array.
    S[i, j] = (1/k) * ||vecs[i].T @ vecs[j]||_F^2

    Vectorized via Gram matrix:
      V_flat = vecs.permute(0,2,1).reshape(L*k, dim)
      P[i*k+a, j*k+b] = vecs[i][:,a] · vecs[j][:,b]
      S[i,j]  = sum_a sum_b P[i*k+a, j*k+b]^2 / k
    """
    L, dim, k = vecs.shape
    V  = vecs.permute(0, 2, 1).reshape(L * k, dim)   # (L*k, dim)
    P  = V @ V.T                                      # (L*k, L*k)
    P2 = P.pow(2).reshape(L, k, L, k)
    S  = P2.sum(dim=(1, 3)) / k                       # (L, L)
    return S.cpu().float().numpy()


# ── per-LoRA computation ──────────────────────────────────────────────────────

def compute_sims_one_lora(sf, module):
    """
    For one LoRA, one module: compute 60×60 similarity matrices for each type.
    Returns dict: type -> (NUM_BLOCKS, NUM_BLOCKS) float32 ndarray (NaN for missing blocks).
    """
    L, k = NUM_BLOCKS, K_SIM

    A_V  = [None] * L   # (d_in,  k)
    B_U  = [None] * L   # (d_out, k)
    dW_U = [None] * L   # (d_out, k)
    dW_V = [None] * L   # (d_in,  k)

    for b in range(L):
        A_cpu, B_cpu = get_AB(sf, b, module)
        if A_cpu is None:
            continue
        A = A_cpu.to(DEVICE)   # (r, d_in)
        B = B_cpu.to(DEVICE)   # (d_out, r)

        # A: right singular vectors capture input directions
        _, Vt_A  = top_k_svd(A, k)
        A_V[b]   = Vt_A.T.contiguous()                 # (d_in, k)

        # B: left singular vectors capture output directions
        U_B, _   = top_k_svd(B, k)
        B_U[b]   = U_B.contiguous()                    # (d_out, k)

        # dW = B @ A: effective weight update (d_out × d_in)
        dW       = B @ A
        U_dW, Vt_dW = top_k_svd(dW, k)
        dW_U[b]  = U_dW.contiguous()                   # (d_out, k)
        dW_V[b]  = Vt_dW.T.contiguous()               # (d_in,  k)
        del dW

    def to_sim(vecs_list):
        present = [i for i, v in enumerate(vecs_list) if v is not None]
        if len(present) < 2:
            return np.full((L, L), np.nan, dtype=np.float32)
        M       = torch.stack([vecs_list[i] for i in present])  # (P, dim, k)
        S_small = principal_angle_sim(M)                         # (P, P)
        S_full  = np.full((L, L), np.nan, dtype=np.float32)
        for pi, bi in enumerate(present):
            for pj, bj in enumerate(present):
                S_full[bi, bj] = float(S_small[pi, pj])
        return S_full

    return {
        'A_V':  to_sim(A_V),
        'B_U':  to_sim(B_U),
        'dW_U': to_sim(dW_U),
        'dW_V': to_sim(dW_V),
    }


# ── plotting ──────────────────────────────────────────────────────────────────

def plot_module_heatmaps(module, mod_results):
    """2 rows (mean, std) × 4 columns (types) for one module."""
    types   = ['A_V', 'B_U', 'dW_U', 'dW_V']
    present = [t for t in types if mod_results.get(t)]
    if not present:
        return

    nc  = len(present)
    fig, axes = plt.subplots(2, nc, figsize=(4.5 * nc, 9))
    if nc == 1:
        axes = axes.reshape(2, 1)

    sname = SHORT.get(module, module.replace('.', '_'))
    fig.suptitle(
        f'Layer-layer similarity — {sname}  (averaged over 100 LoRAs)\n'
        f'S_ij = (1/k) ||M_i^T M_j||_F^2,  k={K_SIM}  '
        f'[1=same subspace, 0=orthogonal]',
        fontsize=10, fontweight='bold'
    )

    for col, t in enumerate(present):
        d    = mod_results[t]
        mean = np.array(d['mean'])
        std  = np.array(d['std'])
        vmax_std = float(np.nanpercentile(std, 95)) if not np.all(np.isnan(std)) else 0.3
        vmax_std = max(vmax_std, 0.01)

        params = [
            (mean, 'Mean similarity', 'viridis', 0.0, 1.0),
            (std,  'Std dev',         'plasma',  0.0, vmax_std),
        ]
        for row, (arr, label, cmap, vmin, vmax) in enumerate(params):
            ax = axes[row, col]
            im = ax.imshow(arr, aspect='auto', cmap=cmap,
                           vmin=vmin, vmax=vmax, origin='upper')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(f'{label}\n{TYPE_LABELS[t]}', fontsize=7.5, pad=4)
            ax.set_xlabel('Block j', fontsize=8)
            ax.set_ylabel('Block i', fontsize=8)
            tks = list(range(0, NUM_BLOCKS, 10))
            ax.set_xticks(tks); ax.set_xticklabels(tks, fontsize=7)
            ax.set_yticks(tks); ax.set_yticklabels(tks, fontsize=7)

    plt.tight_layout()
    out = FIG_DIR / f'{sname}_sim.png'
    fig.savefig(out, dpi=110, bbox_inches='tight')
    plt.close()
    print(f'  -> {out}')


def plot_grid(results, sim_type):
    """All modules in one grid, mean similarity for a given type."""
    nc, nr = 4, (len(ALL_MODULES) + 3) // 4
    fig, axes = plt.subplots(nr, nc, figsize=(nc * 4, nr * 3.8))
    axes = axes.flatten()

    fig.suptitle(
        f'Layer-layer similarity (mean) — {TYPE_LABELS[sim_type]}\n'
        f'k={K_SIM}  |  S_ij = (1/k)||M_i^T M_j||_F^2',
        fontsize=11, fontweight='bold'
    )

    for idx, mod in enumerate(ALL_MODULES):
        ax = axes[idx]
        d  = results.get(mod, {}).get(sim_type, {})
        if not d:
            ax.text(0.5, 0.5, 'no data', ha='center', va='center',
                    transform=ax.transAxes, fontsize=9)
            ax.set_title(SHORT.get(mod, mod), fontsize=9)
            continue
        mean = np.array(d['mean'])
        im   = ax.imshow(mean, aspect='auto', cmap='viridis',
                         vmin=0, vmax=1, origin='upper')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(SHORT.get(mod, mod), fontsize=9, fontweight='bold')
        tks = list(range(0, NUM_BLOCKS, 20))
        ax.set_xticks(tks); ax.set_xticklabels(tks, fontsize=7)
        ax.set_yticks(tks); ax.set_yticklabels(tks, fontsize=7)

    for i in range(len(ALL_MODULES), len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    out = FIG_DIR / f'grid_{sim_type}.png'
    fig.savefig(out, dpi=110, bbox_inches='tight')
    plt.close()
    print(f'saved grid -> {out}')


def plot_cross_module_summary(results):
    """
    For each sim type: bar chart of mean diagonal (self-consistency is 1 by construction,
    so instead show mean off-diagonal similarity = how much do different blocks share).
    """
    types = ['A_V', 'B_U', 'dW_U', 'dW_V']
    fig, axes = plt.subplots(1, len(types), figsize=(5 * len(types), 5), sharey=True)
    fig.suptitle(
        f'Mean off-diagonal similarity per module  (k={K_SIM})\n'
        'Higher = neighboring/distant blocks share the same subspace',
        fontsize=11, fontweight='bold'
    )

    for ax, t in zip(axes, types):
        names, means_od, stds_od = [], [], []
        for mod in ALL_MODULES:
            d = results.get(mod, {}).get(t, {})
            if not d:
                names.append(SHORT.get(mod, mod)); means_od.append(0); stds_od.append(0)
                continue
            mean = np.array(d['mean'])
            mask = ~np.eye(NUM_BLOCKS, dtype=bool)
            od   = mean[mask]
            names.append(SHORT.get(mod, mod))
            means_od.append(float(np.nanmean(od)))
            stds_od.append(float(np.nanstd(od)))

        xs = range(len(names))
        ax.bar(xs, means_od, yerr=stds_od, capsize=3, color='steelblue', alpha=0.8)
        ax.set_title(TYPE_LABELS[t], fontsize=8.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel('Mean off-diag similarity', fontsize=9)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    out = FIG_DIR / 'summary_offdiag.png'
    fig.savefig(out, dpi=110, bbox_inches='tight')
    plt.close()
    print(f'saved summary -> {out}')


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    lora_paths = get_unique_lora_paths()
    print(f'Unique LoRAs: {len(lora_paths)}\n')

    # accum[module][type] = list of (60,60) arrays, one per LoRA
    accum = {mod: {t: [] for t in ['A_V', 'B_U', 'dW_U', 'dW_V']}
             for mod in ALL_MODULES}

    t0 = time.time()
    for idx, path in enumerate(lora_paths):
        print(f'[{idx+1:3d}/{len(lora_paths)}] {os.path.basename(path)}', flush=True)
        try:
            with safe_open(path, framework='pt', device='cpu') as sf:
                if not is_dit_lora(sf):
                    print('  skip (not DiT LoRA)')
                    continue
                for mod in ALL_MODULES:
                    sims = compute_sims_one_lora(sf, mod)
                    for t, S in sims.items():
                        accum[mod][t].append(S)
        except Exception as e:
            print(f'  WARN: {e}')

        if (idx + 1) % 10 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (idx + 1) * (len(lora_paths) - idx - 1)
            print(f'  elapsed {elapsed/60:.1f}m  ETA {eta/60:.1f}m')

    # Aggregate
    print('\nAggregating ...')
    results = {}
    for mod in ALL_MODULES:
        results[mod] = {}
        for t in ['A_V', 'B_U', 'dW_U', 'dW_V']:
            mats = accum[mod][t]
            if not mats:
                results[mod][t] = {}
                continue
            stack = np.stack(mats)   # (N, 60, 60)
            results[mod][t] = {
                'mean': np.nanmean(stack, axis=0).tolist(),
                'std':  np.nanstd(stack,  axis=0).tolist(),
            }

    # Save JSON
    json_out = OUT_DIR / '27e_layer_sim.json'
    with open(json_out, 'w') as f:
        json.dump({
            'k_sim': K_SIM,
            'n_blocks': NUM_BLOCKS,
            'n_loras': len(lora_paths),
            'modules': results,
        }, f)
    print(f'Saved -> {json_out}')

    # Plots
    print('\nPlotting per-module heatmaps ...')
    for mod in ALL_MODULES:
        plot_module_heatmaps(mod, results[mod])

    print('\nPlotting summary grids ...')
    for t in ['A_V', 'B_U', 'dW_U', 'dW_V']:
        plot_grid(results, t)

    plot_cross_module_summary(results)

    total = time.time() - t0
    print(f'\nDone in {total/60:.1f} min.')


if __name__ == '__main__':
    main()
