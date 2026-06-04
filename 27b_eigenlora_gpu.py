"""
Experiment 27b: EigenLoRAx GPU Analysis  (Randomized SVD on GPU)

对每个 (module, mat)：
  1. 单次扫描所有 LoRA 文件，把所有行 stream 到 CPU float16 buffer
  2. 整体传 GPU，做 randomized SVD（Halko 2011 + power iterations）
  3. 计算 explained_variance_ratio（相对总方差，不归一化到 top-K 子空间）

速度 vs 27_eigenlora_analysis.py：减少 CPU IncrementalPCA 串行 SVD 开销，
主要瓶颈变为 I/O（文件读取）和 GPU transfer，预计快 10-20x。

所需包：torch, numpy, safetensors, matplotlib, tqdm（标准 ML Docker 均已内置）
"""

import glob, json, os
from pathlib import Path

import numpy as np
from tqdm import tqdm
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from safetensors import safe_open

LORA_DIR  = '/data/xun/lora_checkpoints/new'
OUT_DIR   = Path(__file__).parent / 'outputs'
FIG_DIR   = Path(__file__).parent / 'figures' / '27b'
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

DEVICE       = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_BLOCKS   = 60
N_COMPONENTS = 32
N_OVERSAMPLE = 10   # randomized SVD oversampling
N_POWER_ITER = 3    # power iterations for accuracy
TOP_K_LIST   = [1, 2, 4, 8, 16, 32]

MODULE_GROUPS = {
    'img_attn': ['attn.to_q', 'attn.to_k', 'attn.to_v', 'attn.to_out.0'],
    'txt_attn': ['attn.add_q_proj', 'attn.add_k_proj', 'attn.add_v_proj', 'attn.to_add_out'],
    'img_mlp':  ['img_mlp.net.0.proj', 'img_mlp.net.2'],
    'txt_mlp':  ['txt_mlp.net.0.proj', 'txt_mlp.net.2'],
    'img_mod':  ['img_mod.1'],
    'txt_mod':  ['txt_mod.1'],
}
GROUP_COLORS = {
    'img_attn': 'steelblue', 'txt_attn': 'cornflowerblue',
    'img_mlp':  'firebrick',  'txt_mlp':  'salmon',
    'img_mod':  'darkorange', 'txt_mod':  'gold',
}


# ── safetensors 读取 ──────────────────────────────────────────────────────────

def get_AB(sf, block, module):
    keys = sf.keys()
    for default in [True, False]:
        suf = 'default.weight' if default else 'weight'
        ka = f'transformer.transformer_blocks.{block}.{module}.lora_A.{suf}'
        kb = f'transformer.transformer_blocks.{block}.{module}.lora_B.{suf}'
        if ka in keys and kb in keys:
            return (sf.get_tensor(ka).float().numpy().astype(np.float16),
                    sf.get_tensor(kb).float().numpy().astype(np.float16))
    return None, None


def is_dit_lora(sf):
    return any('transformer_blocks' in k and 'lora_A' in k for k in sf.keys())


# ── 数据收集 ──────────────────────────────────────────────────────────────────

def collect_rows(lora_paths, block_list, module, mat='A'):
    """
    扫描所有 LoRA 文件，把 A（或 B.T）的每行收集成一个大矩阵。
    返回 float16 numpy array (N, dim)，不含 rank < N_COMPONENTS 的批次。
    """
    chunks = []
    for path in tqdm(lora_paths, desc=f'  {module}/{mat}', leave=False, ncols=80):
        try:
            with safe_open(path, framework='pt', device='cpu') as sf:
                if not is_dit_lora(sf):
                    continue
                for b in block_list:
                    A, B = get_AB(sf, b, module)
                    if A is None:
                        continue
                    rows = A if mat == 'A' else B.T  # (rank, dim)
                    if rows.shape[0] >= N_COMPONENTS:
                        chunks.append(rows)
        except Exception as e:
            tqdm.write(f'  WARN {os.path.basename(path)}: {e}')
    if not chunks:
        return None
    return np.concatenate(chunks, axis=0)  # (N, dim)  float16  ~2.8 GB


# ── GPU Randomized SVD ────────────────────────────────────────────────────────

def randomized_svd_gpu(X_fp16, n_components, n_oversample, n_power_iter, device):
    """
    Randomized SVD (Halko et al. 2011) on GPU.

    X_fp16  : float16 numpy (n_samples, n_features)
    返回    : evr (explained_variance_ratio, shape n_components, 降序)

    全程保持 X 为 float16 避免 OOM（对高维模块如 img_mod d=18432 尤其重要）。
    仅 matmul 输出和 QR/SVD 用 float32，这些是 (n, k) 小矩阵，内存可控。
    """
    n, d = X_fp16.shape
    k = min(n_components + n_oversample, min(n, d))

    # 传 GPU，保持 float16，in-place centering（零额外显存）
    X_gpu = torch.from_numpy(X_fp16).to(device)          # float16, e.g. 17.7 GB
    X_gpu -= X_gpu.mean(dim=0, keepdim=True)              # in-place, 不扩展 float32

    # ||X_c||_F^2：分块累加避免整体 float32 展开
    CHUNK = 4096
    total_var = 0.0
    for i in range(0, n, CHUNK):
        total_var += float(X_gpu[i:i + CHUNK].float().pow(2).sum())
    if total_var < 1e-10:
        del X_gpu
        return np.zeros(n_components, dtype=np.float32)

    # ── Randomized range finder（X 保持 float16，结果 cast 到 float32）──────
    Omega = torch.randn(d, k, device=device, dtype=torch.float16)
    Y = (X_gpu @ Omega).float()                 # (n, k) float32

    for _ in range(n_power_iter):
        Q,  _ = torch.linalg.qr(Y)             # (n, k) float32
        Z     = (X_gpu.T @ Q.half()).float()    # (d, k) float32
        Q2, _ = torch.linalg.qr(Z)             # (d, k) float32
        Y     = (X_gpu @ Q2.half()).float()     # (n, k) float32

    Q, _ = torch.linalg.qr(Y)                  # (n, k) float32

    # ── Small matrix SVD ─────────────────────────────────────────────────────
    B = (Q.half().T @ X_gpu).float()            # (k, d) float32
    del X_gpu
    _, S, _ = torch.linalg.svd(B, full_matrices=False)
    S = S[:n_components]

    evr = (S.pow(2) / total_var).cpu().numpy().astype(np.float32)
    return evr


# ── per-module fit ────────────────────────────────────────────────────────────

def fit_module_gpu(lora_paths, block_list, module, mat='A'):
    """
    收集数据 → GPU SVD → 返回 (evr, n_rows) 或 (None, 0)
    """
    X = collect_rows(lora_paths, block_list, module, mat)
    if X is None:
        return None, 0
    n, d = X.shape
    print(f'    rows={n:,}  dim={d}  → GPU SVD...', flush=True)
    evr = randomized_svd_gpu(X, N_COMPONENTS, N_OVERSAMPLE, N_POWER_ITER, DEVICE)
    del X
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return evr, n


# ── group aggregation ─────────────────────────────────────────────────────────

def aggregate_group(mod_results):
    if not mod_results:
        return {}
    out = {}
    for mat in ['A', 'B']:
        evrs   = [r[mat]['evr']   for r in mod_results if mat in r and r[mat].get('evr')]
        recons = [r[mat]['recon'] for r in mod_results if mat in r and r[mat].get('recon')]
        if not evrs:
            out[mat] = {}
            continue
        min_len  = min(len(e) for e in evrs)
        evr_mean = np.mean([np.array(e[:min_len]) for e in evrs], axis=0)
        cumvar   = np.cumsum(evr_mean)
        k90 = int(np.searchsorted(cumvar, 0.90)) + 1
        k95 = int(np.searchsorted(cumvar, 0.95)) + 1
        k99 = int(np.searchsorted(cumvar, 0.99)) + 1
        mean_recon = {}
        for k in TOP_K_LIST:
            vals = [r.get(k, r.get(str(k), 1.0)) for r in recons]
            mean_recon[k] = float(np.mean(vals))
        out[mat] = {
            'evr':          evr_mean.tolist(),
            'cumvar':       cumvar.tolist(),
            'k90': k90, 'k95': k95, 'k99': k99,
            'top1_var':     float(cumvar[0]),
            'top8_var':     float(cumvar[min(7, len(cumvar)-1)]),
            'recon_errors': mean_recon,
        }
    return out


# ── plots ─────────────────────────────────────────────────────────────────────

def plot_sv_spectrum(summary, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('EigenLoRAx — Cumulative Variance vs K PCs\n(rows of A/B as samples, GPU randomized SVD)',
                 fontsize=13, fontweight='bold')
    for ax, g in zip(axes.flatten(), MODULE_GROUPS):
        gd = summary.get(g, {})
        for mat, ls in [('A', '-'), ('B', '--')]:
            cv = gd.get(mat, {}).get('cumvar')
            if not cv:
                continue
            cv = np.array(cv)
            ax.plot(np.arange(1, len(cv)+1), cv,
                    color=GROUP_COLORS[g], ls=ls, lw=2, label=f'mat {mat}')
        for thresh, col in [(0.90, 'gray'), (0.95, 'dimgray'), (0.99, 'black')]:
            ax.axhline(thresh, color=col, lw=0.7, ls=':', alpha=0.6)
            ax.text(N_COMPONENTS - 1, thresh + 0.005, f'{int(thresh*100)}%', fontsize=7, color=col)
        ax.set_title(g, fontsize=10, fontweight='bold')
        ax.set_xlabel('K (# PCs)'); ax.set_ylabel('Cumulative variance')
        ax.set_xlim(1, N_COMPONENTS); ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8); ax.grid(alpha=0.25)
    plt.tight_layout()
    out = out_dir / 'sv_spectrum.png'
    plt.savefig(out, dpi=110, bbox_inches='tight'); plt.close()
    print(f'[27b] saved {out}')


def plot_recon_error(summary, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('EigenLoRAx — Reconstruction Error vs K\n'
                 '(approx: sqrt(1 - cumvar_k), relative to total variance)',
                 fontsize=13, fontweight='bold')
    for ax, g in zip(axes.flatten(), MODULE_GROUPS):
        gd = summary.get(g, {})
        for mat, ls in [('A', '-'), ('B', '--')]:
            recon = gd.get(mat, {}).get('recon_errors')
            if not recon:
                continue
            ks = sorted(recon.keys())
            ax.plot(ks, [recon[k] for k in ks],
                    color=GROUP_COLORS[g], ls=ls, lw=2, marker='o', ms=5, label=f'mat {mat}')
        ax.axhline(0.1, color='green', lw=0.8, ls='--', alpha=0.5)
        ax.text(TOP_K_LIST[-1] - 4, 0.12, '10%', fontsize=7, color='green')
        ax.set_title(g, fontsize=10, fontweight='bold')
        ax.set_xlabel('K'); ax.set_ylabel('Mean rel. error')
        ax.set_ylim(0, 1.05); ax.set_xticks(TOP_K_LIST)
        ax.legend(fontsize=8); ax.grid(alpha=0.25)
    plt.tight_layout()
    out = out_dir / 'recon_error.png'
    plt.savefig(out, dpi=110, bbox_inches='tight'); plt.close()
    print(f'[27b] saved {out}')


def plot_n_pcs_threshold(summary, out_dir):
    groups = list(MODULE_GROUPS.keys())
    x = np.arange(len(groups))
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('EigenLoRAx — PCs needed to reach variance threshold', fontsize=13, fontweight='bold')
    for ax_idx, mat in enumerate(['A', 'B']):
        ax = axes[ax_idx]
        width = 0.25
        for t_idx, (thresh, label) in enumerate([(0.90, '90%'), (0.95, '95%'), (0.99, '99%')]):
            n_pcs = []
            for g in groups:
                cv = summary.get(g, {}).get(mat, {}).get('cumvar')
                n_pcs.append(min(int(np.searchsorted(np.array(cv), thresh)) + 1, N_COMPONENTS)
                             if cv else 0)
            ax.bar(x + (t_idx - 1) * width, n_pcs, width, label=label, alpha=0.8,
                   color=[GROUP_COLORS[g] for g in groups])
        ax.set_title(f'Matrix {mat}', fontweight='bold')
        ax.set_xticks(x); ax.set_xticklabels(groups, rotation=20, ha='right')
        ax.set_ylabel('# PCs'); ax.legend(fontsize=9); ax.grid(alpha=0.2, axis='y')
    plt.tight_layout()
    out = out_dir / 'n_pcs_threshold.png'
    plt.savefig(out, dpi=110, bbox_inches='tight'); plt.close()
    print(f'[27b] saved {out}')


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    lora_paths = sorted(glob.glob(os.path.join(LORA_DIR, '*.safetensors')))
    print(f'Found {len(lora_paths)} LoRA files')
    print(f'Device: {DEVICE}')
    if DEVICE == 'cuda':
        props = torch.cuda.get_device_properties(0)
        print(f'GPU: {props.name}  VRAM: {props.total_memory/1e9:.1f} GB')

    block_list = list(range(NUM_BLOCKS))
    json_out   = OUT_DIR / '27b_eigenlora_gpu.json'

    # 断点续跑：加载已有结果
    if json_out.exists():
        with open(json_out) as f:
            prev = json.load(f)
        summary    = prev.get('summary', {})
        per_module = prev.get('per_module', {})
        done = [g for g, v in summary.items() if v.get('A', {}).get('cumvar') and
                v.get('B', {}).get('cumvar') and g in per_module]
        print(f'[resume] loaded {json_out}, 已完成: {done}')
    else:
        summary, per_module = {}, {}

    for g, mods in MODULE_GROUPS.items():
        # 跳过已有完整结果（group summary + per_module 都有）的 group
        if (summary.get(g, {}).get('A', {}).get('cumvar') and
                summary.get(g, {}).get('B', {}).get('cumvar') and
                g in per_module):
            print(f'\n=== {g} — SKIP (已有结果) ===')
            continue

        print(f'\n=== {g} ({len(mods)} modules) ===')
        mod_results = []
        per_module[g] = {}

        for module in mods:
            mod_entry = {}
            per_module[g][module] = {}
            for mat in ['A', 'B']:
                print(f'  [{module}] mat={mat}', flush=True)
                evr, n_rows = fit_module_gpu(lora_paths, block_list, module, mat)
                if evr is None:
                    print(f'    → no data')
                    mod_entry[mat] = {}
                    continue

                cumvar = np.cumsum(evr)
                k90 = int(np.searchsorted(cumvar, 0.90)) + 1
                k95 = int(np.searchsorted(cumvar, 0.95)) + 1
                print(f'    rows={n_rows:,}  90%={k90}PC  95%={k95}PC  '
                      f'top1={cumvar[0]*100:.1f}%  top8={cumvar[min(7,len(cumvar)-1)]*100:.1f}%  '
                      f'total_evr={cumvar[-1]*100:.1f}%')

                recon = {k: float(np.sqrt(max(0.0, 1.0 - cumvar[min(k, len(cumvar)) - 1])))
                         for k in TOP_K_LIST}
                print('    ' + '  '.join(f'K={k}→{v:.3f}' for k, v in sorted(recon.items())))

                mod_entry[mat] = {'evr': evr.tolist(), 'recon': recon}
                per_module[g][module][mat] = {
                    'n_rows': n_rows,
                    'top1':   float(cumvar[0]),
                    'top8':   float(cumvar[min(7, len(cumvar)-1)]),
                    'top32':  float(cumvar[-1]),
                    'k90': k90, 'k95': k95,
                    'recon': recon,
                }
            mod_results.append(mod_entry)

        summary[g] = aggregate_group(mod_results)

        with open(json_out, 'w') as f:
            json.dump({'n_loras': len(lora_paths), 'top_k_list': TOP_K_LIST,
                       'n_components': N_COMPONENTS, 'summary': summary,
                       'per_module': per_module}, f, indent=2)
        print(f'  [saved → {json_out}]')

    print(f'\n[27b] final JSON: {json_out}')
    plot_sv_spectrum(summary, FIG_DIR)
    plot_recon_error(summary, FIG_DIR)
    plot_n_pcs_threshold(summary, FIG_DIR)
    print('[27b] done')


if __name__ == '__main__':
    main()
