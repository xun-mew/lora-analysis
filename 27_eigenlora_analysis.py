"""
Experiment 27: EigenLoRAx Analysis  (Algorithm 1, per-module, row-as-sample)

论文原意：
  对每个 module（如 attn.to_q），A_i ∈ R^{r × d_in}
  把 r 行当 r 个 d_in 维样本 → stack 成 (N_loras × blocks × r, d_in) 大矩阵 → SVD
  dim = d_in（约 3072），远小于把整个 A 拼成一个向量的做法。

输出:
  - 每个 module 的 top-K 累计方差、重建误差
  - 汇总到 group 级别用于画图
"""
import glob, json, os, sys
from pathlib import Path

import numpy as np
from tqdm import tqdm
from sklearn.decomposition import IncrementalPCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from safetensors import safe_open

LORA_DIR  = '/data/xun/lora_checkpoints/new'
OUT_DIR   = Path(__file__).parent / 'outputs'
FIG_DIR   = Path(__file__).parent / 'figures' / '27'
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

NUM_BLOCKS  = 60
N_COMPONENTS = 32       # 最多保留 32 个 PC（< rank=64 的一半）
TOP_K_LIST   = [1, 2, 4, 8, 16, 32]

# 每个 group 的 module 列表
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
            return sf.get_tensor(ka).float().numpy(), sf.get_tensor(kb).float().numpy()
    return None, None


def is_dit_lora(sf):
    return any('transformer_blocks' in k and 'lora_A' in k for k in sf.keys())


# ── per-module IncrementalPCA ─────────────────────────────────────────────────

def fit_module(lora_paths, block_list, module, mat='A'):
    """
    对单个 module、所有 block，把 A（或 B）的每一行当独立样本做 IncrementalPCA。
    每次 partial_fit 的 batch = rank 行（约 64 行，dim = d_in 或 d_out）
    返回 (ipca, n_samples) 或 (None, 0)
    """
    ipca = IncrementalPCA(n_components=N_COMPONENTS)
    n_batches = 0

    for path in lora_paths:
        try:
            with safe_open(path, framework='pt', device='cpu') as sf:
                if not is_dit_lora(sf):
                    continue
                for b in block_list:
                    A, B = get_AB(sf, b, module)
                    if A is None:
                        continue
                    rows = A if mat == 'A' else B.T   # A: (r, d_in)  B.T: (r, d_out)
                    if rows.shape[0] >= N_COMPONENTS:
                        ipca.partial_fit(rows)
                        n_batches += 1
        except Exception as e:
            tqdm.write(f'  WARN {os.path.basename(path)}: {e}')

    return (ipca, n_batches) if n_batches > 0 else (None, 0)


def recon_error_module(lora_paths, block_list, module, mat, ipca):
    """计算重建误差（以行为单位）"""
    Vt   = ipca.components_   # (N_COMPONENTS, dim)
    mean = ipca.mean_
    errors = {k: [] for k in TOP_K_LIST}

    for path in lora_paths:
        try:
            with safe_open(path, framework='pt', device='cpu') as sf:
                if not is_dit_lora(sf):
                    continue
                for b in block_list:
                    A, B = get_AB(sf, b, module)
                    if A is None:
                        continue
                    rows = A if mat == 'A' else B.T
                    for row in rows:
                        wc   = row - mean
                        norm = np.linalg.norm(wc)
                        if norm < 1e-9:
                            continue
                        for k in TOP_K_LIST:
                            coords = Vt[:k] @ wc
                            w_hat  = Vt[:k].T @ coords
                            errors[k].append(np.linalg.norm(wc - w_hat) / norm)
        except Exception:
            continue

    return {k: float(np.mean(v)) if v else 1.0 for k, v in errors.items()}


# ── 汇总 group 结果 ───────────────────────────────────────────────────────────

def aggregate_group(mod_results):
    """把一个 group 里所有 module 的结果取均值，返回 group-level summary。"""
    if not mod_results:
        return {}
    # 对每个 mat，把所有 module 的 cumvar / recon_errors 平均
    out = {}
    for mat in ['A', 'B']:
        evrs   = [r[mat]['evr']  for r in mod_results if mat in r and r[mat].get('evr')]
        recons = [r[mat]['recon'] for r in mod_results if mat in r and r[mat].get('recon')]
        if not evrs:
            out[mat] = {}
            continue
        # 均值 cumvar（evr 已是占总方差比例，直接平均再累加）
        min_len = min(len(e) for e in evrs)
        evr_mean = np.mean([np.array(e[:min_len]) for e in evrs], axis=0)
        cumvar   = np.cumsum(evr_mean)
        k90 = int(np.searchsorted(cumvar, 0.90)) + 1
        k95 = int(np.searchsorted(cumvar, 0.95)) + 1
        k99 = int(np.searchsorted(cumvar, 0.99)) + 1
        # 均值 recon
        mean_recon = {}
        for k in TOP_K_LIST:
            vals = [r.get(str(k), r.get(k, 1.0)) for r in recons]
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


# ── 画图 ──────────────────────────────────────────────────────────────────────

def plot_sv_spectrum(summary, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('EigenLoRAx — Cumulative Variance vs K PCs\n(per module group, rows of A/B as samples)',
                 fontsize=13, fontweight='bold')
    for ax, g in zip(axes.flatten(), MODULE_GROUPS):
        gd = summary.get(g, {})
        for mat, ls in [('A', '-'), ('B', '--')]:
            md = gd.get(mat, {})
            cv = md.get('cumvar')
            if not cv: continue
            cv = np.array(cv)
            ax.plot(np.arange(1, len(cv)+1), cv,
                    color=GROUP_COLORS[g], ls=ls, lw=2, label=f'mat {mat}')
        for thresh, col in [(0.90,'gray'),(0.95,'dimgray'),(0.99,'black')]:
            ax.axhline(thresh, color=col, lw=0.7, ls=':', alpha=0.6)
            ax.text(N_COMPONENTS-1, thresh+0.005, f'{int(thresh*100)}%', fontsize=7, color=col)
        ax.set_title(g, fontsize=10, fontweight='bold')
        ax.set_xlabel('K (# PCs)'); ax.set_ylabel('Cumulative variance')
        ax.set_xlim(1, N_COMPONENTS); ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8); ax.grid(alpha=0.25)
    plt.tight_layout()
    out = out_dir / 'sv_spectrum.png'
    plt.savefig(out, dpi=110, bbox_inches='tight'); plt.close()
    print(f'[27] saved {out}')


def plot_recon_error(summary, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('EigenLoRAx — Reconstruction Error vs K\n'
                 '(mean rel. Frobenius error per row)', fontsize=13, fontweight='bold')
    for ax, g in zip(axes.flatten(), MODULE_GROUPS):
        gd = summary.get(g, {})
        for mat, ls in [('A', '-'), ('B', '--')]:
            md = gd.get(mat, {})
            recon = md.get('recon_errors')
            if not recon: continue
            ks  = sorted(recon.keys())
            ax.plot(ks, [recon[k] for k in ks],
                    color=GROUP_COLORS[g], ls=ls, lw=2, marker='o', ms=5, label=f'mat {mat}')
        ax.axhline(0.1, color='green', lw=0.8, ls='--', alpha=0.5)
        ax.text(TOP_K_LIST[-1]-4, 0.12, '10%', fontsize=7, color='green')
        ax.set_title(g, fontsize=10, fontweight='bold')
        ax.set_xlabel('K'); ax.set_ylabel('Mean rel. error')
        ax.set_ylim(0, 1.05); ax.set_xticks(TOP_K_LIST)
        ax.legend(fontsize=8); ax.grid(alpha=0.25)
    plt.tight_layout()
    out = out_dir / 'recon_error.png'
    plt.savefig(out, dpi=110, bbox_inches='tight'); plt.close()
    print(f'[27] saved {out}')


def plot_n_pcs_threshold(summary, out_dir):
    groups = list(MODULE_GROUPS.keys())
    x = np.arange(len(groups))
    thresholds = [0.90, 0.95, 0.99]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('EigenLoRAx — PCs needed to reach variance threshold', fontsize=13, fontweight='bold')
    for ax_idx, mat in enumerate(['A', 'B']):
        ax = axes[ax_idx]
        width = 0.25
        for t_idx, thresh in enumerate(thresholds):
            n_pcs = []
            for g in groups:
                md = summary.get(g, {}).get(mat, {})
                cv = md.get('cumvar')
                if not cv:
                    n_pcs.append(0)
                    continue
                n_pcs.append(int(np.searchsorted(np.array(cv), thresh)) + 1)
            ax.bar(x + (t_idx-1)*width, n_pcs, width,
                   label=f'{int(thresh*100)}%', alpha=0.8,
                   color=[GROUP_COLORS[g] for g in groups])
        ax.set_title(f'Matrix {mat}', fontweight='bold')
        ax.set_xticks(x); ax.set_xticklabels(groups, rotation=20, ha='right')
        ax.set_ylabel('# PCs'); ax.legend(fontsize=9); ax.grid(alpha=0.2, axis='y')
    plt.tight_layout()
    out = out_dir / 'n_pcs_threshold.png'
    plt.savefig(out, dpi=110, bbox_inches='tight'); plt.close()
    print(f'[27] saved {out}')


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    lora_paths = sorted(glob.glob(os.path.join(LORA_DIR, '*.safetensors')))
    print(f'找到 {len(lora_paths)} 个 LoRA 文件\n')

    block_list = list(range(NUM_BLOCKS))
    summary    = {}
    json_out   = OUT_DIR / '27_eigenlora_analysis.json'

    for g, mods in MODULE_GROUPS.items():
        print(f'\n=== {g} ({len(mods)} modules) ===')
        mod_results = []

        for module in mods:
            mod_entry = {}
            for mat in ['A', 'B']:
                print(f'  [{module}] mat={mat} fit...', flush=True)
                ipca, n = fit_module(lora_paths, block_list, module, mat)
                if ipca is None:
                    print(f'    → 无数据')
                    mod_entry[mat] = {}
                    continue

                cumvar = np.cumsum(ipca.explained_variance_ratio_)
                k90 = int(np.searchsorted(cumvar, 0.90)) + 1
                k95 = int(np.searchsorted(cumvar, 0.95)) + 1
                print(f'    batches={n}  90%={k90}PC  95%={k95}PC  '
                      f'top1={cumvar[0]*100:.1f}%  top8={cumvar[min(7,len(cumvar)-1)]*100:.1f}%')

                # 从 cumvar 直接算近似重建误差（≈ sqrt(1 - cumvar_k)），不跑 recon 循环
                recon = {k: float(np.sqrt(max(0, 1 - cumvar[min(k,len(cumvar))-1])))
                         for k in TOP_K_LIST}
                print('    ' + '  '.join(f'K={k}→{v:.3f}' for k,v in sorted(recon.items())))

                mod_entry[mat] = {
                    'evr':   ipca.explained_variance_ratio_.tolist(),
                    'recon': recon,
                }
            mod_results.append(mod_entry)

        summary[g] = aggregate_group(mod_results)

        # 每个 group 完成后立即保存，防止崩溃丢失
        with open(json_out, 'w') as f:
            json.dump({'n_loras': len(lora_paths), 'top_k_list': TOP_K_LIST,
                       'summary': summary}, f, indent=2)
        print(f'  [保存中间结果 → {json_out}]')

    print(f'\n[27] 最终保存 {json_out}')
    plot_sv_spectrum(summary, FIG_DIR)
    plot_recon_error(summary, FIG_DIR)
    plot_n_pcs_threshold(summary, FIG_DIR)
    print('[27] 完成')


if __name__ == '__main__':
    main()
