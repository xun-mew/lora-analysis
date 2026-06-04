"""
Experiment 27c: EigenLoRAx per (module, block) analysis

核心问题：LoRA 权重空间是否存在跨用户可复用的低维结构？

方法：
  对每个 (module, mat, block)，把 N_loras 个 LoRA 在该 block 的 A（或 B.T）行
  当作样本做 GPU randomized SVD，计算 explained_variance_ratio。
  top-K EVR 越高 → 越多 LoRA 共享相同方向 → 越可复用。

去重：同一 modelid 的多次训练只保留第一个，确保 100 个独立 LoRA。

输出（outputs/27c_per_block.json）：
  per_block[module][mat][block] = {top1, top8, top32, k90, k95, n_rows, evr[32]}

图表（figures/27c/）：
  heatmap_top{1,8,32}_mat{A,B}.png  — block×module 热图
  block_avg_matA.png / block_avg_matB.png — 各 block 均值曲线
  module_summary_mat{A,B}.png       — 各 module 均值 EVR 曲线
  reusability_scatter.png           — top8 vs top32 散点（all module×block）
"""

import csv, glob, json, os
from pathlib import Path
from collections import OrderedDict

import numpy as np
from tqdm import tqdm
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from safetensors import safe_open

# ── 路径 ──────────────────────────────────────────────────────────────────────
LORA_DIR  = '/data/xun/lora_checkpoints/new'
LORA_CSV  = '/data/xun/lora_checkpoints/lora_list/sqllab_untitled_query_1_20260513T092006.csv'
OUT_DIR   = Path(__file__).parent / 'outputs'
FIG_DIR   = Path(__file__).parent / 'figures' / '27c'
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# ── 超参 ──────────────────────────────────────────────────────────────────────
DEVICE       = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_BLOCKS   = 60
N_COMPONENTS = 32
N_OVERSAMPLE = 10
N_POWER_ITER = 3
TOP_K_LIST   = [1, 2, 4, 8, 16, 32]

# ── 模块定义 ──────────────────────────────────────────────────────────────────
MODULE_GROUPS = OrderedDict([
    ('img_attn', ['attn.to_q', 'attn.to_k', 'attn.to_v', 'attn.to_out.0']),
    ('txt_attn', ['attn.add_q_proj', 'attn.add_k_proj', 'attn.add_v_proj', 'attn.to_add_out']),
    ('img_mlp',  ['img_mlp.net.0.proj', 'img_mlp.net.2']),
    ('txt_mlp',  ['txt_mlp.net.0.proj', 'txt_mlp.net.2']),
    ('img_mod',  ['img_mod.1']),
    ('txt_mod',  ['txt_mod.1']),
])
ALL_MODULES  = [m for mods in MODULE_GROUPS.values() for m in mods]
GROUP_OF     = {m: g for g, mods in MODULE_GROUPS.items() for m in mods}
GROUP_COLORS = {
    'img_attn': '#2171b5', 'txt_attn': '#6baed6',
    'img_mlp':  '#cb181d', 'txt_mlp':  '#fb6a4a',
    'img_mod':  '#d94801', 'txt_mod':  '#fdae6b',
}
MOD_SHORT = {
    'attn.to_q': 'to_q', 'attn.to_k': 'to_k',
    'attn.to_v': 'to_v', 'attn.to_out.0': 'to_out',
    'attn.add_q_proj': 'add_q', 'attn.add_k_proj': 'add_k',
    'attn.add_v_proj': 'add_v', 'attn.to_add_out': 'add_out',
    'img_mlp.net.0.proj': 'img_ff1', 'img_mlp.net.2': 'img_ff2',
    'txt_mlp.net.0.proj': 'txt_ff1', 'txt_mlp.net.2': 'txt_ff2',
    'img_mod.1': 'img_mod', 'txt_mod.1': 'txt_mod',
}


# ── LoRA 路径（去重：每个 modelid 保留第一个）────────────────────────────────

def get_unique_lora_paths():
    seen_models = set()
    unique_keys = []
    with open(LORA_CSV) as f:
        for row in csv.DictReader(f):
            mid = row['modelid']
            if mid not in seen_models:
                seen_models.add(mid)
                # s3_key 的文件名部分即本地文件名
                fname = os.path.basename(row['s3_key'])
                local = os.path.join(LORA_DIR, fname)
                if os.path.exists(local):
                    unique_keys.append(local)
    return sorted(unique_keys)


# ── safetensors ───────────────────────────────────────────────────────────────

def get_AB(sf, block, module):
    for default in [True, False]:
        suf = 'default.weight' if default else 'weight'
        ka = f'transformer.transformer_blocks.{block}.{module}.lora_A.{suf}'
        kb = f'transformer.transformer_blocks.{block}.{module}.lora_B.{suf}'
        if ka in sf.keys() and kb in sf.keys():
            return (sf.get_tensor(ka).float().numpy().astype(np.float16),
                    sf.get_tensor(kb).float().numpy().astype(np.float16))
    return None, None


def is_dit_lora(sf):
    return any('transformer_blocks' in k and 'lora_A' in k for k in sf.keys())


# ── GPU Randomized SVD ────────────────────────────────────────────────────────

def randomized_svd_gpu(X_fp16, n_components, n_oversample, n_power_iter, device):
    """全程 float16 避免 OOM，返回 evr: float32 (n_components,) 降序。"""
    n, d = X_fp16.shape
    k = min(n_components + n_oversample, min(n, d))

    X = torch.from_numpy(X_fp16).to(device)
    X -= X.mean(dim=0, keepdim=True)          # in-place centering

    total_var = sum(
        float(X[i:i+4096].float().pow(2).sum())
        for i in range(0, n, 4096)
    )
    if total_var < 1e-10:
        del X
        return np.zeros(n_components, dtype=np.float32)

    Omega = torch.randn(d, k, device=device, dtype=torch.float16)
    Y = (X @ Omega).float()
    for _ in range(n_power_iter):
        Q,  _ = torch.linalg.qr(Y)
        Z     = (X.T @ Q.half()).float()
        Q2, _ = torch.linalg.qr(Z)
        Y     = (X @ Q2.half()).float()
    Q, _ = torch.linalg.qr(Y)
    B = (Q.half().T @ X).float()
    del X
    _, S, _ = torch.linalg.svd(B, full_matrices=False)
    evr = (S[:n_components].pow(2) / total_var).cpu().numpy().astype(np.float32)
    return evr


# ── per-block fit ─────────────────────────────────────────────────────────────

def fit_per_block(lora_paths, module, mat, block_list):
    """
    单次文件扫描收集所有 block 数据，然后逐 block GPU SVD。
    返回 {block_int: {top1, top8, top32, k90, k95, n_rows, evr}}
    """
    bufs = {b: [] for b in block_list}

    for path in tqdm(lora_paths, desc=f'  {MOD_SHORT[module]}/{mat}', leave=False, ncols=80):
        try:
            with safe_open(path, framework='pt', device='cpu') as sf:
                if not is_dit_lora(sf):
                    continue
                for b in block_list:
                    A, B = get_AB(sf, b, module)
                    if A is None:
                        continue
                    rows = A if mat == 'A' else B.T
                    if rows.shape[0] >= N_COMPONENTS:
                        bufs[b].append(rows)
        except Exception as e:
            tqdm.write(f'  WARN {os.path.basename(path)}: {e}')

    results = {}
    for b in block_list:
        if not bufs[b]:
            continue
        X   = np.concatenate(bufs[b], axis=0)
        evr = randomized_svd_gpu(X, N_COMPONENTS, N_OVERSAMPLE, N_POWER_ITER, DEVICE)
        del X
        cv  = np.cumsum(evr)
        k90 = int(np.searchsorted(cv, 0.90)) + 1
        k95 = int(np.searchsorted(cv, 0.95)) + 1
        results[b] = {
            'n_rows': int(sum(r.shape[0] for r in bufs[b])),
            'top1':   float(cv[0]),
            'top8':   float(cv[min(7, len(cv)-1)]),
            'top32':  float(cv[-1]),
            'k90': k90, 'k95': k95,
            'evr':    evr.tolist(),
        }

    del bufs
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return results


# ── 可视化 ────────────────────────────────────────────────────────────────────

def _make_matrix(per_block, metric, mat):
    """返回 (n_blocks, n_modules) 矩阵，单位 %。"""
    data = np.full((NUM_BLOCKS, len(ALL_MODULES)), np.nan)
    for j, mod in enumerate(ALL_MODULES):
        for b in range(NUM_BLOCKS):
            v = per_block.get(mod, {}).get(mat, {}).get(str(b), {}).get(metric)
            if v is not None:
                data[b, j] = v * 100
    return data


def plot_heatmap(per_block, metric, mat, out_dir):
    data = _make_matrix(per_block, metric, mat)
    vmax = {'top1': 5, 'top8': 20, 'top32': 30}[metric]

    fig, ax = plt.subplots(figsize=(16, 9))
    im = ax.imshow(data, aspect='auto', cmap='YlOrRd', vmin=0, vmax=vmax)
    cb = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cb.set_label(f'{metric} EVR (%)', fontsize=10)

    # x 轴标签（module 短名 + group 颜色）
    ax.set_xticks(range(len(ALL_MODULES)))
    xlabels = [MOD_SHORT[m] for m in ALL_MODULES]
    ax.set_xticklabels(xlabels, rotation=45, ha='right', fontsize=8)
    # group 分隔线 + 顶部 group 标签
    boundaries, cur = [], 0
    for g, mods in MODULE_GROUPS.items():
        mid = cur + len(mods) / 2 - 0.5
        ax.text(mid, -3.5, g, ha='center', va='bottom', fontsize=8,
                color=GROUP_COLORS[g], fontweight='bold',
                transform=ax.get_xaxis_transform())
        cur += len(mods)
        if cur < len(ALL_MODULES):
            ax.axvline(cur - 0.5, color='white', lw=1.5)
            boundaries.append(cur - 0.5)

    ax.set_yticks(range(0, NUM_BLOCKS, 5))
    ax.set_yticklabels(range(0, NUM_BLOCKS, 5), fontsize=7)
    ax.set_xlabel('Module', fontsize=10)
    ax.set_ylabel('Block index', fontsize=10)
    ax.set_title(
        f'EigenLoRAx per-block — {metric} EVR (%)  [mat {mat}]\n'
        f'100 unique LoRAs, {N_COMPONENTS} PCs, higher = more reusable',
        fontweight='bold', fontsize=11)

    # 标出全局最大值
    flat = np.nanargmax(data)
    bi, bj = np.unravel_index(flat, data.shape)
    ax.scatter(bj, bi, marker='*', s=120, c='blue', zorder=5,
               label=f'max={data[bi,bj]:.1f}% ({MOD_SHORT[ALL_MODULES[bj]]}, blk{bi})')
    ax.legend(fontsize=8, loc='upper right')

    plt.tight_layout()
    out = out_dir / f'heatmap_{metric}_mat{mat}.png'
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'[27c] {out}')


def plot_block_profile(per_block, mat, out_dir):
    """每个 block 的平均 top1/top8/top32（跨所有 module）"""
    blocks = list(range(NUM_BLOCKS))
    profiles = {k: [] for k in ['top1', 'top8', 'top32']}
    for b in blocks:
        for metric in profiles:
            vals = [per_block.get(mod, {}).get(mat, {}).get(str(b), {}).get(metric)
                    for mod in ALL_MODULES]
            vals = [v for v in vals if v is not None]
            profiles[metric].append(np.mean(vals) * 100 if vals else np.nan)

    fig, ax = plt.subplots(figsize=(14, 4))
    colors = {'top1': '#2171b5', 'top8': '#cb181d', 'top32': '#d94801'}
    for metric, vals in profiles.items():
        ax.plot(blocks, vals, lw=1.8, label=metric, color=colors[metric])
    ax.fill_between(blocks, profiles['top1'], profiles['top32'], alpha=0.08, color='gray')
    ax.set_xlabel('Block index', fontsize=10)
    ax.set_ylabel('Mean EVR across modules (%)', fontsize=10)
    ax.set_title(f'Block-level reusability profile  [mat {mat}]', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out = out_dir / f'block_profile_mat{mat}.png'
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'[27c] {out}')


def plot_module_evr_curves(per_block, mat, out_dir):
    """每个 module 的均值 EVR 曲线（平均跨所有 block）"""
    fig, axes = plt.subplots(2, 7, figsize=(22, 7), sharey=True)
    fig.suptitle(f'Mean EVR curve per module (avg across 60 blocks)  [mat {mat}]',
                 fontweight='bold', fontsize=12)
    for ax, mod in zip(axes.flatten(), ALL_MODULES):
        evr_list = []
        for b in range(NUM_BLOCKS):
            v = per_block.get(mod, {}).get(mat, {}).get(str(b), {}).get('evr')
            if v:
                evr_list.append(np.cumsum(v))
        if not evr_list:
            ax.set_visible(False)
            continue
        mean_cv = np.mean(evr_list, axis=0) * 100
        std_cv  = np.std(evr_list,  axis=0) * 100
        ks = np.arange(1, len(mean_cv)+1)
        g  = GROUP_OF[mod]
        ax.plot(ks, mean_cv, color=GROUP_COLORS[g], lw=2)
        ax.fill_between(ks, mean_cv-std_cv, mean_cv+std_cv, alpha=0.2, color=GROUP_COLORS[g])
        for t, ls in [(90,'--'),(95,':')]:
            ax.axhline(t, color='gray', lw=0.7, ls=ls)
        ax.set_title(MOD_SHORT[mod], fontsize=9, fontweight='bold', color=GROUP_COLORS[g])
        ax.set_xlim(1, N_COMPONENTS)
        ax.set_ylim(0, max(mean_cv.max()+5, 15))
        ax.set_xlabel('K', fontsize=7)
        ax.grid(alpha=0.2)
    for ax in axes.flatten()[len(ALL_MODULES):]:
        ax.set_visible(False)
    plt.tight_layout()
    out = out_dir / f'module_evr_curves_mat{mat}.png'
    plt.savefig(out, dpi=110, bbox_inches='tight')
    plt.close()
    print(f'[27c] {out}')


def plot_reusability_scatter(per_block, out_dir):
    """散点图：top8 vs top32 for all (module, block, mat)，显示分布形状"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('LoRA reusability scatter: top8 vs top32 EVR\n'
                 '(each dot = one module×block, color = module group)',
                 fontweight='bold', fontsize=11)
    for ax, mat in zip(axes, ['A', 'B']):
        for g, mods in MODULE_GROUPS.items():
            xs, ys = [], []
            for mod in mods:
                for b in range(NUM_BLOCKS):
                    entry = per_block.get(mod, {}).get(mat, {}).get(str(b), {})
                    if entry:
                        xs.append(entry['top8']  * 100)
                        ys.append(entry['top32'] * 100)
            ax.scatter(xs, ys, s=8, alpha=0.5, color=GROUP_COLORS[g], label=g)
        ax.plot([0, 50], [0, 50], 'k--', lw=0.8, alpha=0.4)
        ax.set_xlabel('top8 EVR (%)')
        ax.set_ylabel('top32 EVR (%)')
        ax.set_title(f'mat {mat}', fontweight='bold')
        ax.legend(fontsize=7, markerscale=2)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    out = out_dir / 'reusability_scatter.png'
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'[27c] {out}')


def plot_summary_table(per_block, out_dir):
    """打印 + 保存 module-level 汇总（所有 block 均值）"""
    rows = []
    for mat in ['A', 'B']:
        for mod in ALL_MODULES:
            vals = {k: [] for k in ['top1', 'top8', 'top32', 'k90']}
            for b in range(NUM_BLOCKS):
                entry = per_block.get(mod, {}).get(mat, {}).get(str(b), {})
                for k in vals:
                    if k in entry:
                        vals[k].append(entry[k])
            if not vals['top8']:
                continue
            rows.append({
                'module': MOD_SHORT[mod], 'mat': mat, 'group': GROUP_OF[mod],
                'top1':  np.mean(vals['top1'])  * 100,
                'top8':  np.mean(vals['top8'])  * 100,
                'top32': np.mean(vals['top32']) * 100,
                'k90':   np.mean(vals['k90']),
                'top8_max': np.max(vals['top8']) * 100,
            })

    # 按 top8 降序打印
    rows.sort(key=lambda r: -r['top8'])
    print(f'\n{"module":12s} {"mat":3s} {"group":10s} {"top1%":>6} {"top8%":>6} '
          f'{"top32%":>7} {"k90":>5} {"top8_max%":>10}')
    print('-' * 65)
    for r in rows:
        print(f'{r["module"]:12s} {r["mat"]:3s} {r["group"]:10s} '
              f'{r["top1"]:6.2f} {r["top8"]:6.2f} {r["top32"]:7.2f} '
              f'{r["k90"]:5.1f} {r["top8_max"]:10.2f}')

    # 保存为 txt
    out = out_dir / 'summary_table.txt'
    with open(out, 'w') as f:
        f.write(f'{"module":12s} {"mat":3s} {"group":10s} {"top1%":>6} {"top8%":>6} '
                f'{"top32%":>7} {"k90":>5} {"top8_max%":>10}\n')
        f.write('-' * 65 + '\n')
        for r in rows:
            f.write(f'{r["module"]:12s} {r["mat"]:3s} {r["group"]:10s} '
                    f'{r["top1"]:6.2f} {r["top8"]:6.2f} {r["top32"]:7.2f} '
                    f'{r["k90"]:5.1f} {r["top8_max"]:10.2f}\n')
    print(f'[27c] {out}')


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    lora_paths = get_unique_lora_paths()
    print(f'Using {len(lora_paths)} unique LoRAs (dedup by modelid)')
    print(f'Device: {DEVICE}')
    if DEVICE == 'cuda':
        props = torch.cuda.get_device_properties(0)
        print(f'GPU: {props.name}  VRAM: {props.total_memory/1e9:.1f} GB')

    block_list = list(range(NUM_BLOCKS))
    json_out   = OUT_DIR / '27c_per_block.json'

    # 断点续跑
    if json_out.exists():
        with open(json_out) as f:
            saved = json.load(f)
        per_block = saved.get('per_block', {})
        done = sum(1 for mod in ALL_MODULES for mat in ['A','B']
                   if per_block.get(mod, {}).get(mat))
        print(f'[resume] 已完成 {done}/{len(ALL_MODULES)*2} pairs')
    else:
        per_block = {}

    total = len(ALL_MODULES) * 2
    idx   = 0
    for module in ALL_MODULES:
        if module not in per_block:
            per_block[module] = {}
        for mat in ['A', 'B']:
            idx += 1
            if per_block[module].get(mat):
                print(f'[{idx:2d}/{total}] SKIP {MOD_SHORT[module]} mat={mat}')
                continue
            print(f'\n[{idx:2d}/{total}] {MOD_SHORT[module]} mat={mat}', flush=True)
            results = fit_per_block(lora_paths, module, mat, block_list)
            per_block[module][mat] = {str(b): v for b, v in results.items()}

            top8_vals = [v['top8'] for v in results.values()]
            print(f'  blocks={len(results)}  mean_top8={np.mean(top8_vals)*100:.2f}%  '
                  f'max_top8={np.max(top8_vals)*100:.2f}%')

            with open(json_out, 'w') as f:
                json.dump({'n_loras': len(lora_paths), 'n_components': N_COMPONENTS,
                           'top_k_list': TOP_K_LIST, 'per_block': per_block}, f)

    print('\n[27c] all fits done. Plotting...')

    for mat in ['A', 'B']:
        for metric in ['top1', 'top8', 'top32']:
            plot_heatmap(per_block, metric, mat, FIG_DIR)
        plot_block_profile(per_block, mat, FIG_DIR)
        plot_module_evr_curves(per_block, mat, FIG_DIR)

    plot_reusability_scatter(per_block, FIG_DIR)
    plot_summary_table(per_block, FIG_DIR)

    print('[27c] done')


if __name__ == '__main__':
    main()
