"""
Simple heatmap: how much do 100 LoRAs agree at each (block, module) location?
Color = % of each LoRA's weight explained by 8 shared directions (0-100%).
Green = high agreement (reusable), Red = low agreement (each LoRA unique).
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

JSON_PATH = Path(__file__).parent / 'outputs' / '27c_per_block.json'
FIG_DIR   = Path(__file__).parent / 'figures' / '27c'
FIG_DIR.mkdir(exist_ok=True)

MODULE_GROUPS = {
    'img_attn': ['attn.to_q', 'attn.to_k', 'attn.to_v', 'attn.to_out.0'],
    'txt_attn': ['attn.add_q_proj', 'attn.add_k_proj', 'attn.add_v_proj', 'attn.to_add_out'],
    'img_mlp':  ['img_mlp.net.0.proj', 'img_mlp.net.2'],
    'txt_mlp':  ['txt_mlp.net.0.proj', 'txt_mlp.net.2'],
    'img_mod':  ['img_mod.1'],
    'txt_mod':  ['txt_mod.1'],
}
ALL_MODULES = [m for mods in MODULE_GROUPS.values() for m in mods]
GROUP_OF    = {m: g for g, mods in MODULE_GROUPS.items() for m in mods}

SHORT = {
    'attn.to_q':          'to_q',
    'attn.to_k':          'to_k',
    'attn.to_v':          'to_v',
    'attn.to_out.0':      'to_out',
    'attn.add_q_proj':    'add_q',
    'attn.add_k_proj':    'add_k',
    'attn.add_v_proj':    'add_v',
    'attn.to_add_out':    'add_out',
    'img_mlp.net.0.proj': 'img_ff1',
    'img_mlp.net.2':      'img_ff2',
    'txt_mlp.net.0.proj': 'txt_ff1',
    'txt_mlp.net.2':      'txt_ff2',
    'img_mod.1':          'img_mod',
    'txt_mod.1':          'txt_mod',
}
GROUP_COLOR = {
    'img_attn': '#2166ac', 'txt_attn': '#74add1',
    'img_mlp':  '#d73027', 'txt_mlp':  '#f46d43',
    'img_mod':  '#a50026', 'txt_mod':  '#fdae61',
}

d  = json.load(open(JSON_PATH))
pb = d['per_block']
NUM_BLOCKS = 60

for mat in ['A', 'B']:
    # build matrix
    data = np.full((NUM_BLOCKS, len(ALL_MODULES)), np.nan)
    for j, mod in enumerate(ALL_MODULES):
        for b in range(NUM_BLOCKS):
            v = pb.get(mod, {}).get(mat, {}).get(str(b), {}).get('top8')
            if v is not None:
                data[b, j] = v * 100

    fig, ax = plt.subplots(figsize=(16, 10))

    im = ax.imshow(data, aspect='auto', cmap='RdYlGn',
                   vmin=0, vmax=100, origin='upper')

    # colorbar
    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label('Agreement among 100 LoRAs  (8-direction coverage %)',
                   fontsize=11)
    cbar.set_ticks([0, 25, 50, 75, 100])
    cbar.set_ticklabels(['0%  (all unique)', '25%', '50%', '75%', '100%  (all same)'],
                        fontsize=9)

    # x-axis: module short names, colored by group
    ax.set_xticks(range(len(ALL_MODULES)))
    ax.set_xticklabels([SHORT[m] for m in ALL_MODULES],
                       rotation=40, ha='right', fontsize=9)
    for tick, mod in zip(ax.get_xticklabels(), ALL_MODULES):
        tick.set_color(GROUP_COLOR[GROUP_OF[mod]])

    # group bracket lines on top x-axis
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks([])
    cur = 0
    for g, mods in MODULE_GROUPS.items():
        left  = cur - 0.5
        right = cur + len(mods) - 0.5
        mid   = (left + right) / 2
        ax2.annotate('', xy=(right, 1), xytext=(left, 1),
                     xycoords=('data', 'axes fraction'),
                     textcoords=('data', 'axes fraction'),
                     arrowprops=dict(arrowstyle='-', color=GROUP_COLOR[g], lw=2))
        ax2.text(mid, 1.04, g, ha='center', va='bottom',
                 fontsize=8.5, color=GROUP_COLOR[g], fontweight='bold',
                 transform=ax2.get_xaxis_transform())
        if cur > 0:
            ax.axvline(cur - 0.5, color='white', lw=1.5, alpha=0.7)
        cur += len(mods)

    # y-axis
    ax.set_yticks(range(0, NUM_BLOCKS, 5))
    ax.set_yticklabels([f'block {b}' for b in range(0, NUM_BLOCKS, 5)], fontsize=9)
    ax.set_ylabel('Transformer block index  (0 = first, 59 = last)', fontsize=11)

    # mark maximum
    flat = np.nanargmax(data)
    bi, bj = np.unravel_index(flat, data.shape)
    ax.scatter(bj, bi, marker='*', s=350, c='blue', zorder=5,
               label=f'Max: {data[bi,bj]:.0f}%  ({SHORT[ALL_MODULES[bj]]}, block {bi})')
    ax.legend(fontsize=9, loc='lower right',
              framealpha=0.85, edgecolor='gray')

    mat_desc = 'A matrix  [input projection — which features to read]' if mat == 'A' \
               else 'B matrix  [output projection — how to modify the output]'
    ax.set_title(
        f'{mat_desc}\n'
        f'Each cell = % of a LoRA\'s weight at that location captured by 8 shared directions\n'
        f'Green (high %) = LoRAs share common structure here   |   '
        f'Red (low %) = every LoRA is different',
        fontsize=10.5, fontweight='bold', pad=28
    )

    plt.tight_layout()
    out = FIG_DIR / f'agreement_mat{mat}.png'
    fig.savefig(out, dpi=130, bbox_inches='tight')
    plt.close()
    print(f'saved -> {out}')

print('done')
