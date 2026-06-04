"""
Experiment 17: LoRA Design Summary Visualization

Synthesizes all findings into a comprehensive LoRA design guide:
- Phase map with LoRA recommendations
- Rank requirements heatmap
- MLP sparsity overlaid with sensitivity
- Final LoRA parameter budget breakdown
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

OUT_DIR = "/data/xun/github_mew/trans_tools"

# Load all experimental data
def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

gate_data = load_json(f"{OUT_DIR}/outputs/11_activation_gates.json")
entropy_data = load_json(f"{OUT_DIR}/outputs/12_attention_entropy.json")
lora_data = load_json(f"{OUT_DIR}/outputs/14_lora_sensitivity.json")
comp_data = load_json(f"{OUT_DIR}/outputs/15_component_sensitivity.json")
sparsity_data = load_json(f"{OUT_DIR}/outputs/16_mlp_sparsity.json")

NUM_BLOCKS = 60
blocks = list(range(NUM_BLOCKS))


def get_gate_val(block, t_key, key):
    try:
        return gate_data[str(block)][t_key][key]
    except (KeyError, TypeError):
        return 0


def get_comp_delta(block, kind, key):
    try:
        return comp_data[kind][str(block)]['img_mlp_out'][key]
    except (KeyError, TypeError):
        return 0


def get_sparsity(block, stream, key):
    try:
        return sparsity_data[str(block)][stream][key]
    except (KeyError, TypeError):
        return 0


def get_entropy(block, t_key, key):
    try:
        return entropy_data[str(block)][t_key][key]
    except (KeyError, TypeError):
        return 0


# ── Main synthesis figure ──────────────────────────────────────────────────────

fig = plt.figure(figsize=(24, 28))
gs = gridspec.GridSpec(6, 2, figure=fig, hspace=0.45, wspace=0.3)

t_key = '0.5'

# ── Row 0: Phase diagram ──────────────────────────────────────────────────────
ax = fig.add_subplot(gs[0, :])  # span full width
phase_colors = {
    'Phase 1\nInput Spec': ('#FF6B6B', 0, 2),
    'Phase 2\nDual-Stream Processing': ('#4ECDC4', 2, 36),
    'Phase 3\nImg Specialization': ('#45B7D1', 36, 59),
    'Phase 4\nOutput Readout': ('#96CEB4', 59, 60),
}

for label, (color, start, end) in phase_colors.items():
    ax.axvspan(start, end, alpha=0.25, color=color)
    ax.text((start + end) / 2, 0.85, label, ha='center', va='center',
            fontsize=9, fontweight='bold', transform=ax.get_xaxis_transform())

# Overlay key metrics
img_gate_mlp = [get_gate_val(b, t_key, 'img_gate_mlp_mean') for b in blocks]
txt_gate_mlp = [get_gate_val(b, t_key, 'txt_gate_mlp_mean') for b in blocks]

ax2 = ax.twinx()
ax.plot(blocks, img_gate_mlp, 'b-', lw=2, label='Img Gate MLP', alpha=0.8)
ax.plot(blocks, txt_gate_mlp, 'r-', lw=2, label='Txt Gate MLP', alpha=0.8)
ax.set_yscale('log')
ax.set_xlabel('Block Index')
ax.set_ylabel('Gate Value (log scale)')
ax.legend(loc='upper left', fontsize=9)
ax.set_title('Model Phase Diagram: Gate Strength per Block (t=0.5)', fontsize=12, fontweight='bold')
ax.set_xlim(0, 59)
ax.grid(alpha=0.2)

# ── Row 1: LoRA rank requirements ─────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
style_rank = [get_comp_delta(b, 'style_delta', 'rank_95') for b in blocks]
stable_rank = [get_comp_delta(b, 'style_delta', 'stable_rank') for b in blocks]
ax3.fill_between(blocks, 0, style_rank, alpha=0.3, color='blue', label='rank-95% needed')
ax3.plot(blocks, stable_rank, 'darkblue', lw=2, label='stable rank')
ax3.axhline(4, color='green', lw=2, ls='--', label='r=4 (ultra-efficient)')
ax3.axhline(16, color='orange', lw=2, ls='--', label='r=16 (efficient)')
ax3.axhline(64, color='red', lw=1.5, ls='--', label='r=64 (standard)')
ax3.set_title('LoRA Rank Requirements\n(to capture 95% style variation in img MLP)', fontweight='bold')
ax3.set_xlabel('Block')
ax3.set_ylabel('Rank')
ax3.legend(fontsize=8)
ax3.axvspan(55, 59, alpha=0.1, color='red')
ax3.grid(alpha=0.25)
ax3.set_xlim(0, 59)
ax3.set_ylim(0, min(200, max(style_rank) * 1.1) if style_rank else 200)

# Row 1b: Style/Content ratio
ax4 = fig.add_subplot(gs[1, 1])
style_delta = [get_comp_delta(b, 'style_delta', 'frob_delta') for b in blocks]
content_delta = [get_comp_delta(b, 'content_delta', 'frob_delta') for b in blocks]
sc_ratio = [s / (c + 1e-6) for s, c in zip(style_delta, content_delta)]
ax4.plot(blocks, sc_ratio, 'purple', lw=2)
ax4.fill_between(blocks, 0, sc_ratio, alpha=0.2, color='purple')
ax4.axhline(0.1, color='orange', lw=1.5, ls='--', label='10% style signal')
ax4.axhline(0.25, color='green', lw=1.5, ls='--', label='25% style signal')
ax4.set_title('Style Sensitivity (Style Δ / Content Δ)\n(higher = more text-sensitive)', fontweight='bold')
ax4.set_xlabel('Block')
ax4.set_ylabel('Style / Content ratio')
ax4.legend(fontsize=8)
ax4.axvspan(55, 59, alpha=0.1, color='red')
ax4.grid(alpha=0.25)
ax4.set_xlim(0, 59)

# ── Row 2: MLP sparsity ────────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[2, 0])
img_dead = [get_sparsity(b, 'img', 'dead_frac_0.05') for b in blocks]
txt_dead = [get_sparsity(b, 'txt', 'dead_frac_0.05') for b in blocks]
ax5.plot(blocks, img_dead, 'b-', lw=2, label='img_mlp dead (5% thr)')
ax5.plot(blocks, txt_dead, 'r-', lw=2, label='txt_mlp dead (5% thr)')
ax5.fill_between(blocks, 0.8, img_dead, where=[d > 0.8 for d in img_dead],
                 alpha=0.3, color='blue', label='>80% dead (sparse)')
ax5.axhline(0.9, color='k', lw=1, ls='--', label='90% sparse threshold')
ax5.set_title('MLP Neuron Sparsity\n(fraction of neurons < 5% max activation)', fontweight='bold')
ax5.set_xlabel('Block')
ax5.set_ylabel('Dead fraction')
ax5.legend(fontsize=8)
ax5.axvspan(55, 59, alpha=0.1, color='red')
ax5.grid(alpha=0.25)
ax5.set_xlim(0, 59)
ax5.set_ylim(0, 1)

# Row 2b: Cross-prompt neuron consistency
ax6 = fig.add_subplot(gs[2, 1])
img_cv = [get_sparsity(b, 'img', 'consistency_cv') for b in blocks]
txt_cv = [get_sparsity(b, 'txt', 'consistency_cv') for b in blocks]
ax6.plot(blocks, img_cv, 'b-', lw=2, label='img_mlp CV (cross-prompt)')
ax6.plot(blocks, txt_cv, 'r-', lw=2, label='txt_mlp CV (cross-prompt)')
ax6.axhline(0.1, color='green', lw=1, ls='--', label='CV<0.1: structural (consistent)')
ax6.axhline(0.5, color='orange', lw=1, ls='--', label='CV>0.5: semantic (variable)')
ax6.set_title('Cross-Prompt Neuron Consistency\n(low=structural, high=prompt-specific)', fontweight='bold')
ax6.set_xlabel('Block')
ax6.set_ylabel('CV (cross-prompt variability)')
ax6.legend(fontsize=8)
ax6.axvspan(55, 59, alpha=0.1, color='red')
ax6.grid(alpha=0.25)
ax6.set_xlim(0, 59)

# ── Row 3: Attention entropy ───────────────────────────────────────────────────
ax7 = fig.add_subplot(gs[3, 0])
txt_entropy = [get_entropy(b, t_key, 'txt_q_entropy_norm') for b in blocks]
img_entropy = [get_entropy(b, t_key, 'img_q_entropy_norm') for b in blocks]
img2txt_frac = [get_entropy(b, t_key, 'img_attn_to_txt_frac') for b in blocks]

ax7.plot(blocks, txt_entropy, 'r-', lw=2, label='Txt-Q entropy (norm)', alpha=0.9)
ax7.plot(blocks, img_entropy, 'b-', lw=2, label='Img-Q entropy (norm)', alpha=0.9)
ax7.axhline(0.95, color='r', lw=1, ls='--', label='Near-uniform (0.95)')
ax7.set_title('Attention Entropy\n(1=uniform/dead, 0=perfectly sharp)', fontweight='bold')
ax7.set_xlabel('Block')
ax7.set_ylabel('Normalized entropy')
ax7.legend(fontsize=8)
ax7.axvspan(55, 59, alpha=0.1, color='red')
ax7.grid(alpha=0.25)
ax7.set_xlim(0, 59)
ax7.set_ylim(0, 1)

ax8 = fig.add_subplot(gs[3, 1])
ax8.plot(blocks, [f * 100 for f in img2txt_frac], 'purple', lw=2)
ax8.fill_between(blocks, 0, [f * 100 for f in img2txt_frac], alpha=0.2, color='purple')
ax8.set_title('Img→Txt Cross-Attention Fraction (%)\n(how much img attends to txt, t=0.5)', fontweight='bold')
ax8.set_xlabel('Block')
ax8.set_ylabel('% of img attention → txt')
ax8.axvspan(20, 40, alpha=0.1, color='green')
ax8.axvspan(55, 59, alpha=0.1, color='red')
ax8.grid(alpha=0.25)
ax8.set_xlim(0, 59)

# ── Row 4: LoRA design recommendation heatmap ─────────────────────────────────
ax9 = fig.add_subplot(gs[4, :])

# Compute a composite LoRA priority score for each block
# Score = style_sensitivity × (1/rank_needed) × (1/sparsity_penalty)
comp_arr = []
for b in blocks:
    style_s = sc_ratio[b] if b < len(sc_ratio) else 0
    rank_r = style_rank[b] if b < len(style_rank) and style_rank[b] > 0 else 200
    dead = img_dead[b] if b < len(img_dead) else 0
    # Score: high style sensitivity, low rank needed, NOT too sparse (sparsity = less info)
    score = style_s * 100 / max(rank_r, 1) * (1 - dead * 0.3)
    comp_arr.append(score)

comp_arr = np.array(comp_arr)
comp_arr_norm = comp_arr / (comp_arr.max() + 1e-8)

ax9.bar(blocks, comp_arr_norm, color='steelblue', alpha=0.7)

# Phase overlays
for label, (color, start, end) in phase_colors.items():
    ax9.axvspan(start, end, alpha=0.15, color=color, zorder=0)

# LoRA tier annotations
tier1 = [(57, 59), (58, 59), (59, 60)]  # blocks 57-59: ultra-efficient
tier2 = [(50, 57)]  # blocks 50-56: efficient
tier3 = [(25, 50)]  # blocks 25-49: standard

for start, end in [(57, 60)]:
    ax9.axvspan(start, end, alpha=0.4, color='gold', zorder=1)
    ax9.text((start+end)/2, 0.85, 'Tier 1\nr=4-34', ha='center', fontsize=9, fontweight='bold',
             color='darkgoldenrod')
for start, end in [(50, 57)]:
    ax9.axvspan(start, end, alpha=0.25, color='lightgreen', zorder=1)
    ax9.text((start+end)/2, 0.85, 'Tier 2\nr=16-90', ha='center', fontsize=9, fontweight='bold',
             color='darkgreen')
for start, end in [(25, 50)]:
    ax9.axvspan(start, end, alpha=0.15, color='lightyellow', zorder=1)
    ax9.text((start+end)/2, 0.85, 'Tier 3\nr=64-128', ha='center', fontsize=9, fontweight='bold',
             color='darkgoldenrod')

ax9.set_title('Composite LoRA Priority Score per Block\n'
              '(style sensitivity × efficiency × information content)',
              fontweight='bold', fontsize=11)
ax9.set_xlabel('Block Index')
ax9.set_ylabel('Priority Score (normalized)')
ax9.set_xlim(0, 59)
ax9.grid(alpha=0.25, zorder=0)

# ── Row 5: Parameter budget breakdown ─────────────────────────────────────────
ax10 = fig.add_subplot(gs[5, :])

# LoRA parameter estimates for different strategies
dim = 3072
mlp_intermediate = 12288
head_dim = 128
n_heads = 24
attn_qkv_dim = n_heads * head_dim  # 3072

strategies = {
    'Ultra-min\n(blk 57-59\nimg_mlp only)': {
        'img_mlp (blk57-58) r=34': 2 * 2 * (dim * 34 + 34 * dim),
        'img_mlp (blk59) r=4': 2 * (dim * 4 + 4 * dim),
    },
    'Style LoRA\n(blk 50-59\nimg_mlp+attn)': {
        'img_mlp (blk57-59) r=16': 3 * 2 * (dim * 16 + 16 * dim),
        'img_mlp (blk50-56) r=32': 7 * 2 * (dim * 32 + 32 * dim),
        'img_attn Q+V (blk50-59) r=8': 10 * 2 * 2 * (dim * 8 + 8 * attn_qkv_dim),
    },
    'Character LoRA\n(blk 15-50\nall components)': {
        'img_mlp (blk15-50) r=64': 35 * 2 * (dim * 64 + 64 * dim),
        'img_attn Q+V (blk15-50) r=32': 35 * 2 * 2 * (dim * 32 + 32 * attn_qkv_dim),
        'txt_mlp (blk10-30) r=32': 20 * 2 * (dim * 32 + 32 * dim),
        'txt_attn Q+V (blk10-30) r=16': 20 * 2 * 2 * (dim * 16 + 16 * attn_qkv_dim),
    },
    'Full LoRA\n(all blk r=64)': {
        'img_mlp all r=64': 60 * 2 * (dim * 64 + 64 * dim),
        'img_attn Q+V all r=32': 60 * 2 * 2 * (dim * 32 + 32 * attn_qkv_dim),
        'txt_mlp blk0-30 r=32': 30 * 2 * (dim * 32 + 32 * dim),
        'txt_attn blk0-30 r=16': 30 * 2 * 2 * (dim * 16 + 16 * attn_qkv_dim),
    },
}

strat_names = list(strategies.keys())
total_params = []
component_params = []

colors_comp = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#DDA0DD']
for strat, comps in strategies.items():
    total = sum(comps.values())
    total_params.append(total)
    component_params.append(list(comps.values()))

x = np.arange(len(strat_names))
bottoms = np.zeros(len(strat_names))

for ci in range(max(len(v) for v in component_params)):
    vals = []
    for cp in component_params:
        vals.append(cp[ci] / 1e6 if ci < len(cp) else 0)
    ax10.bar(x, vals, bottom=bottoms / 1e6,
             color=colors_comp[ci % len(colors_comp)], alpha=0.8)
    bottoms += np.array([cp[ci] if ci < len(cp) else 0 for cp in component_params])

for xi, (total, strat) in enumerate(zip(total_params, strat_names)):
    ax10.text(xi, total / 1e6 + 2, f'{total/1e6:.1f}M', ha='center', fontsize=10, fontweight='bold')

ax10.set_xticks(x)
ax10.set_xticklabels(strat_names, fontsize=9)
ax10.set_ylabel('Parameters (millions)')
ax10.set_title('LoRA Parameter Budget by Strategy\n'
               '(20B model total: 20,430M — percentages are vs full model)',
               fontweight='bold', fontsize=11)
ax10.grid(alpha=0.25, axis='y')

# Add % of model annotation
for xi, total in enumerate(total_params):
    pct = total / 20430e6 * 100
    ax10.text(xi, -12, f'{pct:.3f}%', ha='center', fontsize=9, color='gray')

fig.suptitle('LoRA Design Summary Report\nptv03-qwen-image-260202 DiT Model Analysis',
             fontsize=16, fontweight='bold', y=0.98)

path = f"{OUT_DIR}/figures/17_lora_design_summary.png"
plt.savefig(path, dpi=100, bbox_inches='tight')
plt.close()
print(f"Saved: {path}")

# Print parameter summary
print("\n" + "="*60)
print("LoRA PARAMETER BUDGET SUMMARY")
print("="*60)
for strat, comps in strategies.items():
    total = sum(comps.values()) / 1e6
    pct = total / 20430 * 100
    print(f"\n{strat.replace(chr(10), ' ')}: {total:.1f}M params ({pct:.3f}% of 20B)")
    for comp, params in comps.items():
        print(f"  {comp}: {params/1e6:.1f}M")
print("="*60)
