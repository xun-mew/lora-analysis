"""
Experiment 19: Per-Head Attention Style Sensitivity

Key question: Which attention heads drive style variation?
If only a subset of heads change across style prompts, we can target LoRA
at just those heads — potentially 2-4x more parameter-efficient.

Method:
  For each block and each head:
    1. Run prompt_A and prompt_B through model at t=0.2 (where style is fully encoded
       per exp 18, and late blocks have meaningful rank, ~50)
    2. Capture Q and V projections BEFORE flash attention (post-norm, pre-RoPE)
    3. For each head h:
       - frob_delta_Q[h] = ||Q_A[:,h,:] - Q_B[:,h,:]||_F (how much query changes)
       - frob_delta_V[h] = ||V_A[:,h,:] - V_B[:,h,:]||_F (how much value changes)
    4. Head importance score = frob_delta_Q[h] × frob_delta_V[h] (both must vary)

Output:
  - Per block: fraction of "important" heads (score > 10% of max)
  - Head cluster analysis: do certain heads consistently activate for style?
  - LoRA head budget: how many heads per block needed to capture 90% of style signal?
"""

import sys
sys.path.insert(0, '/data/xun/github_mew/naifu')

import json
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from safetensors.torch import load_file
from diffusers.models import QwenImageTransformer2DModel

CKPT_PATH = "/data/xun/xun-checkpoint/checkpoints/ptv03-qwen-image-260202/ema.safetensors"
MODEL_PATH = "/data/models/Qwen-Image-2512"
OUT_DIR = "/data/xun/github_mew/trans_tools"
DEVICE = "cuda"
DTYPE = torch.bfloat16

NUM_BLOCKS = 60
IN_CHANNELS = 64
TXT_DIM = 3584
IMG_SEQ_LEN = 256
TXT_SEQ_LEN = 64
BATCH_SIZE = 1
NUM_HEADS = 24
HEAD_DIM = 128

# exp 18: at t=0.2, late blocks have rank-95%~50 (style fully encoded)
TIMESTEP = 0.2


class HeadQVCapture:
    """Captures Q and V projections per head per block (img stream only)."""

    def __init__(self, transformer):
        self.transformer = transformer
        self._hooks = []
        self.q_data = {}   # {block: tensor [B, seq, heads, head_dim]}
        self.v_data = {}

    def register_hooks(self):
        for i, block in enumerate(self.transformer.transformer_blocks):
            self.q_data[i] = None
            self.v_data[i] = None

            # Hook the to_q projection output (img stream Q)
            def make_q_hook(idx):
                def h(mod, inp, out):
                    # out: [B, img_seq, heads*head_dim] → reshape
                    # Note: inp[0] is hidden_states
                    B, seq, dim = out.shape
                    self.q_data[idx] = out.detach().float().cpu().view(B, seq, NUM_HEADS, HEAD_DIM)
                return h
            self._hooks.append(block.attn.to_q.register_forward_hook(make_q_hook(i)))

            # Hook the to_v projection output (img stream V)
            def make_v_hook(idx):
                def h(mod, inp, out):
                    B, seq, dim = out.shape
                    self.v_data[idx] = out.detach().float().cpu().view(B, seq, NUM_HEADS, HEAD_DIM)
                return h
            self._hooks.append(block.attn.to_v.register_forward_hook(make_v_hook(i)))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def clone_state(self):
        return (
            {k: (v.clone() if v is not None else None) for k, v in self.q_data.items()},
            {k: (v.clone() if v is not None else None) for k, v in self.v_data.items()},
        )


def make_fake_inputs(img_seed=10, txt_seed=100, t=0.2):
    torch.manual_seed(img_seed)
    hidden_states = torch.randn(BATCH_SIZE, IMG_SEQ_LEN, IN_CHANNELS, dtype=DTYPE, device=DEVICE)
    torch.manual_seed(txt_seed)
    encoder_hidden_states = torch.randn(BATCH_SIZE, TXT_SEQ_LEN, TXT_DIM, dtype=DTYPE, device=DEVICE)
    mask = torch.ones(BATCH_SIZE, TXT_SEQ_LEN, dtype=torch.bool, device=DEVICE)
    timestep = torch.tensor([t], dtype=DTYPE, device=DEVICE)
    H = W = int(IMG_SEQ_LEN ** 0.5)
    return dict(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        encoder_hidden_states_mask=mask,
        timestep=timestep,
        img_shapes=[(1, H, W)],
        txt_seq_lens=[TXT_SEQ_LEN],
        return_dict=False,
    )


def compute_head_sensitivity(q_A, q_B, v_A, v_B):
    """
    Per-head sensitivity for one block.
    q: [B, seq, heads, head_dim]
    Returns: arrays of shape [num_heads]
    """
    # [seq, heads, head_dim]
    qA, qB = q_A[0], q_B[0]
    vA, vB = v_A[0], v_B[0]

    dq = qA - qB  # [seq, heads, head_dim]
    dv = vA - vB  # [seq, heads, head_dim]

    # Per-head Frobenius norm: [heads]
    dq_frob = dq.permute(1, 0, 2).reshape(NUM_HEADS, -1).norm(dim=-1)
    dv_frob = dv.permute(1, 0, 2).reshape(NUM_HEADS, -1).norm(dim=-1)

    # Importance: geometric mean of Q and V deltas
    importance = (dq_frob * dv_frob).sqrt()

    # Also: fraction of heads needed to capture 90% of style signal
    imp_sorted, _ = importance.sort(descending=True)
    imp_cumsum = imp_sorted.cumsum(0) / imp_sorted.sum()
    heads_for_90 = int((imp_cumsum < 0.90).sum().item()) + 1

    return {
        'dq_frob': dq_frob.numpy(),      # [num_heads]
        'dv_frob': dv_frob.numpy(),
        'importance': importance.numpy(),
        'heads_for_90pct': heads_for_90,
        'gini': float(compute_gini(importance.numpy())),
    }


def compute_gini(scores):
    """Gini coefficient: 0=uniform, 1=one head dominates."""
    s = np.sort(np.abs(scores))
    n = len(s)
    if s.sum() == 0:
        return 0.
    return (2 * np.dot(np.arange(1, n + 1), s) / (n * s.sum())) - (n + 1) / n


def load_model():
    print("Loading transformer...")
    transformer = QwenImageTransformer2DModel.from_pretrained(
        MODEL_PATH, subfolder="transformer", torch_dtype=DTYPE
    )
    sd = load_file(CKPT_PATH)
    transformer.load_state_dict(sd, strict=False)
    return transformer.to(DEVICE).eval()


def run_analysis(transformer):
    capture = HeadQVCapture(transformer)
    capture.register_hooks()

    with torch.no_grad():
        transformer(**make_fake_inputs(img_seed=10, txt_seed=100, t=TIMESTEP))
    q_A, v_A = capture.clone_state()

    with torch.no_grad():
        transformer(**make_fake_inputs(img_seed=10, txt_seed=200, t=TIMESTEP))
    q_B, v_B = capture.clone_state()

    capture.remove_hooks()

    results = {}
    for b in range(NUM_BLOCKS):
        if q_A[b] is None:
            continue
        results[b] = compute_head_sensitivity(q_A[b], q_B[b], v_A[b], v_B[b])
    return results


def plot_results(results):
    blocks = sorted(results.keys())
    heads_for_90 = [results[b]['heads_for_90pct'] for b in blocks]
    gini = [results[b]['gini'] for b in blocks]

    # --- Figure 1: Summary metrics ---
    fig, axes = plt.subplots(3, 1, figsize=(14, 14))
    fig.suptitle(f'Experiment 19: Per-Head Style Sensitivity (img Q+V, t={TIMESTEP})',
                 fontsize=13, fontweight='bold')

    ax = axes[0]
    ax.bar(blocks, heads_for_90, color='steelblue', alpha=0.8)
    ax.axhline(NUM_HEADS, color='gray', lw=1, ls=':', label='all 24 heads')
    ax.axhline(4, color='green', lw=1.5, ls='--', label='4 heads (17%)')
    ax.axhline(8, color='orange', lw=1.5, ls='--', label='8 heads (33%)')
    ax.axhline(12, color='red', lw=1.5, ls='--', label='12 heads (50%)')
    ax.axvspan(45, 59, alpha=0.08, color='red')
    ax.set_ylabel('Heads needed for 90% signal')
    ax.set_title('Heads Required to Capture 90% of Style Variation per Block', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, 59)
    ax.set_ylim(0, 26)

    ax = axes[1]
    ax.plot(blocks, gini, color='purple', lw=2, label='Gini coefficient')
    ax.axhline(0.5, color='red', lw=1, ls='--', label='Gini=0.5 (concentrated)')
    ax.axhline(0.2, color='green', lw=1, ls='--', label='Gini=0.2 (uniform)')
    ax.axvspan(45, 59, alpha=0.08, color='red')
    ax.set_ylabel('Gini coefficient')
    ax.set_title('Head Importance Concentration (high = few heads dominate)', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, 59)
    ax.set_ylim(0, 1)

    # Average V-delta per head across all blocks (which head index is consistently important?)
    ax = axes[2]
    importance_matrix = np.array([results[b]['importance'] for b in blocks])  # [60, 24]
    avg_importance = importance_matrix.mean(axis=0)
    ax.bar(range(NUM_HEADS), avg_importance, color='teal', alpha=0.8)
    ax.set_xlabel('Head Index')
    ax.set_ylabel('Mean style importance (across blocks)')
    ax.set_title('Per-Head Mean Style Importance (averaged across all blocks)', fontweight='bold')
    ax.grid(alpha=0.25)

    plt.tight_layout()
    path = f"{OUT_DIR}/figures/19_head_sensitivity.png"
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

    # --- Figure 2: Heatmap of per-head importance ---
    fig2, axes2 = plt.subplots(1, 2, figsize=(16, 8))

    # Normalize per-block importance
    imp_norm = importance_matrix / (importance_matrix.max(axis=1, keepdims=True) + 1e-12)

    ax = axes2[0]
    im = ax.imshow(imp_norm.T, aspect='auto', cmap='hot', interpolation='nearest',
                   extent=[-0.5, 59.5, 23.5, -0.5])
    ax.set_xlabel('Block')
    ax.set_ylabel('Head Index')
    ax.set_title('Head Importance Heatmap\n(normalized per-block, hot=important)', fontweight='bold')
    plt.colorbar(im, ax=ax, label='Normalized importance')

    # Top-N heads per block (sorted by cumulative importance)
    ax = axes2[1]
    coverage = {}
    for n in [1, 2, 4, 6, 8, 12, 16, 24]:
        cov_per_block = []
        for b in blocks:
            imp = results[b]['importance']
            total = imp.sum()
            if total < 1e-12:
                cov_per_block.append(0)
            else:
                top_n = np.sort(imp)[::-1][:n].sum() / total
                cov_per_block.append(top_n)
        coverage[n] = cov_per_block

    colors_n = plt.cm.viridis(np.linspace(0, 1, len(coverage)))
    for (n, cov), c in zip(coverage.items(), colors_n):
        ax.plot(blocks, cov, color=c, label=f'Top-{n} heads', lw=1.5)
    ax.axhline(0.9, color='red', ls='--', lw=1, label='90% coverage')
    ax.axvspan(45, 59, alpha=0.08, color='red')
    ax.set_xlabel('Block')
    ax.set_ylabel('Fraction of style signal covered')
    ax.set_title('Style Coverage by Top-N Heads per Block', fontweight='bold')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, 59)
    ax.set_ylim(0, 1.05)

    fig2.suptitle('Head-Targeted LoRA Analysis', fontsize=12, fontweight='bold')
    path2 = f"{OUT_DIR}/figures/19_head_heatmap.png"
    plt.savefig(path2, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path2}")


def print_summary(results):
    blocks = sorted(results.keys())
    print("\n" + "=" * 80)
    print(f"EXPERIMENT 19: PER-HEAD STYLE SENSITIVITY (t={TIMESTEP})")
    print("=" * 80)
    print(f"\n{'Blk':>4} | {'H@90%':>6} | {'Gini':>6} | Top-4 coverage | Top head indices")
    print("-" * 75)
    for b in blocks:
        r = results[b]
        imp = r['importance']
        total = imp.sum()
        if total < 1e-12:
            continue
        top4_coverage = np.sort(imp)[::-1][:4].sum() / total
        top_heads = np.argsort(imp)[::-1][:6]
        flag = ' ← KEY' if b in [10, 20, 30, 40, 50, 55, 59] else ''
        print(f"  {b:3d} | {r['heads_for_90pct']:6d} | {r['gini']:6.3f} | "
              f"{top4_coverage:14.1%} | {list(top_heads)}{flag}")
    print("=" * 80)
    print("\nDESIGN INSIGHT:")
    late_h90 = np.mean([results[b]['heads_for_90pct'] for b in range(50, 60)])
    early_h90 = np.mean([results[b]['heads_for_90pct'] for b in range(0, 30)])
    late_gini = np.mean([results[b]['gini'] for b in range(50, 60)])
    early_gini = np.mean([results[b]['gini'] for b in range(0, 30)])
    print(f"  Late blocks (50-59): mean heads@90% = {late_h90:.1f}, mean gini = {late_gini:.3f}")
    print(f"  Early blocks (0-29): mean heads@90% = {early_h90:.1f}, mean gini = {early_gini:.3f}")
    print(f"  → If gini > 0.4, head-targeted LoRA is worthwhile (<50% heads needed)")
    print("=" * 80 + "\n")


def main():
    transformer = load_model()
    print(f"Running head-level style sensitivity at t={TIMESTEP}...")
    results = run_analysis(transformer)
    print_summary(results)
    plot_results(results)

    save_data = {
        str(b): {
            'heads_for_90pct': int(r['heads_for_90pct']),
            'gini': float(r['gini']),
            'importance': r['importance'].tolist(),
            'dq_frob': r['dq_frob'].tolist(),
            'dv_frob': r['dv_frob'].tolist(),
        }
        for b, r in results.items()
    }
    with open(f"{OUT_DIR}/outputs/19_head_sensitivity.json", "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"Saved: {OUT_DIR}/outputs/19_head_sensitivity.json")
    print("Experiment 19 complete.")


if __name__ == "__main__":
    main()
