"""
Experiment 18: Timestep-Conditioned LoRA Rank Analysis

Key question: do LoRA rank requirements shift across the denoising trajectory?
  t=0.9 (near noise): structure/composition laid out
  t=0.5 (mid-denoise): style features crystallize
  t=0.1 (near clean): fine detail, texture

We reuse the sensitivity measurement from exp 14/15 but sweep timesteps.

For each (block, timestep), we compute:
  - frob_delta(style): ||acts_txtA - acts_txtB||_F
  - stable_rank(style delta): the effective rank of the difference
  - rank_95: number of singular values capturing 95% of style variation

This tells us:
  1. Which timestep is LoRA intervention most effective?
  2. Do rank requirements differ across t? (If yes, consider t-conditional LoRA)
  3. Which blocks switch from "high rank" to "low rank" as t decreases?
"""

import sys
sys.path.insert(0, '/data/xun/github_mew/naifu')

import json
import math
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

TIMESTEPS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95]


class ActivationCapture:
    def __init__(self, transformer):
        self.transformer = transformer
        self._hooks = []
        self.data = {}  # {block: tensor [B, seq, dim]}

    def register_hooks(self):
        for i, block in enumerate(self.transformer.transformer_blocks):
            self.data[i] = None
            def make_hook(idx):
                def h(mod, inp, out):
                    # out is (img_hidden, txt_hidden) — capture img stream
                    if isinstance(out, tuple):
                        self.data[idx] = out[0].detach().float().cpu()
                    else:
                        self.data[idx] = out.detach().float().cpu()
                return h
            self._hooks.append(block.register_forward_hook(make_hook(i)))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def clear(self):
        for k in self.data:
            self.data[k] = None


def make_fake_inputs(img_seed=10, txt_seed=100, t=0.5):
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


def compute_delta_stats(data_A, data_B, num_blocks):
    results = {}
    for b in range(num_blocks):
        A = data_A[b]
        B = data_B[b]
        if A is None or B is None:
            continue
        delta = A - B  # [B, seq, dim]
        mat = delta[0]  # [seq, dim]

        frob = mat.norm().item()
        if frob < 1e-12:
            results[b] = dict(frob=0., stable_rank=0., rank_95=1, rank_99=1)
            continue

        svs = torch.linalg.svdvals(mat.float())
        sq = svs ** 2
        sq_sum = sq.sum().item()
        stable_rank = (svs.sum().item() ** 2) / sq_sum if sq_sum > 0 else 0

        energy = sq.cumsum(0) / sq_sum
        rank_95 = int((energy < 0.95).sum().item()) + 1
        rank_99 = int((energy < 0.99).sum().item()) + 1

        results[b] = dict(frob=frob, stable_rank=stable_rank, rank_95=rank_95, rank_99=rank_99)
    return results


def load_model():
    print("Loading transformer...")
    transformer = QwenImageTransformer2DModel.from_pretrained(
        MODEL_PATH, subfolder="transformer", torch_dtype=DTYPE
    )
    sd = load_file(CKPT_PATH)
    transformer.load_state_dict(sd, strict=False)
    transformer = transformer.to(DEVICE).eval()
    return transformer


def run_at_timestep(transformer, capture, t):
    capture.register_hooks()

    capture.clear()
    with torch.no_grad():
        transformer(**make_fake_inputs(img_seed=10, txt_seed=100, t=t))
    data_A = {b: (capture.data[b].clone() if capture.data[b] is not None else None)
              for b in range(NUM_BLOCKS)}

    capture.clear()
    with torch.no_grad():
        transformer(**make_fake_inputs(img_seed=10, txt_seed=200, t=t))
    data_B = {b: (capture.data[b].clone() if capture.data[b] is not None else None)
              for b in range(NUM_BLOCKS)}

    capture.remove_hooks()
    return compute_delta_stats(data_A, data_B, NUM_BLOCKS)


def plot_results(all_results):
    blocks = list(range(NUM_BLOCKS))
    ts = TIMESTEPS
    n_ts = len(ts)
    cmap = plt.cm.plasma
    colors = [cmap(i / (n_ts - 1)) for i in range(n_ts)]

    fig, axes = plt.subplots(3, 1, figsize=(14, 16))
    fig.suptitle('Experiment 18: Timestep-Conditioned LoRA Rank Requirements\n'
                 '(style variation = text prompt A vs B, same image seed)',
                 fontsize=13, fontweight='bold')

    # Row 0: Frobenius delta across timesteps
    ax = axes[0]
    for i, t in enumerate(ts):
        frobs = [all_results[t][b]['frob'] for b in blocks]
        ax.plot(blocks, frobs, color=colors[i], label=f't={t}', lw=1.8)
    ax.axvspan(45, 59, alpha=0.08, color='red')
    ax.set_ylabel('Frobenius Delta')
    ax.set_title('Style Sensitivity (||acts_A - acts_B||_F) vs Block', fontweight='bold')
    ax.legend(ncol=4, fontsize=9)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, 59)

    # Row 1: Stable rank
    ax = axes[1]
    for i, t in enumerate(ts):
        sranks = [all_results[t][b]['stable_rank'] for b in blocks]
        ax.plot(blocks, sranks, color=colors[i], label=f't={t}', lw=1.8)
    ax.axhline(4, color='green', lw=1, ls='--', label='r=4')
    ax.axhline(16, color='orange', lw=1, ls='--', label='r=16')
    ax.axhline(64, color='gray', lw=1, ls=':', label='r=64')
    ax.axvspan(45, 59, alpha=0.08, color='red')
    ax.set_ylabel('Stable Rank')
    ax.set_title('Style Delta Stable Rank — LoRA Minimum Rank', fontweight='bold')
    ax.legend(ncol=4, fontsize=9)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, 59)

    # Row 2: rank_95 heatmap
    ax = axes[2]
    data_mat = np.array([[all_results[t][b]['rank_95'] for b in blocks] for t in ts])
    im = ax.imshow(data_mat, aspect='auto', cmap='hot_r', interpolation='nearest',
                   extent=[-0.5, 59.5, len(ts) - 0.5, -0.5])
    ax.set_yticks(range(len(ts)))
    ax.set_yticklabels([f't={t}' for t in ts], fontsize=9)
    ax.set_xlabel('Block')
    ax.set_title('Rank-95% Heatmap (rank needed to capture 95% of style variation)', fontweight='bold')
    plt.colorbar(im, ax=ax, label='rank-95%')

    plt.tight_layout()
    path = f"{OUT_DIR}/figures/18_timestep_rank.png"
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

    # --- Phase diagram: for each timestep, which blocks need r>16? ---
    fig2, axes2 = plt.subplots(1, 2, figsize=(16, 6))

    ax = axes2[0]
    for i, t in enumerate(ts):
        r95s = [all_results[t][b]['rank_95'] for b in blocks]
        ax.plot(blocks, r95s, color=colors[i], label=f't={t}', lw=1.5)
    ax.axhline(4, color='green', lw=1.5, ls='--', label='r=4 threshold')
    ax.axhline(16, color='orange', lw=1.5, ls='--', label='r=16 threshold')
    ax.axhline(64, color='gray', lw=1.5, ls=':', label='r=64 threshold')
    ax.axvspan(45, 59, alpha=0.1, color='red', label='Late blocks (45-59)')
    ax.set_xlabel('Block')
    ax.set_ylabel('Rank-95%')
    ax.set_title('Rank-95% Requirements Per Block & Timestep', fontweight='bold')
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, 59)
    ax.set_ylim(0, 260)

    # Average rank across timesteps: where is rank stable, where is it variable?
    ax = axes2[1]
    r95_matrix = np.array([[all_results[t][b]['rank_95'] for b in blocks] for t in ts])
    mean_r95 = r95_matrix.mean(axis=0)
    std_r95 = r95_matrix.std(axis=0)
    ax.fill_between(blocks, mean_r95 - std_r95, mean_r95 + std_r95, alpha=0.25, color='blue', label='±1σ across t')
    ax.plot(blocks, mean_r95, color='navy', lw=2, label='Mean rank-95%')
    ax.plot(blocks, r95_matrix.min(axis=0), color='green', lw=1.5, ls='--', label='Min (best t)')
    ax.plot(blocks, r95_matrix.max(axis=0), color='red', lw=1.5, ls='--', label='Max (worst t)')
    ax.axhline(4, color='green', lw=1, ls=':', alpha=0.6)
    ax.axhline(16, color='orange', lw=1, ls=':', alpha=0.6)
    ax.axhline(64, color='gray', lw=1, ls=':', alpha=0.6)
    ax.set_xlabel('Block')
    ax.set_ylabel('Rank-95%')
    ax.set_title('Rank-95%: Mean ± Std Across Timesteps', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, 59)

    fig2.suptitle('LoRA Rank Consistency Across Denoising Trajectory', fontsize=12, fontweight='bold')
    path2 = f"{OUT_DIR}/figures/18_rank_consistency.png"
    plt.savefig(path2, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path2}")


def print_summary(all_results):
    print("\n" + "=" * 80)
    print("EXPERIMENT 18: TIMESTEP-CONDITIONED RANK SUMMARY")
    print("=" * 80)

    key_blocks = [0, 10, 20, 30, 40, 50, 55, 57, 59]
    print(f"\n{'Blk':>4}  " + "  ".join(f"t={t:.2f}:r95" for t in TIMESTEPS))
    print("-" * 100)
    for b in key_blocks:
        vals = [all_results[t][b]['rank_95'] for t in TIMESTEPS]
        mean_v = np.mean(vals)
        std_v = np.std(vals)
        print(f"  {b:3d}  " + "  ".join(f"{v:10d}" for v in vals) + f"  mean={mean_v:.0f}±{std_v:.0f}")

    print("\nTIMESTEP INSIGHT:")
    for t in TIMESTEPS:
        late_r95 = np.mean([all_results[t][b]['rank_95'] for b in range(50, 60)])
        early_r95 = np.mean([all_results[t][b]['rank_95'] for b in range(0, 30)])
        peak_frob_b = max(range(NUM_BLOCKS), key=lambda b: all_results[t][b]['frob'])
        print(f"  t={t:.2f}: late-blk mean r95={late_r95:.0f}, early-blk mean r95={early_r95:.0f}, "
              f"peak-sensitivity at block {peak_frob_b}")
    print("=" * 80 + "\n")


def main():
    transformer = load_model()
    capture = ActivationCapture(transformer)

    all_results = {}
    for t in TIMESTEPS:
        print(f"  Running t={t:.2f}...", end=" ", flush=True)
        all_results[t] = run_at_timestep(transformer, capture, t)
        late_mean = np.mean([all_results[t][b]['rank_95'] for b in range(50, 60)])
        print(f"late-blk mean rank-95%={late_mean:.1f}")

    print_summary(all_results)
    plot_results(all_results)

    # Save JSON
    save_data = {
        str(t): {
            str(b): {k: float(v) for k, v in stats.items()}
            for b, stats in block_data.items()
        }
        for t, block_data in all_results.items()
    }
    with open(f"{OUT_DIR}/outputs/18_timestep_rank.json", "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"Saved: {OUT_DIR}/outputs/18_timestep_rank.json")
    print("Experiment 18 complete.")


if __name__ == "__main__":
    main()
