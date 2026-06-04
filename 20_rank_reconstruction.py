"""
Experiment 20: LoRA Rank Reconstruction Quality Validation

We claimed specific LoRA ranks per block. Now we validate them directly:

For each (block, component):
  1. Compute activation delta D = acts_A - acts_B (style variation)
  2. SVD: D = U Σ V^T
  3. Reconstruct at ranks r ∈ {1, 2, 4, 8, 16, 32, 64}:
     D_r = U[:,:r] @ diag(Σ[:r]) @ V[:,:r].T
  4. Error = ||D - D_r||_F / ||D||_F

This directly validates: "rank-r LoRA captures X% of style signal in block B"

We test at t=0.2 (where late blocks have maximal style encoding per exp 18)
and t=0.5 (intermediate).

Components: img_mlp_out (main LoRA target) and img_pre_attn (Q input).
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

TIMESTEPS_TO_TEST = [0.2, 0.5]
RANKS_TO_TEST = [1, 2, 4, 8, 16, 32, 64, 128]
TARGET_ERROR = 0.05  # 5% reconstruction error threshold


class ComponentCapture:
    def __init__(self, transformer):
        self.transformer = transformer
        self._hooks = []
        self.data = {}

    def register_hooks(self):
        for i, block in enumerate(self.transformer.transformer_blocks):
            self.data[i] = {}

            def make_mlp_hook(idx):
                def h(mod, inp, out):
                    self.data[idx]['img_mlp_out'] = out.detach().float().cpu()
                return h
            self._hooks.append(block.img_mlp.register_forward_hook(make_mlp_hook(i)))

            def make_norm_hook(idx):
                def h(mod, inp, out):
                    self.data[idx]['img_pre_attn'] = out.detach().float().cpu()
                return h
            self._hooks.append(block.img_norm1.register_forward_hook(make_norm_hook(i)))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def clone_state(self):
        return {b: {k: v.clone() for k, v in comp.items()} for b, comp in self.data.items()}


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


def compute_rank_quality(data_A, data_B, ranks):
    """For each block and component, compute reconstruction error at each rank.
    Computes SVD once, then slices at all requested ranks — O(N) not O(N*R).
    """
    results = {}
    for b in sorted(data_A.keys()):
        results[b] = {}
        for comp in ['img_mlp_out', 'img_pre_attn']:
            if comp not in data_A[b] or comp not in data_B[b]:
                continue
            A = data_A[b][comp]
            B = data_B[b][comp]
            if A.dim() < 3:
                continue
            delta = (A - B)[0].float()  # [seq, dim]
            frob_total = delta.norm().item()
            if frob_total < 1e-12:
                results[b][comp] = {r: (0., 1.) for r in ranks}
                continue

            # Single SVD — then slice per rank
            U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
            sq = S ** 2
            sq_sum = sq.sum().item()

            # Precompute cumulative energy from the tail: residual energy at rank r
            # ||D - D_r||^2_F = sum_{i>r} s_i^2
            # We use the reversed cumsum trick
            sq_cumfrom_end = sq.flip(0).cumsum(0).flip(0)  # sq_cumfrom_end[r] = sum_{i>=r} s_i^2

            rank_results = {}
            for r in ranks:
                r = min(r, S.shape[0])
                residual_sq = sq_cumfrom_end[r].item() if r < S.shape[0] else 0.
                err = math.sqrt(residual_sq) / frob_total
                var_captured = 1. - residual_sq / sq_sum if sq_sum > 0 else 1.
                rank_results[r] = (err, var_captured)
            results[b][comp] = rank_results
    return results


def find_min_rank(rank_results, threshold=TARGET_ERROR):
    """Find minimum rank that achieves ≤ threshold relative error."""
    for r in sorted(rank_results.keys()):
        err, _ = rank_results[r]
        if err <= threshold:
            return r
    return max(rank_results.keys())  # Couldn't achieve threshold


def load_model():
    print("Loading transformer...")
    transformer = QwenImageTransformer2DModel.from_pretrained(
        MODEL_PATH, subfolder="transformer", torch_dtype=DTYPE
    )
    sd = load_file(CKPT_PATH)
    transformer.load_state_dict(sd, strict=False)
    return transformer.to(DEVICE).eval()


def plot_results(all_results):
    blocks = list(range(NUM_BLOCKS))
    n_ts = len(TIMESTEPS_TO_TEST)
    colors = ['firebrick', 'steelblue']

    # --- Figure 1: Min rank for 5% error per block ---
    fig, axes = plt.subplots(2, n_ts, figsize=(14, 10))
    fig.suptitle('Experiment 20: LoRA Rank Reconstruction Validation\n'
                 f'(minimum rank for ≤{TARGET_ERROR*100:.0f}% relative reconstruction error)',
                 fontsize=12, fontweight='bold')

    for col, t in enumerate(TIMESTEPS_TO_TEST):
        for row, comp in enumerate(['img_mlp_out', 'img_pre_attn']):
            ax = axes[row, col]
            comp_label = 'Img MLP' if comp == 'img_mlp_out' else 'Img Pre-Attn'
            min_ranks = []
            for b in blocks:
                rr = all_results[t].get(b, {}).get(comp, {})
                if rr:
                    min_ranks.append(find_min_rank(rr, TARGET_ERROR))
                else:
                    min_ranks.append(0)

            ax.bar(blocks, min_ranks, color=colors[col], alpha=0.7)
            ax.axhline(4, color='green', lw=1.5, ls='--', label='r=4')
            ax.axhline(16, color='orange', lw=1.5, ls='--', label='r=16')
            ax.axhline(64, color='gray', lw=1.5, ls='--', label='r=64')
            ax.axvspan(45, 59, alpha=0.08, color='red')
            ax.set_title(f'{comp_label} — t={t}\nMin rank for ≤{TARGET_ERROR*100:.0f}% error',
                         fontweight='bold', fontsize=9)
            ax.set_xlabel('Block')
            ax.set_ylabel('Min rank')
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
            ax.set_xlim(0, 59)

    plt.tight_layout()
    path = f"{OUT_DIR}/figures/20_rank_validation.png"
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

    # --- Figure 2: Error curves for key blocks ---
    key_blocks = [10, 30, 50, 55, 57, 59]
    fig2, axes2 = plt.subplots(2, 3, figsize=(15, 10))
    fig2.suptitle('Reconstruction Error Curve: Key Blocks (img_mlp_out, t=0.2)',
                  fontsize=12, fontweight='bold')

    t_use = 0.2
    for ax, b in zip(axes2.flatten(), key_blocks):
        rr = all_results[t_use].get(b, {}).get('img_mlp_out', {})
        if not rr:
            continue
        rs = sorted(rr.keys())
        errs = [rr[r][0] * 100 for r in rs]  # Convert to %
        vars_cap = [rr[r][1] * 100 for r in rs]

        ax2_twin = ax.twinx()
        ax.plot(rs, errs, 'r-o', lw=2, ms=6, label='Reconstruction error (%)')
        ax2_twin.plot(rs, vars_cap, 'b--s', lw=1.5, ms=5, label='Variance captured (%)')
        ax.axhline(5, color='red', ls=':', lw=1, label='5% threshold')
        ax.axhline(1, color='darkred', ls=':', lw=1, label='1% threshold')
        ax.set_xscale('log', base=2)
        ax.set_xlabel('Rank r')
        ax.set_ylabel('Relative error (%)', color='r')
        ax2_twin.set_ylabel('Variance captured (%)', color='b')
        ax2_twin.set_ylim(0, 105)
        ax.set_title(f'Block {b} (t={t_use})', fontweight='bold')
        ax.grid(alpha=0.25)

        # Find min rank for 5% error
        min_r_5pct = find_min_rank(rr, 0.05)
        ax.axvline(min_r_5pct, color='orange', ls='--', lw=1.5, label=f'min-r={min_r_5pct}')
        ax.legend(fontsize=7)

    plt.tight_layout()
    path2 = f"{OUT_DIR}/figures/20_error_curves.png"
    plt.savefig(path2, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path2}")


def print_summary(all_results):
    print("\n" + "=" * 90)
    print("EXPERIMENT 20: RANK RECONSTRUCTION VALIDATION")
    print("=" * 90)

    for t in TIMESTEPS_TO_TEST:
        print(f"\n--- t={t} ---")
        print(f"{'Blk':>4} | {'MLP min-r@5%':>13} | {'MLP min-r@1%':>13} | "
              f"{'Attn min-r@5%':>14} | {'Attn min-r@1%':>14}")
        print("-" * 70)

        key_blocks = list(range(0, 60, 5)) + [57, 58, 59]
        for b in sorted(set(key_blocks)):
            mlp_rr = all_results[t].get(b, {}).get('img_mlp_out', {})
            attn_rr = all_results[t].get(b, {}).get('img_pre_attn', {})

            mlp_5 = find_min_rank(mlp_rr, 0.05) if mlp_rr else '-'
            mlp_1 = find_min_rank(mlp_rr, 0.01) if mlp_rr else '-'
            attn_5 = find_min_rank(attn_rr, 0.05) if attn_rr else '-'
            attn_1 = find_min_rank(attn_rr, 0.01) if attn_rr else '-'

            flag = ' ← KEY' if b >= 50 else ''
            print(f"  {b:3d} | {str(mlp_5):>13} | {str(mlp_1):>13} | "
                  f"{str(attn_5):>14} | {str(attn_1):>14}{flag}")

    print("\nVALIDATION SUMMARY:")
    t = 0.2
    late_mlp_5 = [find_min_rank(all_results[t].get(b, {}).get('img_mlp_out', {}), 0.05)
                  for b in range(50, 60)
                  if all_results[t].get(b, {}).get('img_mlp_out', {})]
    early_mlp_5 = [find_min_rank(all_results[t].get(b, {}).get('img_mlp_out', {}), 0.05)
                   for b in range(0, 30)
                   if all_results[t].get(b, {}).get('img_mlp_out', {})]
    if late_mlp_5:
        print(f"  Late blocks (50-59) img_mlp: median min-rank@5% = {np.median(late_mlp_5):.0f}")
    if early_mlp_5:
        print(f"  Early blocks (0-29) img_mlp: median min-rank@5% = {np.median(early_mlp_5):.0f}")
    print("=" * 90 + "\n")


def main():
    transformer = load_model()
    capture = ComponentCapture(transformer)
    capture.register_hooks()

    all_results = {}
    for t in TIMESTEPS_TO_TEST:
        print(f"Running t={t}...", end=" ", flush=True)

        # Clear data
        for b in capture.data:
            capture.data[b] = {}

        with torch.no_grad():
            transformer(**make_fake_inputs(img_seed=10, txt_seed=100, t=t))
        data_A = capture.clone_state()

        for b in capture.data:
            capture.data[b] = {}

        with torch.no_grad():
            transformer(**make_fake_inputs(img_seed=10, txt_seed=200, t=t))
        data_B = capture.clone_state()

        all_results[t] = compute_rank_quality(data_A, data_B, RANKS_TO_TEST)
        print("done")

    capture.remove_hooks()

    print_summary(all_results)
    plot_results(all_results)

    # Save
    save_data = {}
    for t, block_data in all_results.items():
        save_data[str(t)] = {
            str(b): {
                comp: {str(r): [float(err), float(var)] for r, (err, var) in rank_res.items()}
                for comp, rank_res in comp_data.items()
            }
            for b, comp_data in block_data.items()
        }
    with open(f"{OUT_DIR}/outputs/20_rank_reconstruction.json", "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"Saved: {OUT_DIR}/outputs/20_rank_reconstruction.json")
    print("Experiment 20 complete.")


if __name__ == "__main__":
    main()
