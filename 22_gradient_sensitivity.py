"""
Experiment 22: Gradient-Based Parameter Sensitivity

Previous experiments measured ACTIVATION space. This measures GRADIENT space:
"Which parameters would receive the largest gradient signal if we were training on style data?"

Method:
  - Forward pass with random inputs (proxy for style image-text pairs)
  - Use a simple L2 loss on the img output (proxy for diffusion reconstruction loss)
  - Compute ||dL/dW||_F for each weight matrix
  - This is the Fisher information approximation (without expectations)

Why this matters:
  - High gradient → parameter is trainable / learns fast with LoRA
  - Low gradient → LoRA here would barely move during training
  - Gradient pattern reveals "training bottlenecks" — even if a layer is sensitive
    in forward pass, it might not receive gradient signal due to gradient flow dynamics

We test at t=0.2 and t=0.5 (identified as optimal LoRA training timesteps in exp 18).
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
N_PASSES = 4  # Average gradient over multiple random inputs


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


def load_model():
    print("Loading transformer (bfloat16)...")
    transformer = QwenImageTransformer2DModel.from_pretrained(
        MODEL_PATH, subfolder="transformer", torch_dtype=DTYPE
    )
    sd = load_file(CKPT_PATH)
    transformer.load_state_dict(sd, strict=False)
    transformer = transformer.to(DEVICE)
    # Freeze all params; we'll selectively enable grad for target params
    for p in transformer.parameters():
        p.requires_grad_(False)
    # Enable grad only for target params (img_mlp, img_attn Q/V, img_mod)
    for block in transformer.transformer_blocks:
        for p in block.img_mlp.parameters():
            p.requires_grad_(True)
        for attr in ['to_q', 'to_k', 'to_v']:
            for p in getattr(block.attn, attr).parameters():
                p.requires_grad_(True)
        for p in block.img_mod.parameters():
            p.requires_grad_(True)
        for p in block.txt_mlp.parameters():
            p.requires_grad_(True)
    return transformer


def compute_gradient_sensitivity(transformer, t, n_passes=N_PASSES):
    """
    Compute per-block parameter gradient norms.
    Uses L2 loss on img output as proxy for diffusion training loss.
    """
    transformer.eval()

    # Zero all gradients first
    transformer.zero_grad()

    # Accumulate gradients over n_passes random inputs
    for pass_idx in range(n_passes):
        inp = make_fake_inputs(img_seed=10 + pass_idx * 7, txt_seed=100 + pass_idx * 13, t=t)

        # Enable gradient computation
        output = transformer(**inp)
        # output is a tuple; index 0 is img latents
        img_out = output[0]  # [B, seq, dim]

        # Simple L2 loss on img output (proxy for diffusion reconstruction)
        # Use random target to simulate style direction gradient
        torch.manual_seed(999 + pass_idx)
        target = torch.randn_like(img_out) * 0.1  # small perturbation
        loss = ((img_out - target) ** 2).mean()

        loss.backward()

    # Collect gradient norms per block
    results = {}
    for b, block in enumerate(transformer.transformer_blocks):
        block_results = {}

        # img_mlp weights
        mlp_grad_frob = 0.
        mlp_params = 0
        for name, param in block.img_mlp.named_parameters():
            if param.grad is not None:
                mlp_grad_frob += param.grad.norm().item() ** 2
                mlp_params += param.numel()
        block_results['img_mlp_grad_frob'] = math.sqrt(mlp_grad_frob)
        block_results['img_mlp_params'] = mlp_params

        # img attention Q,K,V,O weights
        attn_grad_frob = 0.
        attn_params = 0
        for attr in ['to_q', 'to_k', 'to_v', 'to_out']:
            mod = getattr(block.attn, attr, None)
            if mod is None:
                continue
            for name, param in mod.named_parameters():
                if param.grad is not None:
                    attn_grad_frob += param.grad.norm().item() ** 2
                    attn_params += param.numel()
        block_results['img_attn_grad_frob'] = math.sqrt(attn_grad_frob)
        block_results['img_attn_params'] = attn_params

        # txt_mlp weights
        txt_mlp_grad = 0.
        for name, param in block.txt_mlp.named_parameters():
            if param.grad is not None:
                txt_mlp_grad += param.grad.norm().item() ** 2
        block_results['txt_mlp_grad_frob'] = math.sqrt(txt_mlp_grad)

        # img_mod (AdaLN) weights — the conditioning pathway
        mod_grad = 0.
        for name, param in block.img_mod.named_parameters():
            if param.grad is not None:
                mod_grad += param.grad.norm().item() ** 2
        block_results['img_mod_grad_frob'] = math.sqrt(mod_grad)

        # Grad norm per parameter (normalized sensitivity)
        block_results['img_mlp_grad_per_param'] = (
            block_results['img_mlp_grad_frob'] / max(mlp_params, 1)
        )

        results[b] = block_results

    transformer.zero_grad()
    return results


def plot_results(all_results):
    blocks = list(range(NUM_BLOCKS))
    ts = TIMESTEPS_TO_TEST
    colors = ['firebrick', 'steelblue']

    fig, axes = plt.subplots(3, 1, figsize=(14, 14))
    fig.suptitle('Experiment 22: Gradient Sensitivity per Block\n'
                 '(L2 loss on img output, n=4 random inputs)',
                 fontsize=13, fontweight='bold')

    for row, component in enumerate(['img_mlp_grad_frob', 'img_attn_grad_frob', 'img_mlp_grad_per_param']):
        ax = axes[row]
        comp_label = {
            'img_mlp_grad_frob': 'img_mlp grad norm (total)',
            'img_attn_grad_frob': 'img_attn grad norm (total)',
            'img_mlp_grad_per_param': 'img_mlp grad / param (normalized)',
        }[component]

        for i, t in enumerate(ts):
            vals = [all_results[t][b].get(component, 0) for b in blocks]
            ax.plot(blocks, vals, color=colors[i], lw=2, label=f't={t}')

        ax.axvspan(45, 59, alpha=0.08, color='red')
        ax.set_title(f'{comp_label}', fontweight='bold')
        ax.set_ylabel('Gradient Frobenius norm')
        ax.set_xlabel('Block')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)
        ax.set_xlim(0, 59)

    plt.tight_layout()
    path = f"{OUT_DIR}/figures/22_gradient_sensitivity.png"
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

    # Comparison: gradient vs activation sensitivity
    fig2, axes2 = plt.subplots(1, 2, figsize=(16, 6))
    t_use = 0.5

    # Load activation sensitivity from exp 15
    import os
    comp_path = f"{OUT_DIR}/outputs/15_component_sensitivity.json"
    act_sens = {}
    if os.path.exists(comp_path):
        with open(comp_path) as f:
            data = json.load(f)
        for b in blocks:
            sd = data.get('style_delta', {}).get(str(b), {}).get('img_mlp_out', {})
            act_sens[b] = sd.get('frob_delta', 0)

    ax = axes2[0]
    ax2 = ax.twinx()
    grad_vals = [all_results[t_use][b].get('img_mlp_grad_frob', 0) for b in blocks]
    act_vals = [act_sens.get(b, 0) for b in blocks]
    g_max = max(grad_vals) if max(grad_vals) > 0 else 1
    a_max = max(act_vals) if max(act_vals) > 0 else 1

    ax.plot(blocks, [g / g_max for g in grad_vals], color='red', lw=2, label='Gradient (norm)')
    ax2.plot(blocks, [a / a_max for a in act_vals], color='blue', lw=2, ls='--', label='Activation delta (norm)')
    ax.set_ylabel('Gradient (red)', color='red')
    ax2.set_ylabel('Activation delta (blue)', color='blue')
    ax.set_title(f'Gradient vs Activation Sensitivity (t={t_use})\nimg_mlp component', fontweight='bold')
    ax.legend(loc='upper left', fontsize=8)
    ax2.legend(loc='upper right', fontsize=8)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, 59)

    # Gradient × activation = combined LoRA priority score
    ax = axes2[1]
    combined = [grad_vals[b] * act_vals[b] for b in blocks]
    c_max = max(combined) if max(combined) > 0 else 1
    ax.bar(blocks, [c / c_max for c in combined], color='purple', alpha=0.7)
    ax.axvspan(45, 59, alpha=0.08, color='red')
    ax.set_title('Combined LoRA Priority Score\n(Gradient × Activation Sensitivity)', fontweight='bold')
    ax.set_ylabel('Priority score (normalized)')
    ax.set_xlabel('Block')
    ax.grid(alpha=0.25)
    ax.set_xlim(0, 59)

    fig2.suptitle('Experiment 22: Gradient-Activation Combined Priority', fontsize=12, fontweight='bold')
    path2 = f"{OUT_DIR}/figures/22_combined_priority.png"
    plt.savefig(path2, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path2}")


def print_summary(all_results):
    print("\n" + "=" * 80)
    print("EXPERIMENT 22: GRADIENT SENSITIVITY SUMMARY")
    print("=" * 80)
    for t in TIMESTEPS_TO_TEST:
        print(f"\n--- t={t} ---")
        print(f"{'Blk':>4} | {'img_mlp grad':>14} | {'img_attn grad':>14} | {'txt_mlp grad':>13} | {'img_mod grad':>13}")
        print("-" * 70)
        for b in list(range(0, 60, 5)) + [57, 59]:
            r = all_results[t][b]
            flag = ' ←' if b >= 50 else ''
            print(f"  {b:3d} | {r.get('img_mlp_grad_frob', 0):14.1e} | "
                  f"{r.get('img_attn_grad_frob', 0):14.1e} | "
                  f"{r.get('txt_mlp_grad_frob', 0):13.1e} | "
                  f"{r.get('img_mod_grad_frob', 0):13.1e}{flag}")
    print("=" * 80 + "\n")


def main():
    transformer = load_model()

    all_results = {}
    for t in TIMESTEPS_TO_TEST:
        print(f"Computing gradients at t={t}...", end=" ", flush=True)
        with torch.enable_grad():
            all_results[t] = compute_gradient_sensitivity(transformer, t)
        print("done")

    print_summary(all_results)
    plot_results(all_results)

    save_data = {
        str(t): {str(b): {k: float(v) for k, v in stats.items()} for b, stats in results.items()}
        for t, results in all_results.items()
    }
    with open(f"{OUT_DIR}/outputs/22_gradient_sensitivity.json", "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"Saved: {OUT_DIR}/outputs/22_gradient_sensitivity.json")
    print("Experiment 22 complete.")


if __name__ == "__main__":
    main()
