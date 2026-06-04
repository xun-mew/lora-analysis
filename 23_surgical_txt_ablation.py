"""
Experiment 23: Surgical Txt-Stream Ablation

Experiment 13 zeroed BOTH txt_attn AND txt_mlp together. But:
  - txt_gate_mlp (block 55, t=0.5) = 16.0  ← near-zero (65× smaller than img_gate_mlp)
  - txt_gate_attn (block 55, t=0.5) = 139.9 ← NOT near-zero (2.5× smaller than img)

This separates the two components with surgical precision:

Modes (all at blocks 55-59 unless noted):
  baseline:           no modification
  skip_txt_mlp_55_59: zero ONLY txt_mlp output → 0 (gate≈0, should be ~identical)
  skip_txt_attn_55_59: zero ONLY txt_attn contribution to txt stream
  skip_txt_both_55_59: zero both (≡ exp 13 ablate_55_59, PSNR=10.76 dB for reference)
  skip_txt_mlp_all:   zero txt_mlp at ALL 60 blocks

Hypothesis:
  skip_txt_mlp_55_59  → near-identical to baseline (gate≈0)
  skip_txt_attn_55_59 → significant change (gate=140, not near zero)
  skip_txt_mlp_all    → still near-baseline (mlp gates small at late blocks everywhere)
"""

import sys
sys.path.insert(0, '/data/xun/github_mew/naifu')

import json
import math
import contextlib
import torch
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from diffusers import QwenImagePipeline

CKPT_PATH = "/data/xun/xun-checkpoint/checkpoints/ptv03-qwen-image-260202/ema.safetensors"
MODEL_PATH = "/data/models/Qwen-Image-2512"
OUT_DIR = "/data/xun/github_mew/trans_tools"
DEVICE = "cuda"
DTYPE = torch.bfloat16

PROMPTS = [
    "A beautiful anime girl with long silver hair, wearing a blue dress, standing in a magical forest",
    "A photorealistic portrait of a young woman with red hair and freckles, soft natural lighting",
]
GUIDANCE_SCALE = 3.5  # Match exp 13
NUM_STEPS = 20
SEED = 42
WIDTH = 768
HEIGHT = 512


@contextlib.contextmanager
def hook_zero_outputs(modules):
    """Zero the output of each module in the list during the context."""
    hooks = []
    for mod in modules:
        h = mod.register_forward_hook(lambda m, inp, out: torch.zeros_like(out))
        hooks.append(h)
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def get_ablation_context(transformer, mode):
    """Return the appropriate context manager for the given ablation mode."""
    blocks = transformer.transformer_blocks

    if mode == 'baseline':
        return contextlib.nullcontext()

    elif mode == 'skip_txt_mlp_55_59':
        modules = [blocks[i].txt_mlp for i in range(55, 60)]
        return hook_zero_outputs(modules)

    elif mode == 'skip_txt_attn_55_59':
        # to_add_out is the txt attn output projection — zeroing it removes txt attn residual
        modules = [blocks[i].attn.to_add_out for i in range(55, 60)]
        return hook_zero_outputs(modules)

    elif mode == 'skip_txt_both_55_59':
        modules = ([blocks[i].txt_mlp for i in range(55, 60)] +
                   [blocks[i].attn.to_add_out for i in range(55, 60)])
        return hook_zero_outputs(modules)

    elif mode == 'skip_txt_both_50_59':
        modules = ([blocks[i].txt_mlp for i in range(50, 60)] +
                   [blocks[i].attn.to_add_out for i in range(50, 60)])
        return hook_zero_outputs(modules)

    elif mode == 'skip_txt_both_45_59':
        modules = ([blocks[i].txt_mlp for i in range(45, 60)] +
                   [blocks[i].attn.to_add_out for i in range(45, 60)])
        return hook_zero_outputs(modules)

    elif mode == 'skip_txt_both_40_59':
        modules = ([blocks[i].txt_mlp for i in range(40, 60)] +
                   [blocks[i].attn.to_add_out for i in range(40, 60)])
        return hook_zero_outputs(modules)

    elif mode == 'skip_txt_mlp_all':
        modules = [blocks[i].txt_mlp for i in range(60)]
        return hook_zero_outputs(modules)

    else:
        raise ValueError(f"Unknown mode: {mode}")


def compute_psnr(img1, img2):
    arr1 = np.array(img1).astype(np.float32)
    arr2 = np.array(img2).astype(np.float32)
    mse = ((arr1 - arr2) ** 2).mean()
    if mse < 1e-10:
        return 100.0
    return 10 * math.log10(255.0 ** 2 / mse)


def run_generation(pipe, prompt, seed):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    result = pipe(
        prompt=prompt,
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=NUM_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        generator=generator,
    )
    return result.images[0]


def main():
    print("Loading pipeline with fine-tuned checkpoint...")
    from safetensors.torch import load_file
    from diffusers.models import QwenImageTransformer2DModel
    transformer = QwenImageTransformer2DModel.from_pretrained(
        MODEL_PATH, subfolder="transformer", torch_dtype=DTYPE
    )
    sd = load_file(CKPT_PATH)
    transformer.load_state_dict(sd, strict=False)
    transformer = transformer.to(DEVICE).eval()
    pipe = QwenImagePipeline.from_pretrained(MODEL_PATH, transformer=transformer, torch_dtype=DTYPE)
    pipe = pipe.to(DEVICE)

    # Quick sanity check
    blk = transformer.transformer_blocks[55]
    print(f"  txt_mlp exists: {hasattr(blk, 'txt_mlp')}")
    print(f"  attn.to_add_out exists: {hasattr(blk.attn, 'to_add_out')}")

    modes = [
        'baseline',
        'skip_txt_mlp_55_59',
        'skip_txt_attn_55_59',
        'skip_txt_both_55_59',
        'skip_txt_both_50_59',
        'skip_txt_both_45_59',
        'skip_txt_both_40_59',
        'skip_txt_mlp_all',
    ]

    all_images = {}   # {mode: [img0, img1, ...]}
    baseline_imgs = {}

    for mode in modes:
        print(f"\n--- {mode} ---")
        mode_imgs = []
        for i, prompt in enumerate(PROMPTS):
            print(f"  prompt {i+1}...", end=" ", flush=True)
            ctx = get_ablation_context(transformer, mode)
            with ctx:
                img = run_generation(pipe, prompt, seed=SEED + i)
            mode_imgs.append(img)
            print("done")
            if mode == 'baseline':
                baseline_imgs[i] = img
        all_images[mode] = mode_imgs

    # Compute PSNR vs baseline
    stats = {}
    print("\n" + "=" * 75)
    print("SURGICAL ABLATION RESULTS (vs baseline)")
    print("Reference: exp 13 skip_txt_both_55_59 = 10.76 dB (zeroing both)")
    print("=" * 75)
    for mode in modes:
        if mode == 'baseline':
            stats[mode] = {'avg_psnr': 100.0, 'avg_mean_diff': 0.0}
            continue
        psnrs, diffs = [], []
        for i, img in enumerate(all_images[mode]):
            psnrs.append(compute_psnr(img, baseline_imgs[i]))
            diffs.append(np.abs(np.array(img).astype(float) - np.array(baseline_imgs[i]).astype(float)).mean())
        avg_psnr = float(np.mean(psnrs))
        avg_diff = float(np.mean(diffs))
        stats[mode] = {'avg_psnr': avg_psnr, 'avg_mean_diff': avg_diff}

        verdict = ""
        if avg_psnr > 35:
            verdict = "← IDENTICAL (safe to remove!)"
        elif avg_psnr > 25:
            verdict = "← BARELY VISIBLE CHANGE"
        elif avg_psnr > 15:
            verdict = "← MINOR CHANGE"
        elif avg_psnr > 10:
            verdict = "← SIGNIFICANT DEGRADATION"
        else:
            verdict = "← SEVERE DEGRADATION"
        print(f"  {mode:30s}: {avg_psnr:6.2f} dB  Δ={avg_diff:5.1f}/255  {verdict}")

    print("=" * 75)

    with open(f"{OUT_DIR}/outputs/23_surgical_ablation.json", "w") as f:
        json.dump(stats, f, indent=2)

    # Save individual images per mode for easy inspection
    import os
    os.makedirs(f"{OUT_DIR}/figures/ablation23", exist_ok=True)
    for mode, images in all_images.items():
        for i, img in enumerate(images):
            img.save(f"{OUT_DIR}/figures/ablation23/{mode}_p{i:02d}.png")

    # Plot grid
    n_modes = len(modes)
    n_prompts = len(PROMPTS)
    fig, axes = plt.subplots(n_modes, n_prompts + 1, figsize=((n_prompts + 1) * 4.5, n_modes * 4.5))
    fig.suptitle('Experiment 23: Surgical Txt Ablation — Separating txt_mlp vs txt_attn\n'
                 '(blocks 55–59 unless noted)', fontsize=11, fontweight='bold')

    for row, mode in enumerate(modes):
        # Diff column (vs baseline) first
        ax_diff = axes[row, 0]
        if mode != 'baseline':
            diff_arr = np.abs(np.array(all_images[mode][0]).astype(float) -
                              np.array(baseline_imgs[0]).astype(float)).astype(np.uint8)
            ax_diff.imshow(diff_arr, cmap='hot', vmin=0, vmax=80)
            psnr_str = f"PSNR={stats[mode]['avg_psnr']:.1f}dB"
        else:
            ax_diff.imshow(np.array(all_images[mode][0]))
            psnr_str = "BASELINE"
        ax_diff.set_title(f"{mode}\n{psnr_str}", fontsize=7, fontweight='bold')
        ax_diff.axis('off')

        for col, img in enumerate(all_images[mode]):
            ax = axes[row, col + 1]
            ax.imshow(np.array(img))
            ax.set_title(f"prompt {col+1}", fontsize=6)
            ax.axis('off')

    plt.tight_layout()
    path = f"{OUT_DIR}/figures/23_surgical_ablation.png"
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")
    print("Experiment 23 complete.")


if __name__ == "__main__":
    main()
