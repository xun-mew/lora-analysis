"""
Experiment 25: B-CAUSE Block-Factor Causal Attribution (txt-swap version)

Based on the B-CAUSE causal tracing concept, adapted for double-stream DiT:

Problem with naive activation restoration in double-stream DiT:
  Restoring only the img stream at block b leaves the txt stream corrupted.
  Subsequent blocks re-corrupt the img via txt→img cross-attention, giving score=-0.5.

Solution (txt-swap approach):
  Instead of restoring block activations, inject clean txt conditioning from split_block+1:
    - Blocks 0..split_block:  use CORRUPTED txt (factor tokens destroyed)
    - Blocks split_block+1..59: switch to CLEAN txt

  This is equivalent to asking: "at which block does the model STOP needing the corrupted
  factor tokens to produce the corrupted output?" = "where is factor F encoded?"

  If score(b) is HIGH: blocks b+1..59, receiving clean txt from block b onwards, can
  reconstruct factor F → factor F encoding happens in blocks b+1..59.

  If score(b) is LOW: even with clean txt from block b, factor F can't be recovered
  → factor F was already "locked in" by blocks 0..b via corrupted txt.

  The transition point (score goes from low to high) = where the factor is encoded.

CFG: use true_cfg_scale=4.0 with negative_prompt="". Distinguish cond/uncond pass by
seq_len (our prompt=32 tokens, empty string=5 tokens).

Factors: style, character, attribute/clothing, background, lighting
Prompt: "anime illustration style, a young woman with long silver hair wearing a
         red kimono, standing in a bamboo forest, soft golden sunset lighting"

Token positions (from tokenizer):
  style:      [0,1,2]    (anime, illustration, style)
  character:  [5,6,9,10] (young, woman, silver, hair)
  attribute:  [13,14,15] (red, kim, ono → kimono)
  background: [20,21]    (bamboo, forest)
  lighting:   [24,25,26] (golden, sunset, lighting)
"""

import sys
sys.path.insert(0, '/data/xun/github_mew/naifu')

import os
import json
import torch
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from safetensors.torch import load_file
from diffusers import QwenImagePipeline
from diffusers.models import QwenImageTransformer2DModel

CKPT_PATH = "/data/xun/xun-checkpoint/checkpoints/ptv03-qwen-image-260202/ema.safetensors"
MODEL_PATH = "/data/models/Qwen-Image-2512"
OUT_DIR = "/data/xun/github_mew/trans_tools"
DEVICE = "cuda"
DTYPE = torch.bfloat16

SEED = 42
NUM_STEPS = 20
GUIDANCE_SCALE = 3.5
TRUE_CFG_SCALE = 4.0        # proper CFG with negative prompt
HEIGHT, WIDTH = 512, 768
SIGMA = 12.0                # corruption noise magnitude

# Test split points (block at which we switch from corrupted → clean txt)
SPLIT_BLOCKS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 59]

PROMPT = (
    "anime illustration style, a young woman with long silver hair wearing a red kimono, "
    "standing in a bamboo forest, soft golden sunset lighting"
)
NEG_PROMPT = ""

# Token positions from tokenizer (verified):
# [0]=anime [1]=illustration [2]=style [3]=, [4]=a [5]=young [6]=woman [7]=with
# [8]=long [9]=silver [10]=hair [11]=wearing [12]=a [13]=red [14]=kim [15]=ono
# [16]=, [17]=standing [18]=in [19]=a [20]=bamboo [21]=forest [22]=,
# [23]=soft [24]=golden [25]=sunset [26]=lighting  + special tokens → total 32
FACTOR_TOKENS = {
    'style':      [0, 1, 2],
    'character':  [5, 6, 9, 10],
    'attribute':  [13, 14, 15],
    'background': [20, 21],
    'lighting':   [24, 25, 26],
}

FACTOR_LABELS = {
    'style':      'Style\n(anime illus)',
    'character':  'Character\n(woman+hair)',
    'attribute':  'Attribute\n(red kimono)',
    'background': 'Background\n(bamboo forest)',
    'lighting':   'Lighting\n(golden sunset)',
}

os.makedirs(f"{OUT_DIR}/outputs", exist_ok=True)
os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)
os.makedirs(f"{OUT_DIR}/figures/ablation25", exist_ok=True)


def load_pipeline():
    transformer = QwenImageTransformer2DModel.from_pretrained(
        MODEL_PATH, subfolder="transformer", torch_dtype=DTYPE
    )
    sd = load_file(CKPT_PATH)
    transformer.load_state_dict(sd, strict=False)
    transformer = transformer.to(DEVICE).eval()
    pipe = QwenImagePipeline.from_pretrained(
        MODEL_PATH, transformer=transformer, torch_dtype=DTYPE
    )
    return pipe.to(DEVICE)


def corrupt_embeddings(embeds, token_positions, sigma=SIGMA):
    """Replace specific token embeddings with scale-matched Gaussian noise."""
    corrupted = embeds.clone()
    for pos in token_positions:
        if pos < corrupted.shape[1]:
            orig_norm = corrupted[:, pos].norm(dim=-1, keepdim=True)
            noise = torch.randn_like(corrupted[:, pos])
            noise = noise / noise.norm(dim=-1, keepdim=True) * orig_norm * sigma
            corrupted[:, pos] = noise
    return corrupted


def run_pipe(pipe, embeds_cond, mask_cond, embeds_neg, mask_neg, seed=SEED):
    """Standard run with true CFG."""
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    result = pipe(
        prompt_embeds=embeds_cond,
        prompt_embeds_mask=mask_cond,
        negative_prompt_embeds=embeds_neg,
        negative_prompt_embeds_mask=mask_neg,
        height=HEIGHT, width=WIDTH,
        num_inference_steps=NUM_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        true_cfg_scale=TRUE_CFG_SCALE,
        generator=gen,
    )
    return result.images[0]


def collect_clean_txt_per_timestep(pipe, embeds_clean, mask_clean, embeds_neg, mask_neg, seed=SEED):
    """
    Run a clean inference pass and capture the txt stream (encoder_hidden_states)
    entering each transformer block at each denoising timestep's cond pass.

    In a double-stream DiT, txt is updated by every block via joint attention —
    the txt entering block i at step t is NOT the same as the raw projected input.
    We need the correct depth-matched representation for each injection point.

    Returns: (clean_image, clean_txt_per_step)
      clean_txt_per_step[step_idx][block_idx] = tensor [B, seq_len, dim]
    """
    cond_seq_len = embeds_clean.shape[1]
    step_counter = [-1]
    clean_txt_per_step = {}
    hooks = []

    for i in range(60):
        block = pipe.transformer.transformer_blocks[i]

        def make_hook(_i):
            def pre_hook(mod, args, kwargs):
                if 'encoder_hidden_states' not in kwargs:
                    return args, kwargs
                enc = kwargs['encoder_hidden_states']
                if enc.shape[1] != cond_seq_len:
                    return args, kwargs
                if _i == 0:
                    step_counter[0] += 1
                    clean_txt_per_step[step_counter[0]] = {}
                step = step_counter[0]
                if step >= 0:
                    clean_txt_per_step[step][_i] = enc.detach().clone()
                return args, kwargs
            return pre_hook

        h = block.register_forward_pre_hook(make_hook(i), with_kwargs=True)
        hooks.append(h)

    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    try:
        result = pipe(
            prompt_embeds=embeds_clean,
            prompt_embeds_mask=mask_clean,
            negative_prompt_embeds=embeds_neg,
            negative_prompt_embeds_mask=mask_neg,
            height=HEIGHT, width=WIDTH,
            num_inference_steps=NUM_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            true_cfg_scale=TRUE_CFG_SCALE,
            generator=gen,
        )
    finally:
        for h in hooks:
            h.remove()

    n_steps = len(clean_txt_per_step)
    n_blocks = len(clean_txt_per_step[0]) if n_steps > 0 else 0
    print(f"  Collected clean txt: {n_steps} timesteps × {n_blocks} blocks")
    return result.images[0], clean_txt_per_step


def run_hybrid(pipe, embeds_corr, mask_corr, embeds_neg, mask_neg,
               split_block, clean_txt_per_step, seed=SEED):
    """
    Blocks 0..split_block: corrupted txt (factor tokens destroyed)
    Blocks split_block+1..59: inject the depth-matched clean txt from the clean run.

    Each block at each timestep receives the exact txt representation that entered
    that block during the clean run — not the raw projected input — so there is no
    depth mismatch.

    Cond/uncond passes are distinguished by seq_len; only cond pass is modified.
    """
    cond_seq_len = list(list(clean_txt_per_step.values())[0].values())[0].shape[1]
    step_counter = [-1]
    hooks = []

    # Track which denoising timestep we're on via block 0 cond pass
    def step_tracker(mod, args, kwargs):
        if 'encoder_hidden_states' in kwargs:
            if kwargs['encoder_hidden_states'].shape[1] == cond_seq_len:
                step_counter[0] += 1
        return args, kwargs

    hooks.append(
        pipe.transformer.transformer_blocks[0].register_forward_pre_hook(step_tracker, with_kwargs=True)
    )

    for i in range(split_block + 1, 60):
        block = pipe.transformer.transformer_blocks[i]

        def make_inject_hook(_i):
            def pre_hook(mod, args, kwargs):
                if 'encoder_hidden_states' not in kwargs:
                    return args, kwargs
                enc = kwargs['encoder_hidden_states']
                if enc.shape[1] != cond_seq_len:
                    return args, kwargs
                step = step_counter[0]
                if step in clean_txt_per_step and _i in clean_txt_per_step[step]:
                    kwargs['encoder_hidden_states'] = clean_txt_per_step[step][_i]
                return args, kwargs
            return pre_hook

        hooks.append(block.register_forward_pre_hook(make_inject_hook(i), with_kwargs=True))

    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    try:
        result = pipe(
            prompt_embeds=embeds_corr,
            prompt_embeds_mask=mask_corr,
            negative_prompt_embeds=embeds_neg,
            negative_prompt_embeds_mask=mask_neg,
            height=HEIGHT, width=WIDTH,
            num_inference_steps=NUM_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            true_cfg_scale=TRUE_CFG_SCALE,
            generator=gen,
        )
    finally:
        for h in hooks:
            h.remove()
    return result.images[0]


def pixel_mse(img1, img2):
    a = np.array(img1).astype(np.float32)
    b = np.array(img2).astype(np.float32)
    return float(((a - b) ** 2).mean())


def recovery_score(hybrid_img, clean_img, corrupted_img):
    """
    How much of the clean image was recovered by the hybrid run?
    1.0 = fully recovered, 0.0 = no recovery (still looks corrupted)
    """
    mse_corr = pixel_mse(corrupted_img, clean_img)
    mse_hyb = pixel_mse(hybrid_img, clean_img)
    if mse_corr < 1.0:
        return 1.0
    return float(np.clip(1.0 - mse_hyb / mse_corr, 0.0, 1.0))


def plot_heatmap(scores, factor_order, split_blocks):
    n_f = len(factor_order)
    n_b = len(split_blocks)
    matrix = np.zeros((n_f, n_b))
    for fi, f in enumerate(factor_order):
        for bi, b in enumerate(split_blocks):
            matrix[fi, bi] = scores[f].get(b, 0.0)

    fig, ax = plt.subplots(figsize=(16, 5))
    im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, label='Recovery score (1=full, 0=none)')

    ax.set_xticks(range(n_b))
    ax.set_xticklabels([str(b) for b in split_blocks])
    ax.set_yticks(range(n_f))
    ax.set_yticklabels([FACTOR_LABELS[f] for f in factor_order], fontsize=9)
    ax.set_xlabel('Split block  (corrupted text → clean text after this block)', fontsize=10)
    ax.set_title(
        'Experiment 25: B-CAUSE Factor Attribution (txt-swap version)\n'
        'Score = how much factor recovers when clean txt is restored from split_block+1 onwards\n'
        'GREEN = factor encoded in LATER blocks (recovers easily);  RED = encoded in EARLY blocks',
        fontsize=10, fontweight='bold'
    )

    for fi in range(n_f):
        for bi in range(n_b):
            val = matrix[fi, bi]
            ax.text(bi, fi, f'{val:.2f}', ha='center', va='center',
                    fontsize=7, color='black' if 0.15 < val < 0.85 else 'white')

    plt.tight_layout()
    path = f"{OUT_DIR}/figures/25_bcause_heatmap.png"
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def plot_curves(scores, factor_order, split_blocks):
    """Line plot of recovery score vs split block for each factor."""
    colors = {'style': 'blue', 'character': 'red', 'attribute': 'orange',
              'background': 'green', 'lighting': 'purple'}
    fig, ax = plt.subplots(figsize=(12, 6))
    for factor in factor_order:
        vals = [scores[factor].get(b, 0.0) for b in split_blocks]
        ax.plot(split_blocks, vals, '-o', lw=2, ms=7, color=colors.get(factor, 'black'),
                label=factor)

    ax.axhline(0.5, color='gray', ls='--', lw=1, alpha=0.5, label='50% recovery')
    ax.set_xlabel('Split block (corrupted→clean switch point)', fontsize=11)
    ax.set_ylabel('Recovery score', fontsize=11)
    ax.set_title('B-CAUSE Factor Recovery Curves\n'
                 'X where score first crosses 0.5 = encoding block for that factor',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_ylim(-0.05, 1.05)

    # Annotate encoding blocks (first block where score > 0.5)
    for factor in factor_order:
        for b in split_blocks:
            if scores[factor].get(b, 0.0) > 0.5:
                ax.axvline(b, color=colors.get(factor, 'black'), alpha=0.2, ls='--')
                break

    plt.tight_layout()
    path = f"{OUT_DIR}/figures/25_bcause_curves.png"
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def plot_comparison_grid(clean_img, corrupted_imgs, hybrid_imgs_per_factor, factor_order):
    """Show clean / corrupted / hybrid-at-key-split for each factor."""
    n = len(factor_order)
    # Key splits to show: early (block 10), mid (block 30), late (block 50)
    show_splits = [10, 30, 50]
    ncols = 2 + len(show_splits)
    fig, axes = plt.subplots(n, ncols, figsize=(ncols * 2.5, n * 3.5))
    fig.suptitle('Experiment 25: Clean / Corrupted / Hybrid runs per factor', fontsize=10, fontweight='bold')

    for i, factor in enumerate(factor_order):
        axes[i, 0].imshow(np.array(clean_img))
        axes[i, 0].set_title('Clean', fontsize=7)
        axes[i, 0].axis('off')
        axes[i, 0].set_ylabel(factor, fontsize=8, rotation=90, labelpad=30)

        axes[i, 1].imshow(np.array(corrupted_imgs[factor]))
        axes[i, 1].set_title('Corrupted\n(all blocks)', fontsize=7)
        axes[i, 1].axis('off')

        for j, split_b in enumerate(show_splits):
            img = hybrid_imgs_per_factor.get((factor, split_b))
            if img is not None:
                axes[i, 2 + j].imshow(np.array(img))
            axes[i, 2 + j].set_title(f'Hybrid\n@blk{split_b}', fontsize=7)
            axes[i, 2 + j].axis('off')

    plt.tight_layout()
    path = f"{OUT_DIR}/figures/25_bcause_grid.png"
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def main():
    print("Loading pipeline...")
    pipe = load_pipeline()

    print(f"\nPrompt: {PROMPT}")
    print(f"true_cfg_scale={TRUE_CFG_SCALE}, guidance_scale={GUIDANCE_SCALE}")

    # Encode clean prompt and negative prompt
    print("\nEncoding prompts...")
    with torch.no_grad():
        embeds_clean, mask_clean = pipe.encode_prompt(PROMPT, DEVICE, 1)
        embeds_neg, mask_neg = pipe.encode_prompt(NEG_PROMPT, DEVICE, 1)
    print(f"  Clean: shape={embeds_clean.shape}  Neg: shape={embeds_neg.shape}")

    # === Step 1: Clean baseline + collect per-timestep txt activations ===
    print("\n=== Step 1: Clean run + collect txt activations ===")
    clean_img, clean_txt_per_step = collect_clean_txt_per_timestep(
        pipe, embeds_clean, mask_clean, embeds_neg, mask_neg
    )
    clean_img.save(f"{OUT_DIR}/figures/ablation25/clean.png")
    print("  Done. Saved.")

    factor_order = ['style', 'character', 'attribute', 'background', 'lighting']
    scores = {f: {} for f in factor_order}
    corrupted_imgs = {}
    hybrid_imgs_per_factor = {}  # {(factor, split_b): img}

    for factor in factor_order:
        token_positions = FACTOR_TOKENS[factor]
        print(f"\n=== Factor: {factor} (tokens {token_positions}) ===")

        embeds_corr = corrupt_embeddings(embeds_clean, token_positions, sigma=SIGMA)

        # Corrupted baseline (split_block=59 means ALL blocks see corrupted txt)
        print(f"  Corrupted baseline...", end=" ", flush=True)
        img_corr = run_pipe(pipe, embeds_corr, mask_clean, embeds_neg, mask_neg)
        corrupted_imgs[factor] = img_corr
        img_corr.save(f"{OUT_DIR}/figures/ablation25/corrupted_{factor}.png")
        base_mse = pixel_mse(img_corr, clean_img)
        print(f"done  (MSE to clean={base_mse:.1f})")

        if base_mse < 50.0:
            print(f"  NOTE: Low MSE ({base_mse:.1f}) — corruption may not be strong enough. "
                  f"Consider increasing SIGMA.")

        # Hybrid runs at each split block
        for split_b in SPLIT_BLOCKS:
            print(f"  Hybrid @blk{split_b:2d}...", end=" ", flush=True)
            img_hyb = run_hybrid(
                pipe, embeds_corr, mask_clean, embeds_neg, mask_neg,
                split_b, clean_txt_per_step
            )
            img_hyb.save(f"{OUT_DIR}/figures/ablation25/hybrid_{factor}_blk{split_b:02d}.png")

            score = recovery_score(img_hyb, clean_img, img_corr)
            scores[factor][split_b] = score
            hybrid_imgs_per_factor[(factor, split_b)] = img_hyb
            print(f"score={score:.3f}")

    # === Summary ===
    print("\n" + "=" * 80)
    print("B-CAUSE BLOCK-FACTOR ATTRIBUTION RESULTS (txt-swap)")
    print("=" * 80)
    print(f"\n{'Split→':>8}", end="")
    for b in SPLIT_BLOCKS:
        print(f"  {b:3d}", end="")
    print()
    print("-" * (8 + 5 * len(SPLIT_BLOCKS)))
    for factor in factor_order:
        print(f"{factor:10s}", end="")
        for b in SPLIT_BLOCKS:
            s = scores[factor].get(b, 0.0)
            print(f"  {s:.2f}", end="")
        print()
    print("=" * 80)

    print("\nEncoding block (first split where score > 0.5 = factor needs clean txt from here):")
    encoding_blocks = {}
    for factor in factor_order:
        encoding_b = None
        for b in SPLIT_BLOCKS:
            if scores[factor].get(b, 0.0) > 0.5:
                encoding_b = b
                break
        encoding_blocks[factor] = encoding_b
        enc_str = f"block {encoding_b}" if encoding_b is not None else "never recovered"
        print(f"  {factor:12s}: {enc_str}")

    # Check character vs style separation
    char_enc = encoding_blocks.get('character')
    style_enc = encoding_blocks.get('style')
    if char_enc is not None and style_enc is not None:
        diff = abs(char_enc - style_enc)
        if diff >= 10:
            print(f"\n→ HYPOTHESIS 1 SUPPORTED: character (blk{char_enc}) and "
                  f"style (blk{style_enc}) have distinct encoding blocks (gap={diff})")
        elif diff >= 5:
            print(f"\n→ HYPOTHESIS 1 PARTIAL: character (blk{char_enc}) and "
                  f"style (blk{style_enc}) partially separated (gap={diff})")
        else:
            print(f"\n→ HYPOTHESIS 1 MIXED: character (blk{char_enc}) and "
                  f"style (blk{style_enc}) co-located (gap={diff})")

    # === Plots ===
    print("\nPlotting...")
    plot_heatmap(scores, factor_order, SPLIT_BLOCKS)
    plot_curves(scores, factor_order, SPLIT_BLOCKS)
    plot_comparison_grid(clean_img, corrupted_imgs, hybrid_imgs_per_factor, factor_order)

    results = {
        'prompt': PROMPT,
        'factor_tokens': FACTOR_TOKENS,
        'split_blocks': SPLIT_BLOCKS,
        'sigma': SIGMA,
        'true_cfg_scale': TRUE_CFG_SCALE,
        'guidance_scale': GUIDANCE_SCALE,
        'scores': {f: {str(b): float(s) for b, s in bs.items()} for f, bs in scores.items()},
        'encoding_blocks': {f: b for f, b in encoding_blocks.items()},
    }
    with open(f"{OUT_DIR}/outputs/25_bcause.json", "w") as fp:
        json.dump(results, fp, indent=2)
    print(f"Saved: {OUT_DIR}/outputs/25_bcause.json")
    print("Experiment 25 complete.")


if __name__ == "__main__":
    main()
