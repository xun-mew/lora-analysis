"""
Experiment 24: Style vs Character Layer Attribution

The question: which blocks encode STYLE and which encode CHARACTER/CONTENT?

Method: Activation Injection (causal attribution)
=========================================================
We generate images from two prompt pairs, using the SAME initial noise seed:

  Style pair (same character, different style):
    A_style: "anime illustration style, young woman with blue hair"
    B_style: "oil painting style, young woman with blue hair"

  Character pair (same style, different character):
    A_char:  "anime illustration, young woman with blue hair"
    B_char:  "anime illustration, old bearded man"

For each target block b, we do a "split run":
  - Blocks 0..b:   generate using prompt A
  - Blocks b+1..59: switch text conditioning to prompt B

If the final image looks like B_style (oil painting), block b is a style encoding point.
If the final image looks like B_char (old man), block b is a character encoding point.

This is the causal tracing method from mechanistic interpretability,
adapted for diffusion generation.

We test 8 "split points": blocks 0, 10, 20, 30, 40, 50, 55, 59.

Pipeline note: QwenImagePipeline uses guidance_scale as a guidance EMBEDDING (not CFG).
CFG is done via true_cfg_scale with a separate uncond pass. We skip true_cfg for speed.
The transformer sees a single batch (no [neg, pos] concat).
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

SEED = 77
NUM_STEPS = 20
GUIDANCE_SCALE = 3.5  # guidance embedding (not CFG)
HEIGHT, WIDTH = 512, 768

# Style pair: same character (blue-hair woman), different style
STYLE_A = "anime illustration style, a young woman with long blue hair, white dress, standing in a forest"
STYLE_B = "oil painting style, a young woman with long blue hair, white dress, standing in a forest"

# Character pair: same style (anime), different character
CHAR_A = "anime illustration style, a young woman with long blue hair, white dress, standing in a forest"
CHAR_B = "anime illustration style, an old bearded man in a brown coat, standing in a forest"

# Split points to test
SPLIT_BLOCKS = [0, 10, 20, 30, 40, 50, 55, 59]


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


def precompute_embeddings(pipe):
    """
    Encode all prompts while text encoder is on GPU.
    Returns dict: {key: (embeds [1, seq, dim], mask [1, seq])}
    """
    print("Pre-encoding all prompts...")
    result = {}
    prompts = {
        'style_A': STYLE_A,
        'style_B': STYLE_B,
        'char_A': CHAR_A,
        'char_B': CHAR_B,
    }
    with torch.no_grad():
        for key, prompt in prompts.items():
            embeds, mask = pipe.encode_prompt(
                prompt=prompt,
                device=DEVICE,
                num_images_per_prompt=1,
            )
            result[key] = (embeds, mask)
            print(f"  {key}: shape={embeds.shape}, mask_len={mask.sum().item() if mask is not None else 'none'}")
    return result


def generate_baseline(pipe, key, embeds_dict, seed=SEED):
    """Standard generation using pre-computed embeddings."""
    embeds, mask = embeds_dict[key]
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    result = pipe(
        prompt_embeds=embeds,
        prompt_embeds_mask=mask,
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=NUM_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        generator=gen,
        true_cfg_scale=1.0,  # disable true CFG for speed
    )
    return result.images[0]


def project_embeddings(transformer, raw_embeds):
    """
    Apply the transformer's txt_norm + txt_in projection to raw text encoder output.
    Converts encoder dim (3584) -> transformer txt dim (3072).
    Blocks receive encoder_hidden_states at this projected dim.
    """
    with torch.no_grad():
        x = transformer.txt_norm(raw_embeds)
        x = transformer.txt_in(x)
    return x


def pad_to_length(embeds, mask, target_len):
    """
    Pad embeds/mask to target_len along sequence dimension.
    The rotary embeddings are computed from txt_seq_lens (from mask_A), so the injected
    B embeddings must match A's sequence length exactly.
    """
    cur_len = embeds.shape[1]
    if cur_len == target_len:
        return embeds, mask
    if cur_len > target_len:
        return embeds[:, :target_len], mask[:, :target_len] if mask is not None else None
    # Pad with zeros
    pad = torch.zeros(embeds.shape[0], target_len - cur_len, embeds.shape[2],
                      dtype=embeds.dtype, device=embeds.device)
    embeds_padded = torch.cat([embeds, pad], dim=1)
    if mask is not None:
        mask_pad = torch.zeros(mask.shape[0], target_len - cur_len,
                               dtype=mask.dtype, device=mask.device)
        mask_padded = torch.cat([mask, mask_pad], dim=1)
    else:
        mask_padded = None
    return embeds_padded, mask_padded


def generate_split(pipe, key_A, key_B, split_block, embeds_dict, seed=SEED):
    """
    Generate with A's conditioning for blocks 0..split_block,
    then switch to B's conditioning for blocks split_block+1..59.

    The transformer projects raw text embeds (3584->3072) before the block loop via
    txt_norm+txt_in. We pre-project B's embeds and inject the projected version into
    blocks > split_block via forward_pre_hook.

    B's embeddings are padded/trimmed to match A's sequence length so rotary embeddings
    (which are computed from txt_seq_lens of A's mask) remain consistent.
    """
    embeds_A, mask_A = embeds_dict[key_A]
    embeds_B, mask_B = embeds_dict[key_B]

    # Pre-project B's embeddings to the transformer's internal dim (3072)
    embeds_B_proj = project_embeddings(pipe.transformer, embeds_B)

    # Pad/trim B to match A's sequence length (rotary embs are computed from A's txt_seq_lens)
    target_len = embeds_A.shape[1]
    embeds_B_proj, mask_B_aligned = pad_to_length(embeds_B_proj, mask_B, target_len)

    generator = torch.Generator(device=DEVICE).manual_seed(seed)

    hooks = []
    for i in range(split_block + 1, 60):
        block = pipe.transformer.transformer_blocks[i]

        def make_hook(_enc, _mask):
            def pre_hook(mod, args, kwargs):
                if 'encoder_hidden_states' in kwargs:
                    kwargs['encoder_hidden_states'] = _enc
                if 'encoder_hidden_states_mask' in kwargs and _mask is not None:
                    kwargs['encoder_hidden_states_mask'] = _mask
                return args, kwargs
            return pre_hook

        h = block.register_forward_pre_hook(make_hook(embeds_B_proj, mask_B_aligned), with_kwargs=True)
        hooks.append(h)

    try:
        result = pipe(
            prompt_embeds=embeds_A,
            prompt_embeds_mask=mask_A,
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=NUM_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            generator=generator,
            true_cfg_scale=1.0,  # disable true CFG for speed
        )
    finally:
        for h in hooks:
            h.remove()

    return result.images[0]


def image_similarity(img1, img2):
    """L2 distance in pixel space (lower = more similar)."""
    a = np.array(img1).astype(float)
    b = np.array(img2).astype(float)
    return np.sqrt(((a - b) ** 2).mean())


def plot_results(style_results, char_results, baselines):
    n_splits = len(SPLIT_BLOCKS)

    fig, axes = plt.subplots(4, n_splits + 2, figsize=((n_splits + 2) * 3, 14))
    fig.suptitle('Experiment 24: Style vs Character Layer Attribution\n'
                 'Split point = where text conditioning switches from A to B',
                 fontsize=11, fontweight='bold')

    def imshow(ax, img, title, fontsize=7):
        ax.imshow(np.array(img))
        ax.set_title(title, fontsize=fontsize, fontweight='bold')
        ax.axis('off')

    imshow(axes[0, 0], baselines['style_A'], 'Style A\n(anime)', 7)
    imshow(axes[0, 1], baselines['style_B'], 'Style B\n(oil paint)', 7)
    for j, block in enumerate(SPLIT_BLOCKS):
        imshow(axes[0, j + 2], style_results[block],
               f'@blk{block}', 7)

    imshow(axes[1, 0], baselines['char_A'], 'Char A\n(woman)', 7)
    imshow(axes[1, 1], baselines['char_B'], 'Char B\n(old man)', 7)
    for j, block in enumerate(SPLIT_BLOCKS):
        imshow(axes[1, j + 2], char_results[block],
               f'@blk{block}', 7)

    for a in axes[2, :]:
        a.set_visible(False)
    ax_plot = fig.add_subplot(4, 1, 3)

    style_sim_to_B = [image_similarity(style_results[b], baselines['style_B']) for b in SPLIT_BLOCKS]
    style_sim_to_A = [image_similarity(style_results[b], baselines['style_A']) for b in SPLIT_BLOCKS]
    char_sim_to_B = [image_similarity(char_results[b], baselines['char_B']) for b in SPLIT_BLOCKS]
    char_sim_to_A = [image_similarity(char_results[b], baselines['char_A']) for b in SPLIT_BLOCKS]

    ax_plot.plot(SPLIT_BLOCKS, style_sim_to_B, 'b-o', lw=2, ms=8, label='Style split: dist→B (oil)')
    ax_plot.plot(SPLIT_BLOCKS, style_sim_to_A, 'b--s', lw=2, ms=8, label='Style split: dist→A (anime)')
    ax_plot.plot(SPLIT_BLOCKS, char_sim_to_B, 'r-o', lw=2, ms=8, label='Char split: dist→B (old man)')
    ax_plot.plot(SPLIT_BLOCKS, char_sim_to_A, 'r--s', lw=2, ms=8, label='Char split: dist→A (woman)')
    ax_plot.set_xlabel('Split block (A conditioning → B conditioning after this block)')
    ax_plot.set_ylabel('L2 pixel distance')
    ax_plot.set_title('When "dist→B" drops below "dist→A": B\'s features dominate → encoding point',
                      fontweight='bold')
    ax_plot.legend(fontsize=8)
    ax_plot.grid(alpha=0.3)

    for a in axes[3, :]:
        a.set_visible(False)

    plt.tight_layout()
    path = f"{OUT_DIR}/figures/24_style_character_attribution.png"
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

    os.makedirs(f"{OUT_DIR}/figures/ablation24", exist_ok=True)
    for b in SPLIT_BLOCKS:
        style_results[b].save(f"{OUT_DIR}/figures/ablation24/style_split_{b:02d}.png")
        char_results[b].save(f"{OUT_DIR}/figures/ablation24/char_split_{b:02d}.png")
    for name, img in baselines.items():
        img.save(f"{OUT_DIR}/figures/ablation24/baseline_{name}.png")
    print("Individual images saved to figures/ablation24/")


def main():
    print("Loading pipeline...")
    pipe = load_pipeline()

    # Step 1: Pre-encode all prompts while text encoder is on GPU
    embeds_dict = precompute_embeddings(pipe)

    # Text encoder stays on GPU but won't be called again (we pass prompt_embeds directly).
    # OOM in the original script was from calling encode_prompt() DURING generation loops.
    free_gb = torch.cuda.mem_get_info()[0] / 1e9
    print(f"  Free VRAM for generation: {free_gb:.1f} GB")

    os.makedirs(f"{OUT_DIR}/figures/ablation24", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/outputs", exist_ok=True)

    # Step 3: Generate baselines
    print("\nGenerating baselines...")
    baselines = {}
    for name in ['style_A', 'style_B', 'char_A', 'char_B']:
        print(f"  {name}...", end=" ", flush=True)
        baselines[name] = generate_baseline(pipe, name, embeds_dict)
        baselines[name].save(f"{OUT_DIR}/figures/ablation24/baseline_{name}.png")
        print("done")

    # Step 4: Style pair split experiments
    print("\nStyle pair (A=anime, B=oil): split at each block...")
    style_results = {}
    for block in SPLIT_BLOCKS:
        print(f"  split @block {block}...", end=" ", flush=True)
        style_results[block] = generate_split(pipe, 'style_A', 'style_B', block, embeds_dict)
        style_results[block].save(f"{OUT_DIR}/figures/ablation24/style_split_{block:02d}.png")
        dA = image_similarity(style_results[block], baselines['style_A'])
        dB = image_similarity(style_results[block], baselines['style_B'])
        print(f"done  (dist_A={dA:.1f}, dist_B={dB:.1f})")

    # Step 5: Character pair split experiments
    print("\nCharacter pair (A=woman, B=old man): split at each block...")
    char_results = {}
    for block in SPLIT_BLOCKS:
        print(f"  split @block {block}...", end=" ", flush=True)
        char_results[block] = generate_split(pipe, 'char_A', 'char_B', block, embeds_dict)
        char_results[block].save(f"{OUT_DIR}/figures/ablation24/char_split_{block:02d}.png")
        dA = image_similarity(char_results[block], baselines['char_A'])
        dB = image_similarity(char_results[block], baselines['char_B'])
        print(f"done  (dist_A={dA:.1f}, dist_B={dB:.1f})")

    print("\nPlotting...")
    plot_results(style_results, char_results, baselines)

    # Summary
    print("\n" + "=" * 70)
    print("STYLE vs CHARACTER LAYER ATTRIBUTION RESULTS")
    print("=" * 70)
    print(f"\n{'Block':>6} | {'Style: dist→A':>14} | {'Style: dist→B':>14} | {'Winner':>10}")
    print("-" * 58)
    for b in SPLIT_BLOCKS:
        dA = image_similarity(style_results[b], baselines['style_A'])
        dB = image_similarity(style_results[b], baselines['style_B'])
        winner = "A(anime)" if dA < dB else "B(oil)  ←"
        print(f"  {b:4d} | {dA:14.1f} | {dB:14.1f} | {winner}")

    print(f"\n{'Block':>6} | {'Char: dist→A':>14} | {'Char: dist→B':>14} | {'Winner':>10}")
    print("-" * 58)
    for b in SPLIT_BLOCKS:
        dA = image_similarity(char_results[b], baselines['char_A'])
        dB = image_similarity(char_results[b], baselines['char_B'])
        winner = "A(woman)" if dA < dB else "B(man)  ←"
        print(f"  {b:4d} | {dA:14.1f} | {dB:14.1f} | {winner}")

    print("=" * 70)
    print("\nInterpretation:")
    print("  Style: first block where winner flips A→B = style information encoded there")
    print("  Char:  first block where winner flips A→B = character information encoded there")

    # Save results json
    results_json = {
        'style': {str(b): {
            'dist_A': float(image_similarity(style_results[b], baselines['style_A'])),
            'dist_B': float(image_similarity(style_results[b], baselines['style_B'])),
        } for b in SPLIT_BLOCKS},
        'char': {str(b): {
            'dist_A': float(image_similarity(char_results[b], baselines['char_A'])),
            'dist_B': float(image_similarity(char_results[b], baselines['char_B'])),
        } for b in SPLIT_BLOCKS},
    }
    with open(f"{OUT_DIR}/outputs/24_attribution.json", "w") as f:
        json.dump(results_json, f, indent=2)
    print(f"Saved: {OUT_DIR}/outputs/24_attribution.json")
    print("Experiment 24 complete.")


if __name__ == "__main__":
    main()
