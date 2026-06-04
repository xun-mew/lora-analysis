"""
Experiment 13: Txt-Stream Ablation (Generation Quality)

The most important test: if the txt stream at late blocks (55-59) is truly dormant,
removing it should have minimal impact on generation quality.

Ablation modes:
  - baseline: standard generation (full model)
  - ablate_55_59: zero txt gate at blocks 55-59 (disable txt stream contribution)
  - ablate_50_59: zero txt gate at blocks 50-59
  - ablate_40_59: zero txt gate at blocks 40-59
  - ablate_30_59: zero txt gate at blocks 30-59 (control: expected degradation)
  - ablate_txt_all: zero txt gate at ALL blocks (null control: txt stream never does anything)

Method:
  Patch forward() of affected blocks to set txt_gate → 0 before applying residuals.
  This prevents any txt stream output from modifying the main hidden states,
  while still allowing txt tokens to participate in the joint attention computation.

Output: Side-by-side image grids for comparison.
"""

import sys
sys.path.insert(0, '/data/xun/github_mew/naifu')

import os
import json
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from safetensors.torch import load_file
from diffusers import QwenImagePipeline, FlowMatchEulerDiscreteScheduler
from diffusers.models import QwenImageTransformer2DModel, AutoencoderKLQwenImage

CKPT_PATH = "/data/xun/xun-checkpoint/checkpoints/ptv03-qwen-image-260202/ema.safetensors"
MODEL_PATH = "/data/models/Qwen-Image-2512"
OUT_DIR = "/data/xun/github_mew/trans_tools"
OUT_IMGS = f"{OUT_DIR}/figures/ablation"
DEVICE = "cuda"
DTYPE = torch.bfloat16

NUM_BLOCKS = 60
SEED = 42
WIDTH = 768
HEIGHT = 512
NUM_STEPS = 20

PROMPTS = [
    "A beautiful anime girl with long silver hair, wearing a blue dress, standing in a magical forest with glowing fireflies, detailed illustration style",
    "A photorealistic portrait of a young woman with red hair and freckles, soft natural lighting, bokeh background",
    "A majestic dragon flying over snow-capped mountains at sunset, epic fantasy art, highly detailed scales",
]

ABLATION_MODES = {
    'baseline':     None,           # No ablation
    'ablate_55_59': list(range(55, 60)),
    'ablate_50_59': list(range(50, 60)),
    'ablate_40_59': list(range(40, 60)),
    'ablate_30_59': list(range(30, 60)),
    'ablate_txt_all': list(range(0, 60)),
}


# ── Ablation patch ─────────────────────────────────────────────────────────────

class TxtStreamAblationPatch:
    """Context manager that patches specific blocks to disable txt stream contribution."""

    def __init__(self, transformer, ablate_blocks):
        self.transformer = transformer
        self.ablate_blocks = set(ablate_blocks) if ablate_blocks else set()
        self._original_forwards = {}

    def __enter__(self):
        for i, block in enumerate(self.transformer.transformer_blocks):
            if i in self.ablate_blocks:
                orig_forward = block.forward
                self._original_forwards[i] = orig_forward

                def make_patched(orig):
                    def patched_forward(
                        hidden_states, encoder_hidden_states,
                        encoder_hidden_states_mask, temb,
                        image_rotary_emb=None, joint_attention_kwargs=None
                    ):
                        # Run original modulation to get img params
                        img_mod_params = block.img_mod(temb)
                        txt_mod_params = block.txt_mod(temb)

                        img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)
                        txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)

                        # Img stream processes normally
                        img_normed = block.img_norm1(hidden_states)
                        img_modulated, img_gate1 = block._modulate(img_normed, img_mod1)

                        # Txt stream modulation (for joint attention computation)
                        txt_normed = block.txt_norm1(encoder_hidden_states)
                        txt_modulated, _ = block._modulate(txt_normed, txt_mod1)

                        # Joint attention
                        attn_output = block.attn(
                            hidden_states=img_modulated,
                            encoder_hidden_states=txt_modulated,
                            encoder_hidden_states_mask=encoder_hidden_states_mask,
                            image_rotary_emb=image_rotary_emb,
                            **(joint_attention_kwargs or {}),
                        )
                        img_attn_output, txt_attn_output = attn_output

                        # Img residual: normal
                        hidden_states = hidden_states + img_gate1 * img_attn_output
                        # Txt residual: ZEROED OUT (ablation)
                        encoder_hidden_states = encoder_hidden_states + 0 * txt_attn_output

                        # Img MLP: normal
                        img_normed2 = block.img_norm2(hidden_states)
                        img_modulated2, img_gate2 = block._modulate(img_normed2, img_mod2)
                        img_mlp_output = block.img_mlp(img_modulated2)
                        hidden_states = hidden_states + img_gate2 * img_mlp_output

                        # Txt MLP: ZEROED OUT (ablation)
                        txt_normed2 = block.txt_norm2(encoder_hidden_states)
                        txt_modulated2, txt_gate2 = block._modulate(txt_normed2, txt_mod2)
                        txt_mlp_output = block.txt_mlp(txt_modulated2)
                        encoder_hidden_states = encoder_hidden_states + 0 * txt_mlp_output

                        return encoder_hidden_states, hidden_states

                    return patched_forward

                block.forward = make_patched(orig_forward)
        return self

    def __exit__(self, *args):
        for i, orig_forward in self._original_forwards.items():
            self.transformer.transformer_blocks[i].forward = orig_forward
        self._original_forwards.clear()


# ── Model loading ──────────────────────────────────────────────────────────────

def load_pipeline():
    print("Loading QwenImageTransformer (20B)...")
    transformer = QwenImageTransformer2DModel.from_pretrained(
        MODEL_PATH, subfolder="transformer", torch_dtype=DTYPE
    )
    sd = load_file(CKPT_PATH)
    missing, unexpected = transformer.load_state_dict(sd, strict=False)
    print(f"  Missing: {len(missing)}, Unexpected: {len(unexpected)}")
    transformer = transformer.to(DEVICE).eval()
    mem = torch.cuda.memory_allocated() / 1e9
    print(f"  Transformer on GPU: {mem:.1f} GB")

    print("Loading QwenImagePipeline (text encoder + scheduler)...")
    pipe = QwenImagePipeline.from_pretrained(
        MODEL_PATH, transformer=transformer, torch_dtype=DTYPE,
    )
    pipe = pipe.to(DEVICE)
    mem = torch.cuda.memory_allocated() / 1e9
    print(f"  Full pipeline on GPU: {mem:.1f} GB")
    return pipe


# ── Generation ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def generate(pipe, prompt, ablate_blocks, seed=SEED):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    with TxtStreamAblationPatch(pipe.transformer, ablate_blocks):
        result = pipe(
            prompt=prompt,
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=NUM_STEPS,
            guidance_scale=3.5,
            generator=generator,
            output_type="pil",
        )
    return result.images[0]


# ── Plotting ───────────────────────────────────────────────────────────────────

def create_comparison_grid(all_images, prompt_idx, prompt):
    """Create a grid: rows=prompts, cols=ablation modes."""
    modes = list(ABLATION_MODES.keys())
    n_modes = len(modes)

    fig, axes = plt.subplots(1, n_modes, figsize=(4 * n_modes, 5))
    fig.suptitle(f'Prompt: "{prompt[:80]}..."', fontsize=9, y=1.01, wrap=True)

    for ax, mode in zip(axes, modes):
        if mode in all_images and prompt_idx < len(all_images[mode]):
            img = all_images[mode][prompt_idx]
            ax.imshow(img)
            blocks_ablated = ABLATION_MODES[mode]
            if blocks_ablated:
                title = f"{mode}\n(zeroed blk {blocks_ablated[0]}-{blocks_ablated[-1]})"
            else:
                title = "baseline\n(no ablation)"
            ax.set_title(title, fontsize=8, fontweight='bold' if mode == 'baseline' else 'normal')
        ax.axis('off')

    plt.tight_layout()
    path = f"{OUT_IMGS}/comparison_prompt{prompt_idx:02d}.png"
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def create_full_grid(all_images):
    """All prompts × all modes in one big grid."""
    modes = list(ABLATION_MODES.keys())
    n_modes = len(modes)
    n_prompts = len(PROMPTS)

    fig, axes = plt.subplots(n_prompts, n_modes, figsize=(3.5 * n_modes, 4 * n_prompts))
    if n_prompts == 1:
        axes = axes[np.newaxis, :]

    for pi, prompt in enumerate(PROMPTS):
        for mi, mode in enumerate(modes):
            ax = axes[pi, mi]
            if mode in all_images and pi < len(all_images[mode]):
                ax.imshow(all_images[mode][pi])
            if pi == 0:
                blocks_ablated = ABLATION_MODES[mode]
                if blocks_ablated:
                    title = f"{mode}\nblk {blocks_ablated[0]}-{blocks_ablated[-1]}"
                else:
                    title = "baseline"
                ax.set_title(title, fontsize=8, fontweight='bold' if mode == 'baseline' else 'normal')
            if mi == 0:
                ax.set_ylabel(f"P{pi+1}", fontsize=8)
            ax.axis('off')

    fig.suptitle('Experiment 13: Txt-Stream Ablation\n'
                 '(Does removing late txt stream affect generation?)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = f"{OUT_IMGS}/full_ablation_grid.png"
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_IMGS, exist_ok=True)
    pipe = load_pipeline()

    all_images = {mode: [] for mode in ABLATION_MODES}
    stats = []

    for pi, prompt in enumerate(PROMPTS):
        print(f"\nPrompt {pi+1}/{len(PROMPTS)}: {prompt[:60]}...")
        for mode, ablate_blocks in ABLATION_MODES.items():
            print(f"  Mode: {mode}...", end=" ", flush=True)
            img = generate(pipe, prompt, ablate_blocks, seed=SEED + pi)
            all_images[mode].append(img)

            path = f"{OUT_IMGS}/p{pi:02d}_{mode}.png"
            img.save(path)
            print(f"saved {path}")

        create_comparison_grid(all_images, pi, prompt)

    create_full_grid(all_images)

    # Compute pixel-level similarity: baseline vs each ablation
    print("\n--- Pixel similarity vs baseline ---")
    similarity_results = {}
    for mode in ABLATION_MODES:
        if mode == 'baseline':
            continue
        sims = []
        for pi in range(len(PROMPTS)):
            baseline_arr = np.array(all_images['baseline'][pi]).astype(float)
            ablated_arr  = np.array(all_images[mode][pi]).astype(float)
            # Normalized cross-correlation
            diff = np.abs(baseline_arr - ablated_arr)
            mean_diff = diff.mean()
            max_diff = diff.max()
            # PSNR
            mse = np.mean((baseline_arr - ablated_arr) ** 2)
            psnr = 10 * np.log10(255**2 / (mse + 1e-8))
            sims.append({'mean_abs_diff': mean_diff, 'max_diff': max_diff, 'psnr_db': psnr})

        avg_psnr = np.mean([s['psnr_db'] for s in sims])
        avg_diff = np.mean([s['mean_abs_diff'] for s in sims])
        similarity_results[mode] = {'avg_psnr_db': avg_psnr, 'avg_mean_abs_diff': avg_diff, 'per_prompt': sims}
        print(f"  {mode:20s}: PSNR={avg_psnr:.1f} dB, mean_diff={avg_diff:.1f}/255")

    # Save stats
    with open(f"{OUT_DIR}/outputs/13_ablation_stats.json", "w") as f:
        json.dump(similarity_results, f, indent=2)
    print(f"Saved: {OUT_DIR}/outputs/13_ablation_stats.json")

    # Similarity bar chart
    modes_to_plot = [m for m in ABLATION_MODES if m != 'baseline']
    psnrs = [similarity_results[m]['avg_psnr_db'] for m in modes_to_plot]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['green' if p > 35 else 'orange' if p > 25 else 'red' for p in psnrs]
    bars = ax.bar(modes_to_plot, psnrs, color=colors, alpha=0.8)
    ax.axhline(40, color='green', lw=1.5, linestyle='--', label='PSNR=40dB (near-identical)')
    ax.axhline(30, color='orange', lw=1.5, linestyle='--', label='PSNR=30dB (visible diff)')
    ax.axhline(20, color='red', lw=1.5, linestyle='--', label='PSNR=20dB (major diff)')
    ax.set_ylabel('PSNR vs Baseline (dB)', fontsize=12)
    ax.set_xlabel('Ablation Mode')
    ax.set_title('Txt Stream Ablation: Image Quality vs Baseline\n(Higher = more similar to baseline)',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    for bar, psnr in zip(bars, psnrs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{psnr:.1f}', ha='center', fontsize=9)
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    path = f"{OUT_IMGS}/psnr_comparison.png"
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

    print("\nExperiment 13 complete.")
    print("KEY RESULT:")
    ablate_55_59_psnr = similarity_results.get('ablate_55_59', {}).get('avg_psnr_db', 0)
    if ablate_55_59_psnr > 35:
        print(f"  ✓ ablate_55_59 PSNR={ablate_55_59_psnr:.1f}dB → CONFIRMS: txt stream blocks 55-59 are DORMANT")
    elif ablate_55_59_psnr > 25:
        print(f"  ~ ablate_55_59 PSNR={ablate_55_59_psnr:.1f}dB → PARTIAL: some txt contribution at late blocks")
    else:
        print(f"  ✗ ablate_55_59 PSNR={ablate_55_59_psnr:.1f}dB → REFUTES: txt stream is active at late blocks")


if __name__ == "__main__":
    main()
