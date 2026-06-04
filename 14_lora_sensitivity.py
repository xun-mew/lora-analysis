"""
Experiment 14: LoRA Sensitivity Analysis — For LoRA Design

Key questions for LoRA design:
  Q1. Which layers show the largest activation DIFFERENCE when style/content changes?
      → Target LoRA here (high delta = high leverage)
  Q2. What's the effective rank of the activation difference matrix?
      → Sets the minimum LoRA rank needed to capture that change
  Q3. Which components (Q/K/V/O/MLP_up/MLP_down/mod) are most "sensitive"?
  Q4. Does gradient sensitivity differ from activation sensitivity?

Methods:
  A. Cross-prompt activation delta: same image noise, different prompts
     delta_h[block] = ||h_prompt1 - h_prompt2||_F
  B. Cross-style activation delta: different style descriptors
  C. Effective rank of the delta matrix: how many LoRA dimensions are needed
  D. MLP neuron activation fraction: sparsity → determines if NTK-sparse adapters work

Also:
  E. Attention head importance: ablate each head and measure activation change
     → identifies which heads carry style vs content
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
IMG_SEQ_LEN = 256   # 16×16 patches
TXT_SEQ_LEN = 64
BATCH_SIZE = 1

# Multiple "prompts" simulated as different random text embeddings (different seeds)
# Simulates: same image noise, different text conditioning
STYLE_SEEDS = {
    'style_A': 100,
    'style_B': 200,
    'style_C': 300,
    'content_X': 400,
    'content_Y': 500,
}
IMG_SEEDS = {
    'img_1': 10,
    'img_2': 20,
}

TIMESTEPS = [1.0, 0.5, 0.1]


# ── Activation capture ─────────────────────────────────────────────────────────

class ActivationCapture:
    def __init__(self, model):
        self.model = model
        self._hooks = []
        self.block_outputs = {}  # {block_idx: (txt_hidden, img_hidden)}

    def register_hooks(self):
        for i, block in enumerate(self.model.transformer_blocks):
            def make_hook(idx):
                def hook(module, args, kwargs, outputs):
                    txt_h, img_h = outputs
                    self.block_outputs[idx] = (
                        txt_h.detach().float().cpu(),
                        img_h.detach().float().cpu(),
                    )
                return hook
            h = block.register_forward_hook(make_hook(i), with_kwargs=True)
            self._hooks.append(h)

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def clear(self):
        self.block_outputs.clear()


def make_fake_inputs(img_seed=10, txt_seed=100, t=0.5):
    torch.manual_seed(img_seed)
    hidden_states = torch.randn(BATCH_SIZE, IMG_SEQ_LEN, IN_CHANNELS, dtype=DTYPE, device=DEVICE)
    torch.manual_seed(txt_seed)
    encoder_hidden_states = torch.randn(BATCH_SIZE, TXT_SEQ_LEN, TXT_DIM, dtype=DTYPE, device=DEVICE)
    encoder_hidden_states_mask = torch.ones(BATCH_SIZE, TXT_SEQ_LEN, dtype=torch.bool, device=DEVICE)
    timestep = torch.tensor([t], dtype=DTYPE, device=DEVICE)
    H = W = int(IMG_SEQ_LEN ** 0.5)
    return dict(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        encoder_hidden_states_mask=encoder_hidden_states_mask,
        timestep=timestep,
        img_shapes=[(1, H, W)],
        txt_seq_lens=[TXT_SEQ_LEN],
        return_dict=False,
    )


def get_activations(transformer, capture, img_seed, txt_seed, t):
    capture.clear()
    inputs = make_fake_inputs(img_seed, txt_seed, t)
    with torch.no_grad():
        transformer(**inputs)
    return {b: (txt.clone(), img.clone()) for b, (txt, img) in capture.block_outputs.items()}


def activation_delta_stats(acts_A, acts_B):
    """
    Compute per-block delta stats between two activation sets.
    Returns: dict of block → {img_delta_norm, txt_delta_norm, img_delta_rank, ...}
    """
    stats = {}
    for b in sorted(acts_A.keys()):
        txt_A, img_A = acts_A[b]
        txt_B, img_B = acts_B[b]

        img_delta = img_A - img_B  # [B, N_img, dim]
        txt_delta = txt_A - txt_B  # [B, N_txt, dim]

        # L2 norm of delta (Frobenius)
        img_delta_frob = img_delta.norm(dim=-1).mean().item()
        txt_delta_frob = txt_delta.norm(dim=-1).mean().item()

        # Effective rank of delta matrix (img): [N_img, dim]
        img_delta_mat = img_delta[0]  # [256, 3072]
        svs = torch.linalg.svdvals(img_delta_mat.float())
        stable_rank = (svs.sum() ** 2 / (svs ** 2).sum()).item() if svs.sum() > 0 else 0
        # rank-95% (how many SVs cover 95% of energy)
        sv_energy = (svs ** 2).cumsum(0) / (svs ** 2).sum()
        rank_95 = (sv_energy < 0.95).sum().item() + 1
        rank_99 = (sv_energy < 0.99).sum().item() + 1

        stats[b] = {
            'img_delta_frob': img_delta_frob,
            'txt_delta_frob': txt_delta_frob,
            'img_stable_rank': stable_rank,
            'img_rank_95': rank_95,
            'img_rank_99': rank_99,
            # Cosine similarity between A and B activations
            'img_cosine': torch.nn.functional.cosine_similarity(
                img_A[0].flatten(), img_B[0].flatten(), dim=0).item(),
            'txt_cosine': torch.nn.functional.cosine_similarity(
                txt_A[0].flatten(), txt_B[0].flatten(), dim=0).item(),
        }
    return stats


def mlp_neuron_activation_fraction(transformer, capture, img_seed, txt_seed, t, threshold=0.01):
    """
    Measure what fraction of MLP neurons are "active" (|activation| > threshold × max).
    Uses hooks on the MLP intermediate activations.
    Tells us about neuron sparsity → impacts LoRA target selection.
    """
    mlp_stats = {}
    mlp_hooks = []

    for i, block in enumerate(transformer.transformer_blocks):
        # Hook the img_mlp's gelu output (intermediate activation)
        def make_mlp_hook(idx):
            def hook(module, inp, out):
                # out: [B, seq, 4*dim] (intermediate before down projection)
                act = out.float().abs()
                max_val = act.max()
                frac_active = (act > threshold * max_val).float().mean().item()
                top1_frac = (act.amax(dim=-1, keepdim=True) == act).float().mean().item()
                if idx not in mlp_stats:
                    mlp_stats[idx] = {}
                mlp_stats[idx]['img_mlp_active_frac'] = frac_active
                mlp_stats[idx]['img_mlp_top1_frac'] = top1_frac
            return hook

        # Hook on the activation function inside the FeedForward
        # FeedForward structure: Linear → GELU → (element-wise multiply if gated) → Linear
        # We hook the intermediate Linear output
        if hasattr(block.img_mlp, 'net') and len(block.img_mlp.net) > 0:
            h = block.img_mlp.net[0].register_forward_hook(make_mlp_hook(i))
            mlp_hooks.append(h)

    capture.register_hooks()
    inputs = make_fake_inputs(img_seed, txt_seed, t)
    with torch.no_grad():
        transformer(**inputs)
    capture.remove_hooks()
    for h in mlp_hooks:
        h.remove()

    return mlp_stats


def load_model():
    print("Loading transformer...")
    transformer = QwenImageTransformer2DModel.from_pretrained(
        MODEL_PATH, subfolder="transformer", torch_dtype=DTYPE
    )
    sd = load_file(CKPT_PATH)
    missing, unexpected = transformer.load_state_dict(sd, strict=False)
    print(f"  Missing: {len(missing)}, Unexpected: {len(unexpected)}")
    transformer = transformer.to(DEVICE).eval()
    print(f"  Memory: {torch.cuda.memory_allocated()/1e9:.1f} GB")
    return transformer


def run_cross_prompt_delta(transformer, capture):
    """Run cross-prompt sensitivity analysis."""
    blocks = list(range(NUM_BLOCKS))
    all_delta_stats = {}

    for t in TIMESTEPS:
        print(f"\n  Timestep t={t}:")
        # Cross-style: same image, different text (txt_seed varies)
        acts_A = get_activations(transformer, capture, img_seed=10, txt_seed=100, t=t)
        acts_B = get_activations(transformer, capture, img_seed=10, txt_seed=200, t=t)
        delta_style = activation_delta_stats(acts_A, acts_B)

        # Cross-image: same text, different image noise
        acts_C = get_activations(transformer, capture, img_seed=10, txt_seed=100, t=t)
        acts_D = get_activations(transformer, capture, img_seed=20, txt_seed=100, t=t)
        delta_content = activation_delta_stats(acts_C, acts_D)

        all_delta_stats[t] = {
            'style_delta': delta_style,
            'content_delta': delta_content,
        }
        print(f"    Style delta (block 30): img={delta_style.get(30, {}).get('img_delta_frob', 0):.1f}, "
              f"stable_rank={delta_style.get(30, {}).get('img_stable_rank', 0):.1f}")
        print(f"    Content delta (block 30): img={delta_content.get(30, {}).get('img_delta_frob', 0):.1f}, "
              f"stable_rank={delta_content.get(30, {}).get('img_stable_rank', 0):.1f}")

    return all_delta_stats


def plot_delta_analysis(all_delta_stats):
    blocks = list(range(NUM_BLOCKS))
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle('Experiment 14: LoRA Sensitivity — Cross-Prompt Activation Delta\n'
                 '(ptv03-qwen-image-260202)', fontsize=13, fontweight='bold')

    colors = {'t1.0': 'blue', 't0.5': 'green', 't0.1': 'orange'}

    for row_idx, t in enumerate(TIMESTEPS):
        data = all_delta_stats[t]
        style = data['style_delta']
        content = data['content_delta']
        color_key = f't{t}'
        color = list(colors.values())[row_idx]
        label = f't={t}'

        # 1. Img activation delta (style vs content)
        ax = axes[row_idx, 0]
        img_style_deltas = [style[b]['img_delta_frob'] for b in blocks if b in style]
        img_content_deltas = [content[b]['img_delta_frob'] for b in blocks if b in content]
        ax.plot(blocks[:len(img_style_deltas)], img_style_deltas, color='red', label='style Δ', lw=1.5)
        ax.plot(blocks[:len(img_content_deltas)], img_content_deltas, color='blue', label='content Δ', lw=1.5)
        ax.set_title(f't={t}: Img Activation Delta (Frobenius)', fontsize=9, fontweight='bold')
        ax.set_xlabel('Block')
        ax.axvspan(55, 59, alpha=0.1, color='red')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

        # 2. Stable rank of style delta
        ax = axes[row_idx, 1]
        style_ranks = [style[b]['img_stable_rank'] for b in blocks if b in style]
        content_ranks = [content[b]['img_stable_rank'] for b in blocks if b in content]
        ax.plot(blocks[:len(style_ranks)], style_ranks, color='red', label='style δ rank', lw=1.5)
        ax.plot(blocks[:len(content_ranks)], content_ranks, color='blue', label='content δ rank', lw=1.5)
        ax.set_title(f't={t}: LoRA Rank Needed (Stable Rank of Δ)', fontsize=9, fontweight='bold')
        ax.set_xlabel('Block')
        ax.axvspan(55, 59, alpha=0.1, color='red')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

        # 3. Rank-99% (hard rank needed)
        ax = axes[row_idx, 2]
        style_r99 = [style[b]['img_rank_99'] for b in blocks if b in style]
        content_r99 = [content[b]['img_rank_99'] for b in blocks if b in content]
        ax.plot(blocks[:len(style_r99)], style_r99, color='red', label='style rank-99%', lw=1.5)
        ax.plot(blocks[:len(content_r99)], content_r99, color='blue', label='content rank-99%', lw=1.5)
        ax.set_title(f't={t}: Rank-99% of Activation Delta', fontsize=9, fontweight='bold')
        ax.set_xlabel('Block')
        ax.axvspan(55, 59, alpha=0.1, color='red')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    plt.tight_layout()
    path = f"{OUT_DIR}/figures/14_lora_sensitivity.png"
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

    # Style vs content delta ratio (which blocks are "style-sensitive" vs "content-sensitive")
    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5))
    for col_idx, t in enumerate(TIMESTEPS):
        data = all_delta_stats[t]
        style = data['style_delta']
        content = data['content_delta']
        ax = axes2[col_idx]

        style_deltas = np.array([style[b]['img_delta_frob'] for b in blocks if b in style])
        content_deltas = np.array([content[b]['img_delta_frob'] for b in blocks if b in content])
        ratio = style_deltas / (content_deltas + 1e-8)

        ax.plot(blocks[:len(ratio)], ratio, color='purple', lw=2)
        ax.axhline(1.0, color='k', lw=1, linestyle='--', label='ratio=1 (equal sensitivity)')
        ax.fill_between(blocks[:len(ratio)], 1, ratio,
                        where=(ratio > 1), alpha=0.2, color='red', label='style > content')
        ax.fill_between(blocks[:len(ratio)], 1, ratio,
                        where=(ratio < 1), alpha=0.2, color='blue', label='content > style')
        ax.axvspan(55, 59, alpha=0.1, color='red')
        ax.set_xlabel('Block')
        ax.set_ylabel('Style Δ / Content Δ (img stream)')
        ax.set_title(f't={t}: Style vs Content Sensitivity Ratio', fontweight='bold', fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig2.suptitle('Style vs Content Sensitivity per Block\n'
                  '(>1: block is style-sensitive, <1: content-sensitive)', fontsize=12, fontweight='bold')
    path2 = f"{OUT_DIR}/figures/14_style_vs_content.png"
    plt.savefig(path2, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path2}")


def summarize_lora_targets(all_delta_stats):
    blocks = list(range(NUM_BLOCKS))
    t_mid = 0.5
    data = all_delta_stats[t_mid]
    style = data['style_delta']
    content = data['content_delta']

    style_deltas = np.array([style[b]['img_delta_frob'] for b in blocks if b in style])
    content_deltas = np.array([content[b]['img_delta_frob'] for b in blocks if b in content])
    style_ranks = np.array([style[b]['img_stable_rank'] for b in blocks if b in style])
    rank_99s = np.array([style[b]['img_rank_99'] for b in blocks if b in style])

    print("\n" + "="*70)
    print("EXPERIMENT 14: LoRA SENSITIVITY SUMMARY (t=0.5)")
    print("="*70)
    print(f"\n{'Block':>6} | {'StyleDelta':>10} | {'ContentDelta':>12} | {'Ratio':>7} | {'StableRank':>10} | {'Rank-99%':>9}")
    print("-"*65)
    key_blocks = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 58, 59]
    for b in key_blocks:
        if b < len(style_deltas):
            print(f"  {b:4d} | {style_deltas[b]:10.1f} | {content_deltas[b]:12.1f} | "
                  f"{style_deltas[b]/max(content_deltas[b], 0.01):7.2f} | "
                  f"{style_ranks[b]:10.2f} | {rank_99s[b]:9d}")

    # LoRA design recommendation
    print("\n--- LoRA Target Recommendation ---")
    # High-leverage blocks: top-10 by style delta
    top_style = np.argsort(style_deltas)[-15:][::-1]
    top_content = np.argsort(content_deltas)[-15:][::-1]
    low_rank_needed = np.where(rank_99s < 16)[0]

    print(f"\nTop-15 style-sensitive blocks (style Δ):  {sorted(top_style.tolist())}")
    print(f"Top-15 content-sensitive blocks (content Δ): {sorted(top_content.tolist())}")
    print(f"Blocks needing rank < 16 (rank-99%):     {sorted(low_rank_needed.tolist())}")
    print("\nInsights for LoRA design:")
    print("  - High style delta + low rank = VERY efficient LoRA target")
    print("  - High rank needed = may need higher LoRA rank or alternative approach")
    print("  - Style-sensitive blocks: prime targets for style LoRA")
    print("  - Content-sensitive blocks: prime targets for character LoRA")
    print("="*70 + "\n")


def main():
    transformer = load_model()
    capture = ActivationCapture(transformer)
    capture.register_hooks()

    print("Running cross-prompt activation delta analysis...")
    all_delta_stats = run_cross_prompt_delta(transformer, capture)
    capture.remove_hooks()

    summarize_lora_targets(all_delta_stats)
    plot_delta_analysis(all_delta_stats)

    # Save raw data (convert numpy to Python for JSON)
    save_data = {}
    for t, data in all_delta_stats.items():
        save_data[str(t)] = {}
        for kind, dstats in data.items():
            save_data[str(t)][kind] = {
                str(b): {k: float(v) for k, v in bstats.items()}
                for b, bstats in dstats.items()
            }
    with open(f"{OUT_DIR}/outputs/14_lora_sensitivity.json", "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"Saved: {OUT_DIR}/outputs/14_lora_sensitivity.json")

    print("Experiment 14 complete.")


if __name__ == "__main__":
    main()
