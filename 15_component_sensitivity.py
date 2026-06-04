"""
Experiment 15: Component-Level LoRA Sensitivity Analysis

Now that we know:
  - Late blocks (45-59): high absolute delta, LOW rank needed (7-11 stable rank)
  - Early blocks (0-30): low absolute delta, HIGH rank needed (80-100 stable rank)

This experiment digs deeper:
  Q1: Which components (Q/K/V/O/MLP_up/MLP_down/mod) carry the most
      cross-prompt variation? → tells us WHERE to put LoRA
  Q2: For style LoRA vs character LoRA, which components are most important?
  Q3: What's the activation-rank structure PER COMPONENT (for optimal LoRA sizing)?

Method:
  Hook into internal tensors of each block:
  - Post-attention img output (before gate)
  - Post-MLP img output (before gate)
  - Gate values themselves
  - Activation delta decomposed by component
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

TIMESTEP = 0.5


class ComponentHookCapture:
    """Captures intermediate component outputs per block."""

    def __init__(self, transformer):
        self.transformer = transformer
        self._hooks = []
        self.data = {}  # {block: {component: tensor}}

    def register_hooks(self):
        for i, block in enumerate(self.transformer.transformer_blocks):
            self.data[i] = {}

            # Hook img_mod output (gate values)
            def make_img_mod_hook(idx):
                def h(mod, inp, out):
                    self.data[idx]['img_mod_out'] = out.detach().float().cpu()
                return h
            self._hooks.append(block.img_mod.register_forward_hook(make_img_mod_hook(i)))

            # Hook txt_mod output
            def make_txt_mod_hook(idx):
                def h(mod, inp, out):
                    self.data[idx]['txt_mod_out'] = out.detach().float().cpu()
                return h
            self._hooks.append(block.txt_mod.register_forward_hook(make_txt_mod_hook(i)))

            # Hook img_mlp output
            def make_img_mlp_hook(idx):
                def h(mod, inp, out):
                    self.data[idx]['img_mlp_out'] = out.detach().float().cpu()
                return h
            self._hooks.append(block.img_mlp.register_forward_hook(make_img_mlp_hook(i)))

            # Hook txt_mlp output
            def make_txt_mlp_hook(idx):
                def h(mod, inp, out):
                    self.data[idx]['txt_mlp_out'] = out.detach().float().cpu()
                return h
            self._hooks.append(block.txt_mlp.register_forward_hook(make_txt_mlp_hook(i)))

            # Hook img_norm1 input → normalized img hidden state before attn
            def make_img_norm1_hook(idx):
                def h(mod, inp, out):
                    self.data[idx]['img_pre_attn'] = out.detach().float().cpu()
                return h
            self._hooks.append(block.img_norm1.register_forward_hook(make_img_norm1_hook(i)))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def clear(self):
        for k in self.data:
            self.data[k] = {}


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


def compute_component_delta(data_A, data_B):
    """Per-component delta between two runs."""
    results = {}
    for block_idx in sorted(data_A.keys()):
        results[block_idx] = {}
        for comp_name in data_A[block_idx]:
            if comp_name not in data_B[block_idx]:
                continue
            A = data_A[block_idx][comp_name]
            B = data_B[block_idx][comp_name]
            delta = A - B  # [B, seq, dim] or [B, dim]

            if delta.dim() == 2:
                # Modulation outputs: [B, 6*dim]
                frob = delta.norm().item()
                mean_abs = delta.abs().mean().item()
                results[block_idx][comp_name] = {
                    'frob_delta': frob,
                    'mean_abs_delta': mean_abs,
                    'stable_rank': -1,  # Not applicable for 2D
                }
            elif delta.dim() == 3:
                # Sequence outputs: [B, seq, dim]
                mat = delta[0]  # [seq, dim]
                frob = mat.norm().item()
                mean_abs = mat.abs().mean().item()
                # Stable rank
                svs = torch.linalg.svdvals(mat.float())
                stable_rank = (svs.sum() ** 2 / (svs ** 2).sum()).item() if svs.sum() > 0 else 0
                # Rank 95%
                sv_energy = (svs ** 2).cumsum(0) / (svs ** 2).sum()
                rank_95 = (sv_energy < 0.95).sum().item() + 1
                results[block_idx][comp_name] = {
                    'frob_delta': frob,
                    'mean_abs_delta': mean_abs,
                    'stable_rank': stable_rank,
                    'rank_95': rank_95,
                }
    return results


def run_component_analysis(transformer, capture):
    # Style variation: different txt seed, same img
    capture.register_hooks()

    capture.clear()
    with torch.no_grad():
        transformer(**make_fake_inputs(img_seed=10, txt_seed=100, t=TIMESTEP))
    data_style_A = {b: {k: v.clone() for k, v in comp.items()} for b, comp in capture.data.items()}

    capture.clear()
    with torch.no_grad():
        transformer(**make_fake_inputs(img_seed=10, txt_seed=200, t=TIMESTEP))
    data_style_B = {b: {k: v.clone() for k, v in comp.items()} for b, comp in capture.data.items()}

    # Content variation: same txt, different img
    capture.clear()
    with torch.no_grad():
        transformer(**make_fake_inputs(img_seed=10, txt_seed=100, t=TIMESTEP))
    data_content_A = {b: {k: v.clone() for k, v in comp.items()} for b, comp in capture.data.items()}

    capture.clear()
    with torch.no_grad():
        transformer(**make_fake_inputs(img_seed=20, txt_seed=100, t=TIMESTEP))
    data_content_B = {b: {k: v.clone() for k, v in comp.items()} for b, comp in capture.data.items()}

    capture.remove_hooks()

    style_delta = compute_component_delta(data_style_A, data_style_B)
    content_delta = compute_component_delta(data_content_A, data_content_B)

    return style_delta, content_delta


def load_model():
    print("Loading transformer...")
    transformer = QwenImageTransformer2DModel.from_pretrained(
        MODEL_PATH, subfolder="transformer", torch_dtype=DTYPE
    )
    sd = load_file(CKPT_PATH)
    transformer.load_state_dict(sd, strict=False)
    transformer = transformer.to(DEVICE).eval()
    return transformer


def plot_component_analysis(style_delta, content_delta):
    blocks = sorted(style_delta.keys())
    components = ['img_mlp_out', 'txt_mlp_out', 'img_pre_attn']
    component_labels = {
        'img_mlp_out': 'Img MLP Output',
        'txt_mlp_out': 'Txt MLP Output',
        'img_pre_attn': 'Img Pre-Attn',
        'img_mod_out': 'Img AdaLN Mod',
        'txt_mod_out': 'Txt AdaLN Mod',
    }
    colors_style = 'red'
    colors_content = 'blue'

    all_comps = ['img_mlp_out', 'txt_mlp_out', 'img_pre_attn', 'img_mod_out']
    n_comps = len(all_comps)

    fig, axes = plt.subplots(2, n_comps, figsize=(5 * n_comps, 10))
    fig.suptitle('Experiment 15: Component-Level Activation Delta\n'
                 '(red=style variation, blue=content variation, t=0.5)',
                 fontsize=13, fontweight='bold')

    for col, comp in enumerate(all_comps):
        label = component_labels.get(comp, comp)

        # Row 0: Frobenius norm delta
        ax = axes[0, col]
        style_frob = [style_delta[b].get(comp, {}).get('frob_delta', 0) for b in blocks]
        content_frob = [content_delta[b].get(comp, {}).get('frob_delta', 0) for b in blocks]
        ax.plot(blocks, style_frob, color='red', label='style Δ', lw=1.5)
        ax.plot(blocks, content_frob, color='blue', label='content Δ', lw=1.5, linestyle='--')
        ax.axvspan(45, 59, alpha=0.08, color='red')
        ax.set_title(f'{label}\nFrobenius Delta', fontsize=9, fontweight='bold')
        ax.set_xlabel('Block')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        ax.set_xlim(0, 59)

        # Row 1: Stable rank of style delta
        ax2 = axes[1, col]
        style_ranks = [style_delta[b].get(comp, {}).get('stable_rank', -1) for b in blocks]
        style_ranks_valid = [r if r >= 0 else float('nan') for r in style_ranks]
        ax2.plot(blocks, style_ranks_valid, color='purple', label='stable rank (style Δ)', lw=1.5)
        ax2.axvspan(45, 59, alpha=0.08, color='red')
        ax2.axhline(16, color='k', linestyle='--', lw=1, label='rank=16 (LoRA threshold)')
        ax2.axhline(64, color='gray', linestyle=':', lw=1, label='rank=64')
        ax2.set_title(f'{label}\nStable Rank of Style Delta', fontsize=9, fontweight='bold')
        ax2.set_xlabel('Block')
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.25)
        ax2.set_xlim(0, 59)

    plt.tight_layout()
    path = f"{OUT_DIR}/figures/15_component_sensitivity.png"
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

    # LoRA rank budget chart
    comps_for_rank = ['img_mlp_out', 'img_pre_attn']
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
    for ax, comp in zip(axes2, comps_for_rank):
        label = component_labels.get(comp, comp)
        style_ranks = [style_delta[b].get(comp, {}).get('rank_95', 256) for b in blocks]
        style_stable = [style_delta[b].get(comp, {}).get('stable_rank', 0) for b in blocks]

        ax.fill_between(blocks, 0, style_ranks, alpha=0.3, color='red', label='rank-95% needed')
        ax.plot(blocks, style_stable, color='darkred', label='stable rank', lw=2)
        ax.axhline(4, color='green', lw=1.5, ls='--', label='rank-4 LoRA')
        ax.axhline(16, color='orange', lw=1.5, ls='--', label='rank-16 LoRA')
        ax.axhline(64, color='gray', lw=1.5, ls='--', label='rank-64 LoRA')
        ax.set_xlabel('Block')
        ax.set_ylabel('Rank')
        ax.set_title(f'{label}: LoRA Rank Budget\n(how much rank needed to capture style variation)',
                     fontsize=10, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        ax.set_xlim(0, 59)

    fig2.suptitle('LoRA Rank Requirements per Block (t=0.5)', fontsize=12, fontweight='bold')
    path2 = f"{OUT_DIR}/figures/15_lora_rank_budget.png"
    plt.savefig(path2, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path2}")


def print_lora_design_table(style_delta, content_delta):
    blocks = sorted(style_delta.keys())
    comp = 'img_mlp_out'

    print("\n" + "="*80)
    print("EXPERIMENT 15: LoRA DESIGN TABLE — IMG MLP COMPONENT")
    print("="*80)
    print(f"\n{'Blk':>4} | {'StyleΔ':>12} | {'ContΔ':>12} | {'S/C':>6} | {'StableRk':>9} | {'Rk-95%':>7} | {'LoRA-r':>7}")
    print("-"*75)
    for b in blocks:
        s = style_delta[b].get(comp, {})
        c = content_delta[b].get(comp, {})
        sd = s.get('frob_delta', 0)
        cd = c.get('frob_delta', 0)
        sr = s.get('stable_rank', 0)
        r95 = s.get('rank_95', 999)

        # LoRA recommendation: min rank to capture 95% of style variation
        lora_r = min(max(int(math.ceil(sr * 1.5)), 4), 128)  # 1.5× stable rank, capped at 128
        sc_ratio = sd / (cd + 1e-6)

        # Highlight key blocks
        flag = ' ← KEY' if b in [10, 20, 30, 40, 50, 55, 59] else ''
        print(f"  {b:3d} | {sd:12.0f} | {cd:12.0f} | {sc_ratio:6.3f} | {sr:9.1f} | {r95:7d} | r={lora_r:4d}{flag}")

    print("\nLEGEND:")
    print("  StyleΔ: activation change when text prompt changes (style sensitivity)")
    print("  ContΔ:  activation change when image noise changes (content sensitivity)")
    print("  S/C:    style/content ratio (>0.1 = meaningful style signal)")
    print("  StableRk: minimum LoRA rank to capture 95% of style variation")
    print("  Rk-95%: exact rank needed to capture 95% of style variation (harder)")
    print("  LoRA-r: recommended LoRA rank = 1.5× stable rank, clamped to [4, 128]")
    print("="*80 + "\n")


def main():
    transformer = load_model()
    capture = ComponentHookCapture(transformer)

    print("Running component-level sensitivity analysis...")
    style_delta, content_delta = run_component_analysis(transformer, capture)

    print_lora_design_table(style_delta, content_delta)
    plot_component_analysis(style_delta, content_delta)

    save_data = {
        'style_delta': {
            str(b): {k: {sk: float(sv) for sk, sv in v.items()}
                     for k, v in comp.items()}
            for b, comp in style_delta.items()
        },
        'content_delta': {
            str(b): {k: {sk: float(sv) for sk, sv in v.items()}
                     for k, v in comp.items()}
            for b, comp in content_delta.items()
        }
    }
    with open(f"{OUT_DIR}/outputs/15_component_sensitivity.json", "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"Saved: {OUT_DIR}/outputs/15_component_sensitivity.json")
    print("Experiment 15 complete.")


if __name__ == "__main__":
    main()
