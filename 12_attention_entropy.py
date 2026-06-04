"""
Experiment 12: Attention Entropy Analysis

Captures actual attention distributions to test:
- Is txt attention entropy near-uniform (maximum entropy) at late blocks?
- This would confirm txt stream processes nothing useful in late blocks.
- Also: img-to-txt cross attention entropy (how much does img attend to txt?)
- Timestep-conditioned: does attention sharpen at low t (denoising refinement)?

Method:
  Temporarily replace QwenDoubleStreamAttnProcessor2_0 with a custom processor
  that computes standard scaled dot-product attention (not Flash Attention) so
  we can capture the attention weight matrix and compute entropy.

Attention entropy: H = -sum_j p_j log p_j  (bits)
  H_max = log2(N_tokens): uniform → all bits used
  H=0: fully sharp (attended to single token)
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
import matplotlib.gridspec as gridspec
from safetensors.torch import load_file
from diffusers.models import QwenImageTransformer2DModel
from diffusers.models.attention_processor import Attention
from diffusers.models.transformers.transformer_qwenimage import (
    QwenDoubleStreamAttnProcessor2_0, apply_rotary_emb_qwen
)

CKPT_PATH = "/data/xun/xun-checkpoint/checkpoints/ptv03-qwen-image-260202/ema.safetensors"
MODEL_PATH = "/data/models/Qwen-Image-2512"
OUT_DIR = "/data/xun/github_mew/trans_tools"
DEVICE = "cuda"
DTYPE = torch.bfloat16

NUM_BLOCKS = 60
IN_CHANNELS = 64
TXT_DIM = 3584
IMG_SEQ_LEN = 256    # 16×16 patches (256×256 image) — smaller to fit attn map in memory
TXT_SEQ_LEN = 64
BATCH_SIZE = 1

TIMESTEPS = [1.0, 0.75, 0.5, 0.25, 0.1]


# ── Custom attention processor that captures entropy ────────────────────────────

class EntropyCapturingAttnProcessor:
    """
    Replaces Flash Attention with standard SDPA so we can capture attention maps.
    Computes entropy of the attention distribution per head.
    """

    def __init__(self, block_idx: int, records: dict):
        self.block_idx = block_idx
        self.records = records
        self._current_t = None

    def set_timestep(self, t: float):
        self._current_t = t

    def __call__(
        self,
        attn: Attention,
        hidden_states,
        encoder_hidden_states=None,
        encoder_hidden_states_mask=None,
        attention_mask=None,
        image_rotary_emb=None,
    ):
        t = self._current_t
        seq_txt = encoder_hidden_states.shape[1]

        # Compute QKV for both streams
        img_query = attn.to_q(hidden_states)
        img_key   = attn.to_k(hidden_states)
        img_value = attn.to_v(hidden_states)

        txt_query = attn.add_q_proj(encoder_hidden_states)
        txt_key   = attn.add_k_proj(encoder_hidden_states)
        txt_value = attn.add_v_proj(encoder_hidden_states)

        # Reshape [B, seq, dim] → [B, seq, heads, head_dim]
        img_query = img_query.unflatten(-1, (attn.heads, -1))
        img_key   = img_key.unflatten(-1, (attn.heads, -1))
        img_value = img_value.unflatten(-1, (attn.heads, -1))
        txt_query = txt_query.unflatten(-1, (attn.heads, -1))
        txt_key   = txt_key.unflatten(-1, (attn.heads, -1))
        txt_value = txt_value.unflatten(-1, (attn.heads, -1))

        # QK normalization
        if attn.norm_q is not None:
            img_query = attn.norm_q(img_query)
        if attn.norm_k is not None:
            img_key = attn.norm_k(img_key)
        if attn.norm_added_q is not None:
            txt_query = attn.norm_added_q(txt_query)
        if attn.norm_added_k is not None:
            txt_key = attn.norm_added_k(txt_key)

        # RoPE
        if image_rotary_emb is not None:
            img_freqs, txt_freqs = image_rotary_emb
            img_query = apply_rotary_emb_qwen(img_query, img_freqs, use_real=False)
            img_key   = apply_rotary_emb_qwen(img_key,   img_freqs, use_real=False)
            txt_query = apply_rotary_emb_qwen(txt_query, txt_freqs, use_real=False)
            txt_key   = apply_rotary_emb_qwen(txt_key,   txt_freqs, use_real=False)

        # Concatenate joint tokens [txt | img]
        joint_q = torch.cat([txt_query, img_query], dim=1)  # [B, txt+img, H, d]
        joint_k = torch.cat([txt_key,   img_key],   dim=1)
        joint_v = torch.cat([txt_value, img_value], dim=1)

        # Permute to [B, H, seq, d] for SDPA
        joint_q = joint_q.permute(0, 2, 1, 3)
        joint_k = joint_k.permute(0, 2, 1, 3)
        joint_v = joint_v.permute(0, 2, 1, 3)

        # Standard scaled dot-product attention (not Flash Attn)
        # Using float32 for numerical stability
        scale = 1.0 / math.sqrt(joint_q.shape[-1])
        attn_scores = torch.einsum('bhqd,bhkd->bhqk', joint_q.float(), joint_k.float()) * scale
        attn_weights = torch.softmax(attn_scores, dim=-1)  # [B, H, seq, seq]

        # === Capture entropy metrics ===
        if t is not None:
            with torch.no_grad():
                n_txt = seq_txt
                n_img = hidden_states.shape[1]
                N_total = n_txt + n_img

                eps = 1e-10
                # Entropy = -sum(p log p) for each query token
                H = -(attn_weights * (attn_weights + eps).log2()).sum(dim=-1)  # [B, H, seq]

                # Split by query type
                H_txt_q = H[:, :, :n_txt]    # txt queries attending to everything
                H_img_q = H[:, :, n_txt:]    # img queries attending to everything

                # Sub-region attention: img→txt cross-attention
                attn_img2txt = attn_weights[:, :, n_txt:, :n_txt]  # img query → txt key
                attn_img2img = attn_weights[:, :, n_txt:, n_txt:]  # img → img

                H_max_total = math.log2(N_total)
                H_max_txt_region = math.log2(n_txt) if n_txt > 1 else 1.0
                H_max_img_region = math.log2(n_img) if n_img > 1 else 1.0

                # Img→txt cross-attention entropy (normalized over txt keys)
                p_img2txt = attn_img2txt / (attn_img2txt.sum(-1, keepdim=True) + eps)
                H_img2txt = -(p_img2txt * (p_img2txt + eps).log2()).sum(dim=-1)  # [B, H, n_img]

                if self.block_idx not in self.records:
                    self.records[self.block_idx] = {}
                self.records[self.block_idx][t] = {
                    # Txt query entropy (attending to full seq)
                    'txt_q_entropy_mean': H_txt_q.mean().item(),
                    'txt_q_entropy_std':  H_txt_q.std().item(),
                    'txt_q_entropy_norm': H_txt_q.mean().item() / H_max_total,  # 0→1
                    # Img query entropy
                    'img_q_entropy_mean': H_img_q.mean().item(),
                    'img_q_entropy_std':  H_img_q.std().item(),
                    'img_q_entropy_norm': H_img_q.mean().item() / H_max_total,
                    # Img→txt cross-attention entropy
                    'img2txt_entropy_mean': H_img2txt.mean().item(),
                    'img2txt_entropy_norm': H_img2txt.mean().item() / H_max_txt_region,
                    # H_max references
                    'H_max_total': H_max_total,
                    'H_max_txt': H_max_txt_region,
                    'H_max_img': H_max_img_region,
                    # Txt-to-txt self attention entropy (within txt region)
                    'txt2txt_entropy_mean': (-(attn_weights[:, :, :n_txt, :n_txt] *
                                              (attn_weights[:, :, :n_txt, :n_txt] + eps).log2()).sum(-1)).mean().item(),
                    # Fraction of img attention weight going to txt tokens
                    'img_attn_to_txt_frac': attn_weights[:, :, n_txt:, :n_txt].sum(-1).mean().item(),
                }

        # Compute output
        joint_out = torch.einsum('bhqk,bhkd->bhqd', attn_weights.to(DTYPE), joint_v)
        joint_out = joint_out.permute(0, 2, 1, 3).flatten(2, 3)
        joint_out = joint_out.to(joint_q.dtype)

        txt_out = joint_out[:, :seq_txt, :]
        img_out = joint_out[:, seq_txt:, :]

        img_out = attn.to_out[0](img_out)
        if len(attn.to_out) > 1:
            img_out = attn.to_out[1](img_out)
        txt_out = attn.to_add_out(txt_out)

        return img_out, txt_out


# ── Load model ─────────────────────────────────────────────────────────────────

def load_model():
    print("Loading transformer...")
    transformer = QwenImageTransformer2DModel.from_pretrained(
        MODEL_PATH, subfolder="transformer", torch_dtype=DTYPE
    )
    sd = load_file(CKPT_PATH)
    missing, unexpected = transformer.load_state_dict(sd, strict=False)
    print(f"  Missing: {len(missing)}, Unexpected: {len(unexpected)}")
    transformer = transformer.to(DEVICE).eval()
    return transformer


def make_fake_inputs(t: float, seed: int = 42):
    torch.manual_seed(seed)
    hidden_states = torch.randn(BATCH_SIZE, IMG_SEQ_LEN, IN_CHANNELS, dtype=DTYPE, device=DEVICE)
    encoder_hidden_states = torch.randn(BATCH_SIZE, TXT_SEQ_LEN, TXT_DIM, dtype=DTYPE, device=DEVICE)
    encoder_hidden_states_mask = torch.ones(BATCH_SIZE, TXT_SEQ_LEN, dtype=torch.bool, device=DEVICE)
    timestep = torch.tensor([t], dtype=DTYPE, device=DEVICE)
    H_patches = W_patches = int(IMG_SEQ_LEN ** 0.5)
    img_shapes = [(1, H_patches, W_patches)]
    txt_seq_lens = [TXT_SEQ_LEN]
    return dict(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        encoder_hidden_states_mask=encoder_hidden_states_mask,
        timestep=timestep,
        img_shapes=img_shapes,
        txt_seq_lens=txt_seq_lens,
        return_dict=False,
    )


def run_experiments(transformer):
    records = {}
    processors = []

    # Install custom entropy-capturing processors
    for i, block in enumerate(transformer.transformer_blocks):
        proc = EntropyCapturingAttnProcessor(i, records)
        processors.append(proc)
        block.attn.processor = proc

    try:
        for t in TIMESTEPS:
            print(f"  Running t={t:.3f}...")
            for proc in processors:
                proc.set_timestep(t)
            inputs = make_fake_inputs(t)
            with torch.no_grad():
                transformer(**inputs)
        print("All timesteps done.")
    finally:
        # Restore original processors
        orig = QwenDoubleStreamAttnProcessor2_0()
        for block in transformer.transformer_blocks:
            block.attn.processor = orig

    return records


def plot_results(records):
    blocks = sorted(records.keys())
    T = sorted(TIMESTEPS)

    def get_arr(key):
        return np.array([[records[b][t][key] for t in T] for b in blocks])

    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(T)))

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('Experiment 12: Attention Entropy Analysis\n(ptv03-qwen-image-260202)',
                 fontsize=14, fontweight='bold')

    panels = [
        ('txt_q_entropy_norm',    'Txt Query Entropy (normalized)',    axes[0, 0]),
        ('img_q_entropy_norm',    'Img Query Entropy (normalized)',    axes[0, 1]),
        ('img2txt_entropy_norm',  'Img→Txt Cross-Attn Entropy',       axes[0, 2]),
        ('txt2txt_entropy_mean',  'Txt→Txt Self-Attn Entropy (bits)', axes[1, 0]),
        ('img_attn_to_txt_frac',  'Fraction Img Attn → Txt Tokens',  axes[1, 1]),
        ('txt_q_entropy_mean',    'Txt Query Entropy (bits)',          axes[1, 2]),
    ]

    for key, label, ax in panels:
        arr = get_arr(key)
        for ti, t in enumerate(T):
            ax.plot(blocks, arr[:, ti], color=colors[ti], label=f't={t:.2f}', lw=1.8)
        ax.axvspan(55, 59, alpha=0.1, color='red')
        ax.set_xlabel('Block')
        ax.set_ylabel(label)
        ax.set_title(label, fontweight='bold', fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        ax.set_xlim(0, 59)

    plt.tight_layout()
    path = f"{OUT_DIR}/figures/12_attention_entropy.png"
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

    # Heatmaps: normalized entropy (block × timestep)
    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5))
    hm_keys = ['txt_q_entropy_norm', 'img_q_entropy_norm', 'img2txt_entropy_norm']
    hm_labels = ['Txt Query Entropy (norm)', 'Img Query Entropy (norm)', 'Img→Txt Cross-Attn Entropy']
    for ax, key, label in zip(axes2, hm_keys, hm_labels):
        arr = get_arr(key)
        im = ax.imshow(arr.T, aspect='auto', origin='lower', cmap='RdYlGn_r',
                       extent=[0, 59, T[0], T[-1]], vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, label='Normalized Entropy (0=sharp, 1=uniform)')
        ax.set_xlabel('Block')
        ax.set_ylabel('Timestep t')
        ax.set_title(label, fontweight='bold')
        ax.axvline(55, color='blue', lw=1.5, linestyle='--')

    fig2.suptitle('Attention Entropy Heatmaps (Block × Timestep)', fontsize=12, fontweight='bold')
    path2 = f"{OUT_DIR}/figures/12_entropy_heatmaps.png"
    plt.savefig(path2, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path2}")


def summarize(records):
    T = sorted(TIMESTEPS)
    print("\n" + "="*70)
    print("EXPERIMENT 12: ATTENTION ENTROPY ANALYSIS SUMMARY")
    print("="*70)
    t_mid = 0.5
    print(f"\n--- Normalized entropy at t={t_mid} ---")
    print(f"{'Block':>6} | {'Txt-Q Ent':>10} | {'Img-Q Ent':>10} | {'Img→Txt':>10} | {'ImgAttn→Txt%':>12}")
    key_blocks = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 57, 58, 59]
    for b in key_blocks:
        if b in records and t_mid in records[b]:
            r = records[b][t_mid]
            print(f"  {b:4d} | {r['txt_q_entropy_norm']:10.4f} | {r['img_q_entropy_norm']:10.4f} | "
                  f"{r['img2txt_entropy_norm']:10.4f} | {r['img_attn_to_txt_frac']*100:11.2f}%")

    # Timestep dependence at block 59
    print(f"\n--- Block 59 attention entropy across timesteps ---")
    if 59 in records:
        for t in T:
            if t in records[59]:
                r = records[59][t]
                print(f"  t={t:.3f}: txt_q_norm={r['txt_q_entropy_norm']:.4f}, "
                      f"img_q_norm={r['img_q_entropy_norm']:.4f}, "
                      f"img→txt={r['img_attn_to_txt_frac']*100:.2f}%")
    print("="*70 + "\n")


def main():
    print("Loading model...")
    transformer = load_model()

    print(f"Running attention entropy analysis across {len(TIMESTEPS)} timesteps...")
    print(f"  Image sequence: {IMG_SEQ_LEN} tokens, Text sequence: {TXT_SEQ_LEN} tokens")
    print(f"  Note: Using standard SDPA (not Flash Attn) to capture attention maps")
    records = run_experiments(transformer)

    summarize(records)

    out_data = {str(b): {str(t): v for t, v in tv.items()} for b, tv in records.items()}
    with open(f"{OUT_DIR}/outputs/12_attention_entropy.json", "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"Saved: {OUT_DIR}/outputs/12_attention_entropy.json")

    plot_results(records)
    print("Experiment 12 complete.")


if __name__ == "__main__":
    main()
