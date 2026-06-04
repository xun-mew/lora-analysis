"""
Experiment 11: Activation-Space Gate & Norm Analysis

Validates weight-space hypotheses by measuring actual activation statistics:
- Gate values (img_gate, txt_gate) from AdaLN modulation at each block
- Activation variance per stream (collapsed = weight-decay noise floor)
- Activation L2 norm per block before/after residual
- All metrics swept over timesteps t ∈ {1.0, 0.75, 0.5, 0.25, 0.1}

Key questions:
  Q1: Are txt gate values near-zero at late blocks (weight analysis → yes)?
  Q2: Does gate strength depend on timestep?
  Q3: Is img activation variance collapsing at late blocks?
  Q4: Does txt stream activation variance collapse (isotropic noise) at late blocks?
"""

import sys
sys.path.insert(0, '/data/xun/github_mew/naifu')

import json
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from safetensors.torch import load_file
from diffusers.models import QwenImageTransformer2DModel

CKPT_PATH = "/data/xun/xun-checkpoint/checkpoints/ptv03-qwen-image-260202/ema.safetensors"
MODEL_PATH = "/data/models/Qwen-Image-2512"
OUT_DIR = "/data/xun/github_mew/trans_tools"
DEVICE = "cuda"
DTYPE = torch.bfloat16

NUM_BLOCKS = 60
IN_CHANNELS = 64      # VAE latent packed (16 × 2 × 2)
TXT_DIM = 3584        # Qwen2-7B hidden dim
IMG_SEQ_LEN = 1024    # 32×32 patches (512×512 image)
TXT_SEQ_LEN = 64
BATCH_SIZE = 1

TIMESTEPS = [1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.05]
BLOCKS = list(range(NUM_BLOCKS))


# ── Gate capture infrastructure ────────────────────────────────────────────────

class BlockActivationCapture:
    """Captures gate values, activation norms, and variance per block."""

    def __init__(self, model: QwenImageTransformer2DModel):
        self.model = model
        self.records = {}  # {block_idx: {timestep: metrics}}
        self._hooks = []
        self._current_t = None

    def register_hooks(self):
        for i, block in enumerate(self.model.transformer_blocks):
            hook = self._make_hook(i)
            # with_kwargs=True → hook receives (module, args, kwargs, output)
            h = block.register_forward_hook(hook, with_kwargs=True)
            self._hooks.append(h)

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def set_timestep(self, t: float):
        self._current_t = t

    def _make_hook(self, block_idx: int):
        def hook(module, args, kwargs, outputs):
            # args is positional (empty since block is called with all kwargs)
            # kwargs contains: hidden_states, encoder_hidden_states, temb, ...
            t = self._current_t
            if t is None:
                return
            # outputs: (txt_hidden, img_hidden) each [B, seq, dim]
            txt_hidden, img_hidden = outputs

            # Compute activation stats
            img_norm = img_hidden.float().norm(dim=-1).mean().item()  # mean token L2 norm
            txt_norm = txt_hidden.float().norm(dim=-1).mean().item()

            img_var = img_hidden.float().var(dim=-1).mean().item()  # mean token variance
            txt_var = txt_hidden.float().var(dim=-1).mean().item()

            # Capture gate values via modulation parameters
            # temb is passed as kwarg
            temb = kwargs['temb']  # [B, 3072]
            with torch.no_grad():
                img_mod_params = module.img_mod(temb.to(DTYPE))  # [B, 18432]
                txt_mod_params = module.txt_mod(temb.to(DTYPE))  # [B, 18432]

            # Split into attn and mlp modulations
            img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)  # [B, 9216] each
            txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)

            # Extract gates (last 1/3 of each) — order: shift, scale, gate
            img_gate_attn = img_mod1.chunk(3, dim=-1)[2].float()  # [B, 3072]
            img_gate_mlp  = img_mod2.chunk(3, dim=-1)[2].float()
            txt_gate_attn = txt_mod1.chunk(3, dim=-1)[2].float()
            txt_gate_mlp  = txt_mod2.chunk(3, dim=-1)[2].float()

            if block_idx not in self.records:
                self.records[block_idx] = {}
            self.records[block_idx][t] = {
                'img_norm': img_norm,
                'txt_norm': txt_norm,
                'img_var': img_var,
                'txt_var': txt_var,
                'img_gate_attn_mean': img_gate_attn.abs().mean().item(),
                'img_gate_attn_std':  img_gate_attn.std().item(),
                'img_gate_mlp_mean':  img_gate_mlp.abs().mean().item(),
                'img_gate_mlp_std':   img_gate_mlp.std().item(),
                'txt_gate_attn_mean': txt_gate_attn.abs().mean().item(),
                'txt_gate_attn_std':  txt_gate_attn.std().item(),
                'txt_gate_mlp_mean':  txt_gate_mlp.abs().mean().item(),
                'txt_gate_mlp_std':   txt_gate_mlp.std().item(),
                # Signed mean (positive = amplifying, negative = suppressing)
                'img_gate_attn_signed': img_gate_attn.mean().item(),
                'img_gate_mlp_signed':  img_gate_mlp.mean().item(),
                'txt_gate_attn_signed': txt_gate_attn.mean().item(),
                'txt_gate_mlp_signed':  txt_gate_mlp.mean().item(),
            }
        return hook


# ── Model loading ──────────────────────────────────────────────────────────────

def load_model():
    print("Loading transformer architecture...")
    transformer = QwenImageTransformer2DModel.from_pretrained(
        MODEL_PATH, subfolder="transformer", torch_dtype=DTYPE
    )
    print("Loading EMA checkpoint...")
    sd = load_file(CKPT_PATH)
    missing, unexpected = transformer.load_state_dict(sd, strict=False)
    print(f"  Missing: {len(missing)}, Unexpected: {len(unexpected)}")
    transformer = transformer.to(DEVICE).eval()
    print(f"  Model on GPU. Memory: {torch.cuda.memory_allocated()/1e9:.1f} GB")
    return transformer


# ── Fake input generation ──────────────────────────────────────────────────────

def make_fake_inputs(t: float, seed: int = 42):
    """Create synthetic inputs that match the transformer's expected format."""
    torch.manual_seed(seed)
    # Image latent patches: [B, N_patches, 64]
    hidden_states = torch.randn(BATCH_SIZE, IMG_SEQ_LEN, IN_CHANNELS, dtype=DTYPE, device=DEVICE)
    # Text encoder output: [B, T_txt, 3584]
    encoder_hidden_states = torch.randn(BATCH_SIZE, TXT_SEQ_LEN, TXT_DIM, dtype=DTYPE, device=DEVICE)
    encoder_hidden_states_mask = torch.ones(BATCH_SIZE, TXT_SEQ_LEN, dtype=torch.bool, device=DEVICE)
    # Timestep (flow matching: 0=clean, 1=noise, model is trained reversed or forward?)
    timestep = torch.tensor([t], dtype=DTYPE, device=DEVICE)
    # Image shapes: (frames, height_patches, width_patches)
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


# ── Run experiments ────────────────────────────────────────────────────────────

def run_experiments(transformer, capture):
    capture.register_hooks()
    try:
        for t in TIMESTEPS:
            print(f"  Running t={t:.3f}...")
            capture.set_timestep(t)
            inputs = make_fake_inputs(t)
            with torch.no_grad():
                transformer(**inputs)
        print("All timesteps done.")
    finally:
        capture.remove_hooks()


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_results(records):
    blocks = sorted(records.keys())
    T = sorted(TIMESTEPS)

    # Build arrays: [n_blocks, n_timesteps]
    def get_arr(key):
        return np.array([[records[b][t][key] for t in T] for b in blocks])

    metrics = {
        'img_gate_attn_mean': 'Img Gate Attn |mean|',
        'img_gate_mlp_mean':  'Img Gate MLP |mean|',
        'txt_gate_attn_mean': 'Txt Gate Attn |mean|',
        'txt_gate_mlp_mean':  'Txt Gate MLP |mean|',
        'img_norm': 'Img Activation L2 Norm',
        'txt_norm': 'Txt Activation L2 Norm',
        'img_var':  'Img Activation Variance',
        'txt_var':  'Txt Activation Variance',
    }

    fig = plt.figure(figsize=(20, 18))
    gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.3)

    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(T)))

    for idx, (key, label) in enumerate(metrics.items()):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        arr = get_arr(key)
        for ti, t in enumerate(T):
            ax.plot(blocks, arr[:, ti], color=colors[ti], label=f't={t:.3f}', alpha=0.85, lw=1.5)
        ax.set_xlabel('Block', fontsize=10)
        ax.set_ylabel(label, fontsize=10)
        ax.set_title(label, fontsize=11, fontweight='bold')
        ax.set_xlim(0, 59)
        if idx == 0:
            ax.legend(loc='upper right', fontsize=7, ncol=3)
        # Highlight late blocks
        ax.axvspan(55, 59, alpha=0.08, color='red')
        ax.axvspan(0, 2, alpha=0.08, color='blue')
        ax.grid(alpha=0.25)

    fig.suptitle('Experiment 11: Activation-Space Gate & Norm Analysis\n'
                 '(ptv03-qwen-image-260202 EMA)', fontsize=14, fontweight='bold', y=0.98)
    path = f"{OUT_DIR}/figures/11_activation_gates.png"
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

    # ── Heatmaps: gate values (block × timestep) ──
    fig2, axes = plt.subplots(2, 2, figsize=(18, 12))
    gate_keys = ['img_gate_attn_mean', 'img_gate_mlp_mean', 'txt_gate_attn_mean', 'txt_gate_mlp_mean']
    gate_labels = ['Img Attn Gate |mean|', 'Img MLP Gate |mean|', 'Txt Attn Gate |mean|', 'Txt MLP Gate |mean|']

    for ax, key, label in zip(axes.flat, gate_keys, gate_labels):
        arr = get_arr(key)  # [60, n_t]
        im = ax.imshow(arr.T, aspect='auto', origin='lower', cmap='hot',
                       extent=[0, 59, T[0], T[-1]])
        plt.colorbar(im, ax=ax, label=label)
        ax.set_xlabel('Block')
        ax.set_ylabel('Timestep t')
        ax.set_title(label, fontweight='bold')
        ax.axvline(55, color='cyan', lw=1.5, linestyle='--', label='Block 55')

    fig2.suptitle('Gate Strength Heatmaps (Block × Timestep)', fontsize=13, fontweight='bold')
    path2 = f"{OUT_DIR}/figures/11_gate_heatmaps.png"
    plt.savefig(path2, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path2}")

    # ── Ratio img/txt gate ──
    fig3, axes3 = plt.subplots(1, 2, figsize=(16, 5))
    for ax, (key_img, key_txt, label) in zip(
        axes3,
        [('img_gate_attn_mean', 'txt_gate_attn_mean', 'Attn Gate Ratio img/txt'),
         ('img_gate_mlp_mean',  'txt_gate_mlp_mean',  'MLP Gate Ratio img/txt')]
    ):
        arr_img = get_arr(key_img)
        arr_txt = get_arr(key_txt)
        ratio = arr_img / (arr_txt + 1e-8)
        for ti, t in enumerate(T):
            ax.plot(blocks, ratio[:, ti], color=colors[ti], label=f't={t:.3f}', lw=1.5)
        ax.axhline(1.0, color='k', lw=1, linestyle='--')
        ax.axvspan(55, 59, alpha=0.1, color='red')
        ax.set_xlabel('Block')
        ax.set_ylabel('Ratio (img/txt)')
        ax.set_title(label, fontweight='bold')
        ax.legend(fontsize=7, ncol=3)
        ax.grid(alpha=0.25)

    fig3.suptitle('Image/Text Gate Ratio per Block', fontsize=13, fontweight='bold')
    path3 = f"{OUT_DIR}/figures/11_gate_ratio.png"
    plt.savefig(path3, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path3}")

    # ── Signed gate (are they negative = suppressing?) ──
    fig4, axes4 = plt.subplots(2, 2, figsize=(18, 10))
    signed_keys = ['img_gate_attn_signed', 'img_gate_mlp_signed', 'txt_gate_attn_signed', 'txt_gate_mlp_signed']
    signed_labels = ['Img Attn Gate (signed mean)', 'Img MLP Gate (signed mean)',
                     'Txt Attn Gate (signed mean)', 'Txt MLP Gate (signed mean)']
    for ax, key, label in zip(axes4.flat, signed_keys, signed_labels):
        arr = get_arr(key)
        for ti, t in enumerate(T):
            ax.plot(blocks, arr[:, ti], color=colors[ti], label=f't={t:.3f}', lw=1.5)
        ax.axhline(0, color='k', lw=1, linestyle='--')
        ax.axvspan(55, 59, alpha=0.08, color='red')
        ax.set_xlabel('Block')
        ax.set_ylabel(label)
        ax.set_title(label, fontweight='bold')
        ax.legend(fontsize=7, ncol=3)
        ax.grid(alpha=0.25)
    fig4.suptitle('Signed Gate Values (positive=amplifying, negative=suppressing)', fontsize=12, fontweight='bold')
    path4 = f"{OUT_DIR}/figures/11_signed_gates.png"
    plt.savefig(path4, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path4}")


def summarize(records):
    """Print key statistics."""
    blocks = sorted(records.keys())
    T = sorted(TIMESTEPS)

    print("\n" + "="*70)
    print("EXPERIMENT 11: ACTIVATION-SPACE GATE ANALYSIS SUMMARY")
    print("="*70)

    def get_arr(key):
        return np.array([[records[b][t][key] for t in T] for b in blocks])

    # Gate values at key blocks for t=0.5
    t_mid = 0.5
    print(f"\n--- Gate values at t={t_mid} (mean |gate| across dim=3072) ---")
    print(f"{'Block':>6} | {'ImgGatAttn':>10} | {'ImgGatMLP':>10} | {'TxtGatAttn':>10} | {'TxtGatMLP':>10}")
    print("-"*56)
    key_blocks = [0, 1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 57, 58, 59]
    for b in key_blocks:
        if b in records and t_mid in records[b]:
            r = records[b][t_mid]
            print(f"  {b:4d} | {r['img_gate_attn_mean']:10.4f} | {r['img_gate_mlp_mean']:10.4f} | "
                  f"{r['txt_gate_attn_mean']:10.4f} | {r['txt_gate_mlp_mean']:10.4f}")

    # Activation norm profile
    print(f"\n--- Activation L2 norms at t={t_mid} ---")
    print(f"{'Block':>6} | {'Img Norm':>10} | {'Txt Norm':>10} | {'Ratio img/txt':>14}")
    for b in key_blocks:
        if b in records and t_mid in records[b]:
            r = records[b][t_mid]
            ratio = r['img_norm'] / (r['txt_norm'] + 1e-8)
            print(f"  {b:4d} | {r['img_norm']:10.4f} | {r['txt_norm']:10.4f} | {ratio:14.4f}")

    # Variance profile
    print(f"\n--- Activation variance at t={t_mid} ---")
    print(f"{'Block':>6} | {'Img Var':>10} | {'Txt Var':>10} | {'Ratio img/txt':>14}")
    for b in key_blocks:
        if b in records and t_mid in records[b]:
            r = records[b][t_mid]
            ratio = r['img_var'] / (r['txt_var'] + 1e-8)
            print(f"  {b:4d} | {r['img_var']:10.4f} | {r['txt_var']:10.4f} | {ratio:14.4f}")

    # Timestep dependence of gates (at block 55 where collapse should be most dramatic)
    print(f"\n--- Gate values at block 55 across timesteps ---")
    if 55 in records:
        print(f"{'Timestep':>10} | {'ImgGatAttn':>10} | {'ImgGatMLP':>10} | {'TxtGatAttn':>10} | {'TxtGatMLP':>10}")
        for t in sorted(records[55].keys()):
            r = records[55][t]
            print(f"  {t:8.3f} | {r['img_gate_attn_mean']:10.4f} | {r['img_gate_mlp_mean']:10.4f} | "
                  f"{r['txt_gate_attn_mean']:10.4f} | {r['txt_gate_mlp_mean']:10.4f}")

    print("="*70 + "\n")


def main():
    transformer = load_model()
    capture = BlockActivationCapture(transformer)

    print(f"Running activation gate analysis across {len(TIMESTEPS)} timesteps...")
    run_experiments(transformer, capture)

    records = capture.records
    summarize(records)

    # Save raw data
    out_data = {str(b): {str(t): v for t, v in tv.items()} for b, tv in records.items()}
    with open(f"{OUT_DIR}/outputs/11_activation_gates.json", "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"Saved raw data: {OUT_DIR}/outputs/11_activation_gates.json")

    plot_results(records)
    print("Experiment 11 complete.")


if __name__ == "__main__":
    main()
