"""
Experiment 16: MLP Neuron Activation Sparsity

For LoRA design — especially whether sparse/structured LoRA works:
  - What fraction of MLP neurons are "dead" (near-zero activation)?
  - Which neurons activate most/least across prompts?
  - Is there a "core set" of neurons that always fire?

Sparsity > 90% → SparseLoRA / pruning is viable
Sparsity < 50% → standard dense LoRA needed

Also: cross-prompt neuron consistency:
  Do the same neurons activate across different prompts? → if yes, they're "feature neurons"
  If no → the neuron assignments are prompt-specific.

For character LoRA: we want to target "character-consistent" neurons.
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
from diffusers.models.activations import GEGLU, GELU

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
N_PROMPTS = 6  # Number of different text embeddings to compare


class NeuronActivationCapture:
    """Captures intermediate MLP activations to measure sparsity."""

    def __init__(self, transformer):
        self.transformer = transformer
        self._hooks = []
        # Per-block per-run: mean activation per neuron
        self.img_mlp_acts = {}   # {block: list of [neurons] per run}
        self.txt_mlp_acts = {}

    def register_hooks(self):
        for i, block in enumerate(self.transformer.transformer_blocks):
            self.img_mlp_acts[i] = []
            self.txt_mlp_acts[i] = []

            # Hook the first sub-layer of FeedForward (before GELU)
            # FeedForward.net is a list of [GELU/GEGLU/..., dropout, Linear]
            # or [proj_in, act, proj_out] depending on version
            def make_img_hook(idx):
                def hook(module, inp, out):
                    # out: [B, seq, intermediate_dim] (before or after gating)
                    act = out.float().abs()  # [B, seq, dim]
                    # Mean over batch and sequence
                    mean_act = act.mean(dim=(0, 1))  # [intermediate_dim]
                    self.img_mlp_acts[idx].append(mean_act.cpu())
                return hook

            def make_txt_hook(idx):
                def hook(module, inp, out):
                    act = out.float().abs()
                    mean_act = act.mean(dim=(0, 1))
                    self.txt_mlp_acts[idx].append(mean_act.cpu())
                return hook

            # Try to hook the activation layer in FeedForward
            if hasattr(block.img_mlp, 'net'):
                # net[0] is typically GELU or GEGLU
                for layer_idx, layer in enumerate(block.img_mlp.net):
                    if isinstance(layer, (GEGLU, GELU)):
                        h = layer.register_forward_hook(make_img_hook(i))
                        self._hooks.append(h)
                        break
                    elif hasattr(layer, 'proj'):  # GEGLU has .proj
                        h = layer.register_forward_hook(make_img_hook(i))
                        self._hooks.append(h)
                        break
                else:
                    # fallback: hook first layer of net
                    if len(block.img_mlp.net) > 0:
                        h = block.img_mlp.net[0].register_forward_hook(make_img_hook(i))
                        self._hooks.append(h)

            if hasattr(block.txt_mlp, 'net'):
                for layer_idx, layer in enumerate(block.txt_mlp.net):
                    if isinstance(layer, (GEGLU, GELU)):
                        h = layer.register_forward_hook(make_txt_hook(i))
                        self._hooks.append(h)
                        break
                    elif hasattr(layer, 'proj'):
                        h = layer.register_forward_hook(make_txt_hook(i))
                        self._hooks.append(h)
                        break
                else:
                    if len(block.txt_mlp.net) > 0:
                        h = block.txt_mlp.net[0].register_forward_hook(make_txt_hook(i))
                        self._hooks.append(h)

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def clear_runs(self):
        for i in self.img_mlp_acts:
            self.img_mlp_acts[i] = []
        for i in self.txt_mlp_acts:
            self.txt_mlp_acts[i] = []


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
    print("Loading transformer...")
    transformer = QwenImageTransformer2DModel.from_pretrained(
        MODEL_PATH, subfolder="transformer", torch_dtype=DTYPE
    )
    sd = load_file(CKPT_PATH)
    transformer.load_state_dict(sd, strict=False)
    transformer = transformer.to(DEVICE).eval()
    return transformer


def analyze_sparsity(acts_list):
    """
    Compute sparsity and consistency metrics from multiple runs.
    acts_list: list of [n_neurons] tensors (one per run)
    """
    if not acts_list:
        return {}

    stacked = torch.stack(acts_list, dim=0)  # [n_runs, n_neurons]
    n_runs, n_neurons = stacked.shape

    # Sparsity: fraction of neurons with mean activation < threshold
    thresholds = [0.01, 0.05, 0.1]
    max_act = stacked.max()

    sparsity = {}
    for thr in thresholds:
        dead_frac = (stacked.mean(0) < thr * max_act).float().mean().item()
        sparsity[f'dead_frac_{thr}'] = dead_frac

    # Consistency: for each neuron, how consistent is it across prompts?
    # Coefficient of variation across runs
    mean_across_runs = stacked.mean(0)  # [n_neurons]
    std_across_runs = stacked.std(0)    # [n_neurons]
    cv = (std_across_runs / (mean_across_runs + 1e-8)).mean().item()  # lower = more consistent

    # Top-k neuron coverage: what fraction of neurons carry 90% of activation?
    total_act = stacked.mean(0)  # mean across runs
    sorted_act = total_act.sort(descending=True)[0]
    cumulative = sorted_act.cumsum(0) / (sorted_act.sum() + 1e-8)
    rank_90 = (cumulative < 0.90).sum().item() + 1
    rank_95 = (cumulative < 0.95).sum().item() + 1
    rank_99 = (cumulative < 0.99).sum().item() + 1

    return {
        **sparsity,
        'consistency_cv': cv,  # lower = more consistent across prompts
        'rank_90_frac': rank_90 / n_neurons,   # fraction of neurons carrying 90% signal
        'rank_95_frac': rank_95 / n_neurons,
        'rank_99_frac': rank_99 / n_neurons,
        'n_neurons': n_neurons,
        'rank_90': rank_90,
        'rank_95': rank_95,
        'rank_99': rank_99,
    }


def run_sparsity_analysis(transformer, capture):
    capture.register_hooks()
    capture.clear_runs()

    for run_idx in range(N_PROMPTS):
        txt_seed = 100 + run_idx * 73
        inputs = make_fake_inputs(img_seed=10, txt_seed=txt_seed, t=TIMESTEP)
        with torch.no_grad():
            transformer(**inputs)

    capture.remove_hooks()

    # Analyze per block
    results = {}
    for b in range(NUM_BLOCKS):
        img_stats = analyze_sparsity(capture.img_mlp_acts.get(b, []))
        txt_stats = analyze_sparsity(capture.txt_mlp_acts.get(b, []))
        results[b] = {'img': img_stats, 'txt': txt_stats}

    return results


def plot_sparsity(results):
    blocks = sorted(results.keys())

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Experiment 16: MLP Neuron Activation Sparsity\n(ptv03-qwen-image-260202)',
                 fontsize=13, fontweight='bold')

    # Dead neuron fraction
    ax = axes[0, 0]
    img_dead = [results[b]['img'].get('dead_frac_0.05', 0) for b in blocks]
    txt_dead = [results[b]['txt'].get('dead_frac_0.05', 0) for b in blocks]
    ax.plot(blocks, img_dead, color='blue', label='img_mlp', lw=2)
    ax.plot(blocks, txt_dead, color='red', label='txt_mlp', lw=2)
    ax.set_title('Dead Neuron Fraction (|act| < 5% max)', fontweight='bold')
    ax.set_xlabel('Block')
    ax.set_ylabel('Fraction dead')
    ax.legend()
    ax.axvspan(55, 59, alpha=0.1, color='red')
    ax.grid(alpha=0.25)

    # Top-neuron coverage
    ax = axes[0, 1]
    img_r90 = [results[b]['img'].get('rank_90_frac', 0) for b in blocks]
    txt_r90 = [results[b]['txt'].get('rank_90_frac', 0) for b in blocks]
    ax.plot(blocks, img_r90, color='blue', label='img_mlp (90% signal)', lw=2)
    ax.plot(blocks, txt_r90, color='red', label='txt_mlp (90% signal)', lw=2)
    ax.set_title('Fraction of Neurons Carrying 90% Signal', fontweight='bold')
    ax.set_xlabel('Block')
    ax.set_ylabel('Fraction of neurons')
    ax.legend()
    ax.axvspan(55, 59, alpha=0.1, color='red')
    ax.grid(alpha=0.25)

    # Cross-prompt consistency (CV)
    ax = axes[0, 2]
    img_cv = [results[b]['img'].get('consistency_cv', 0) for b in blocks]
    txt_cv = [results[b]['txt'].get('consistency_cv', 0) for b in blocks]
    ax.plot(blocks, img_cv, color='blue', label='img_mlp', lw=2)
    ax.plot(blocks, txt_cv, color='red', label='txt_mlp', lw=2)
    ax.set_title('Cross-Prompt Variability (CV, lower=more consistent)', fontweight='bold')
    ax.set_xlabel('Block')
    ax.set_ylabel('Coefficient of variation')
    ax.legend()
    ax.axvspan(55, 59, alpha=0.1, color='red')
    ax.grid(alpha=0.25)

    # Rank-95% for img
    ax = axes[1, 0]
    img_r95 = [results[b]['img'].get('rank_95', 0) for b in blocks]
    img_r99 = [results[b]['img'].get('rank_99', 0) for b in blocks]
    img_nn = [results[b]['img'].get('n_neurons', 0) for b in blocks]
    ax.plot(blocks, [r/n if n > 0 else 0 for r, n in zip(img_r95, img_nn)],
            color='blue', label='rank-95%', lw=2)
    ax.plot(blocks, [r/n if n > 0 else 0 for r, n in zip(img_r99, img_nn)],
            color='navy', label='rank-99%', lw=2, linestyle='--')
    ax.axhline(0.25, color='k', lw=1, linestyle=':', label='25% of neurons')
    ax.set_title('Img MLP: Fraction of Neurons Carrying 95%/99% Signal', fontweight='bold')
    ax.set_xlabel('Block')
    ax.set_ylabel('Fraction')
    ax.legend()
    ax.axvspan(55, 59, alpha=0.1, color='red')
    ax.grid(alpha=0.25)

    # Absolute rank values
    ax = axes[1, 1]
    ax.plot(blocks, img_r95, color='blue', label='img 95%', lw=2)
    ax.plot(blocks, img_r99, color='navy', label='img 99%', lw=2, linestyle='--')
    txt_r95 = [results[b]['txt'].get('rank_95', 0) for b in blocks]
    txt_r99 = [results[b]['txt'].get('rank_99', 0) for b in blocks]
    ax.plot(blocks, txt_r95, color='red', label='txt 95%', lw=2)
    ax.plot(blocks, txt_r99, color='darkred', label='txt 99%', lw=2, linestyle='--')
    ax.set_title('Absolute Rank of MLP Activations', fontweight='bold')
    ax.set_xlabel('Block')
    ax.set_ylabel('Number of neurons')
    ax.legend()
    ax.axvspan(55, 59, alpha=0.1, color='red')
    ax.grid(alpha=0.25)

    # Dead fraction img 0.01 vs 0.1 thresholds
    ax = axes[1, 2]
    img_d01 = [results[b]['img'].get('dead_frac_0.01', 0) for b in blocks]
    img_d05 = [results[b]['img'].get('dead_frac_0.05', 0) for b in blocks]
    img_d10 = [results[b]['img'].get('dead_frac_0.1', 0) for b in blocks]
    ax.fill_between(blocks, img_d10, img_d01, alpha=0.3, color='blue')
    ax.plot(blocks, img_d01, color='blue', label='thr=1%', lw=1.5)
    ax.plot(blocks, img_d05, color='cornflowerblue', label='thr=5%', lw=1.5)
    ax.plot(blocks, img_d10, color='navy', label='thr=10%', lw=1.5)
    ax.set_title('Img MLP Dead Neuron Fraction by Threshold', fontweight='bold')
    ax.set_xlabel('Block')
    ax.set_ylabel('Fraction dead')
    ax.legend()
    ax.axvspan(55, 59, alpha=0.1, color='red')
    ax.grid(alpha=0.25)

    plt.tight_layout()
    path = f"{OUT_DIR}/figures/16_mlp_sparsity.png"
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def summarize(results):
    blocks = sorted(results.keys())
    print("\n" + "="*75)
    print("EXPERIMENT 16: MLP NEURON SPARSITY SUMMARY")
    print("="*75)
    print(f"\n{'Blk':>4} | {'ImgDead5%':>9} | {'ImgRk95%':>8} | {'ImgCons':>7} | "
          f"{'TxtDead5%':>9} | {'TxtRk95%':>8} | {'TxtCons':>7}")
    print("-"*70)
    key_blocks = [0, 5, 10, 20, 30, 40, 45, 50, 55, 57, 58, 59]
    for b in key_blocks:
        if b in results:
            r = results[b]
            img = r['img']
            txt = r['txt']
            nn_img = img.get('n_neurons', 1)
            nn_txt = txt.get('n_neurons', 1)
            print(f"  {b:3d} | {img.get('dead_frac_0.05', 0):9.3f} | "
                  f"{img.get('rank_95', 0)/nn_img:8.3f} | "
                  f"{img.get('consistency_cv', 0):7.3f} | "
                  f"{txt.get('dead_frac_0.05', 0):9.3f} | "
                  f"{txt.get('rank_95', 0)/nn_txt:8.3f} | "
                  f"{txt.get('consistency_cv', 0):7.3f}")
    print("="*75)


def main():
    transformer = load_model()

    # First check what FeedForward structure looks like
    sample_block = transformer.transformer_blocks[0]
    print(f"FeedForward structure: {sample_block.img_mlp}")
    if hasattr(sample_block.img_mlp, 'net'):
        print(f"net layers: {[(i, type(l).__name__) for i, l in enumerate(sample_block.img_mlp.net)]}")

    capture = NeuronActivationCapture(transformer)
    print(f"Running MLP neuron sparsity analysis across {N_PROMPTS} prompts...")
    results = run_sparsity_analysis(transformer, capture)

    summarize(results)
    plot_sparsity(results)

    save_data = {str(b): {k: {sk: float(sv) for sk, sv in stats.items()}
                           for k, stats in block_res.items()}
                 for b, block_res in results.items()}
    with open(f"{OUT_DIR}/outputs/16_mlp_sparsity.json", "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"Saved: {OUT_DIR}/outputs/16_mlp_sparsity.json")
    print("Experiment 16 complete.")


if __name__ == "__main__":
    main()
