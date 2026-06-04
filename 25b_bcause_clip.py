"""
Experiment 25b: CLIP-based Factor Scoring for B-CAUSE Results

Reads saved images from experiment 25 (ablation25/) and computes:
  1. CLIP text-image similarity per factor (factor-specific semantic recovery)
  2. CLIP image-image similarity to clean (overall visual recovery, replaces pixel MSE)

Recovery score formula:
  score = (sim(hybrid, ref) - sim(corrupted, ref)) / (sim(clean, ref) - sim(corrupted, ref))
  where ref is either a text query (CLIP-T) or the clean image embedding (CLIP-I)

CLIP text queries are designed so that corruption REDUCES the score (clean > corrupted).
If clean - corrupted ≤ 0 (corruption had no effect), the factor is not CLIP-distinguishable.

Uses openai/clip-vit-base-patch32 on CPU (model is small enough).
"""

import os
import json
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from transformers import CLIPModel, CLIPProcessor

OUT_DIR = "/data/xun/github_mew/trans_tools"
IMG_DIR = f"{OUT_DIR}/figures/ablation25"
CLIP_MODEL = "openai/clip-vit-base-patch32"

FACTOR_ORDER = ['style', 'character', 'attribute', 'background', 'lighting']
SPLIT_BLOCKS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 59]

# Text queries: what the factor looks like when PRESENT (clean) vs ABSENT (corrupted)
CLIP_QUERIES = {
    'style':      ('anime illustration art style manga drawing',
                   'realistic photograph person'),
    'character':  ('young woman with long silver hair',
                   'old man with short dark hair'),
    'attribute':  ('red kimono Japanese traditional clothing dress',
                   'plain blue western casual shirt'),
    'background': ('bamboo forest trees nature outdoor',
                   'plain background indoor room'),
    'lighting':   ('golden sunset warm orange glow soft lighting',
                   'neutral flat cold blue light'),
}

FACTOR_LABELS = {
    'style':      'Style\n(anime illus)',
    'character':  'Character\n(woman+hair)',
    'attribute':  'Attr\n(red kimono)',
    'background': 'Background\n(bamboo)',
    'lighting':   'Lighting\n(golden)',
}


def load_clip(device='cpu'):
    print(f"Loading CLIP ({CLIP_MODEL})...")
    model = CLIPModel.from_pretrained(CLIP_MODEL).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    return model, processor


@torch.no_grad()
def img_embed(model, processor, img, device='cpu'):
    """Return L2-normalized CLIP image embedding."""
    inputs = processor(images=img, return_tensors='pt').to(device)
    feat = model.get_image_features(**inputs)
    return F.normalize(feat, dim=-1)


@torch.no_grad()
def txt_embed(model, processor, text, device='cpu'):
    """Return L2-normalized CLIP text embedding."""
    inputs = processor(text=[text], return_tensors='pt', padding=True, truncation=True).to(device)
    feat = model.get_text_features(**inputs)
    return F.normalize(feat, dim=-1)


def cosine(a, b):
    return float((a * b).sum())


MIN_DELTA = 0.005  # factors with |clean-corr| < this are non-discriminative


def recovery(hybrid_sim, clean_sim, corr_sim):
    """
    Clipped recovery score in [0, 1].
    Returns None if delta too small (metric non-discriminative) or delta is negative
    (corrupted is MORE similar to query than clean — semantically inverted, discard).
    """
    denom = clean_sim - corr_sim
    if abs(denom) < MIN_DELTA:
        return None  # below noise floor
    if denom < 0:
        return None  # corruption moved score in wrong direction; metric unreliable
    return float(np.clip((hybrid_sim - corr_sim) / denom, 0.0, 1.0))


def load_img(path):
    return Image.open(path).convert('RGB')


def main():
    device = 'cpu'
    model, processor = load_clip(device)

    print(f"\nLoading clean image...")
    clean_img = load_img(f"{IMG_DIR}/clean.png")
    clean_ie = img_embed(model, processor, clean_img, device)

    # Pre-embed all text queries
    print("Pre-embedding text queries...")
    text_embs = {}  # factor → (pos_emb, neg_emb)
    for factor, (pos_q, neg_q) in CLIP_QUERIES.items():
        pos_e = txt_embed(model, processor, pos_q, device)
        neg_e = txt_embed(model, processor, neg_q, device)
        text_embs[factor] = (pos_e, neg_e)
        clean_pos = cosine(clean_ie, pos_e)
        clean_neg = cosine(clean_ie, neg_e)
        print(f"  {factor:12s}: CLIP-T clean={clean_pos:.4f}  neg_q={clean_neg:.4f}  "
              f"delta={clean_pos-clean_neg:.4f}")

    # Accumulators
    clip_t_scores = {f: {} for f in FACTOR_ORDER}   # text-image recovery
    clip_i_scores = {f: {} for f in FACTOR_ORDER}   # image-image recovery

    # Baseline metrics for each factor's corrupted image
    corr_clip_t = {}
    corr_clip_i = {}

    print("\nComputing CLIP scores...")
    for factor in FACTOR_ORDER:
        print(f"\n  Factor: {factor}")
        corr_img = load_img(f"{IMG_DIR}/corrupted_{factor}.png")
        corr_ie = img_embed(model, processor, corr_img, device)

        pos_e, neg_e = text_embs[factor]
        # Use positive-query text similarity as the main metric
        # (higher = factor more present in image)
        clean_sim_t = cosine(clean_ie, pos_e)
        corr_sim_t  = cosine(corr_ie,  pos_e)
        clean_sim_i = cosine(clean_ie, clean_ie)  # = 1.0
        corr_sim_i  = cosine(corr_ie,  clean_ie)

        corr_clip_t[factor] = corr_sim_t
        corr_clip_i[factor] = corr_sim_i

        delta_t = clean_sim_t - corr_sim_t
        delta_i = clean_sim_i - corr_sim_i
        print(f"    CLIP-T: clean={clean_sim_t:.4f} corr={corr_sim_t:.4f} delta={delta_t:.4f}")
        print(f"    CLIP-I: clean={clean_sim_i:.4f} corr={corr_sim_i:.4f} delta={delta_i:.4f}")

        for split_b in SPLIT_BLOCKS:
            path = f"{IMG_DIR}/hybrid_{factor}_blk{split_b:02d}.png"
            if not os.path.exists(path):
                print(f"      blk{split_b:2d}: MISSING {path}")
                continue
            hyb_img = load_img(path)
            hyb_ie = img_embed(model, processor, hyb_img, device)

            hyb_sim_t = cosine(hyb_ie, pos_e)
            hyb_sim_i = cosine(hyb_ie, clean_ie)

            r_t = recovery(hyb_sim_t, clean_sim_t, corr_sim_t)
            r_i = recovery(hyb_sim_i, clean_sim_i, corr_sim_i)

            clip_t_scores[factor][split_b] = r_t if r_t is not None else 0.0
            clip_i_scores[factor][split_b] = r_i if r_i is not None else 0.0
            print(f"      blk{split_b:2d}: CLIP-T={r_t:.3f}  CLIP-I={r_i:.3f}" if r_t is not None
                  else f"      blk{split_b:2d}: CLIP-T=n/a  CLIP-I={r_i:.3f}")

    # === Summary table ===
    for metric_name, scores in [('CLIP-T (text-image)', clip_t_scores),
                                  ('CLIP-I (image-image)', clip_i_scores)]:
        print(f"\n{'='*80}")
        print(f"B-CAUSE RESULTS: {metric_name}")
        print(f"{'='*80}")
        print(f"\n{'Split→':>12}", end="")
        for b in SPLIT_BLOCKS:
            print(f"  {b:3d}", end="")
        print()
        print("-" * (12 + 5 * len(SPLIT_BLOCKS)))
        for factor in FACTOR_ORDER:
            print(f"{factor:12s}", end="")
            for b in SPLIT_BLOCKS:
                s = scores[factor].get(b, 0.0)
                print(f"  {s:.2f}", end="")
            print()

        print(f"\nEncoding block (first split where score > 0.5):")
        for factor in FACTOR_ORDER:
            enc_b = next((b for b in SPLIT_BLOCKS if scores[factor].get(b, 0.0) > 0.5), None)
            enc_str = f"block {enc_b}" if enc_b is not None else "never recovered"
            print(f"  {factor:12s}: {enc_str}")

    # === Plots ===
    # Load pixel MSE scores from exp 25
    mse_scores = {f: {} for f in FACTOR_ORDER}
    bcause_path = f"{OUT_DIR}/outputs/25_bcause.json"
    if os.path.exists(bcause_path):
        with open(bcause_path) as f:
            old = json.load(f)
        for factor in FACTOR_ORDER:
            for b in SPLIT_BLOCKS:
                mse_scores[factor][b] = old['scores'].get(factor, {}).get(str(b), 0.0)

    plot_heatmap(clip_t_scores, 'CLIP-T (text-image)', '25b_bcause_clip_t_heatmap.png',
                 note='n/a = delta<0.005 or delta<0 (non-discriminative)')
    plot_heatmap(clip_i_scores, 'CLIP-I (image-image)', '25b_bcause_clip_i_heatmap.png')
    plot_curves(clip_t_scores, clip_i_scores, mse_scores)

    def safe_val(v):
        return float(v) if v is not None else None

    results = {
        'clip_model': CLIP_MODEL,
        'clip_queries': {f: list(q) for f, q in CLIP_QUERIES.items()},
        'split_blocks': SPLIT_BLOCKS,
        'min_delta_threshold': MIN_DELTA,
        'clip_t_scores': {f: {str(b): safe_val(s) for b, s in bs.items()} for f, bs in clip_t_scores.items()},
        'clip_i_scores': {f: {str(b): safe_val(s) for b, s in bs.items()} for f, bs in clip_i_scores.items()},
        'encoding_blocks_clip_t': {
            f: next((b for b in SPLIT_BLOCKS if (clip_t_scores[f].get(b) or 0) > 0.5), None)
            for f in FACTOR_ORDER
        },
        'encoding_blocks_clip_i': {
            f: next((b for b in SPLIT_BLOCKS if (clip_i_scores[f].get(b) or 0) > 0.5), None)
            for f in FACTOR_ORDER
        },
    }
    out_path = f"{OUT_DIR}/outputs/25b_bcause_clip.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_path}")
    print("Experiment 25b complete.")


def plot_heatmap(scores, metric_label, filename, note=''):
    n_f = len(FACTOR_ORDER)
    n_b = len(SPLIT_BLOCKS)
    matrix = np.full((n_f, n_b), np.nan)
    for fi, f in enumerate(FACTOR_ORDER):
        for bi, b in enumerate(SPLIT_BLOCKS):
            v = scores[f].get(b)
            if v is not None:
                matrix[fi, bi] = v

    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad(color='#cccccc')  # grey for n/a

    fig, ax = plt.subplots(figsize=(16, 5))
    im = ax.imshow(matrix, cmap=cmap, aspect='auto', vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, label='Recovery score (1=full, 0=none)')

    ax.set_xticks(range(n_b))
    ax.set_xticklabels([str(b) for b in SPLIT_BLOCKS])
    ax.set_yticks(range(n_f))
    ax.set_yticklabels([FACTOR_LABELS[f] for f in FACTOR_ORDER], fontsize=9)
    ax.set_xlabel('Split block  (corrupted text → clean text after this block)', fontsize=10)
    subtitle = f'  [{note}]' if note else ''
    ax.set_title(
        f'Experiment 25b: B-CAUSE Factor Attribution ({metric_label}){subtitle}\n'
        'Score = how much factor recovers when clean txt restored from split_block+1\n'
        'GREEN = encoded in late blocks;  RED = encoded in early blocks;  GREY = non-discriminative',
        fontsize=9, fontweight='bold'
    )

    for fi in range(n_f):
        for bi in range(n_b):
            val = matrix[fi, bi]
            if np.isnan(val):
                ax.text(bi, fi, 'n/a', ha='center', va='center', fontsize=6, color='#555555')
            else:
                ax.text(bi, fi, f'{val:.2f}', ha='center', va='center',
                        fontsize=7, color='black' if 0.15 < val < 0.85 else 'white')

    plt.tight_layout()
    path = f"{OUT_DIR}/figures/{filename}"
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def plot_curves(clip_t_scores, clip_i_scores, mse_scores=None):
    colors = {'style': 'blue', 'character': 'red', 'attribute': 'orange',
              'background': 'green', 'lighting': 'purple'}

    n_panels = 3 if mse_scores else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(n_panels * 9, 7))
    fig.suptitle('Experiment 25b: B-CAUSE Factor Recovery — Three Metrics\n'
                 'All use txt-swap (corrupted→clean at split_block)',
                 fontsize=12, fontweight='bold')

    panels = [
        (axes[0], clip_t_scores, 'CLIP-T: Text-Image Similarity\n(factor-specific query; grey=non-discriminative)'),
        (axes[1], clip_i_scores, 'CLIP-I: Image-Image Cosine to Clean\n(overall visual recovery)'),
    ]
    if mse_scores:
        panels.append((axes[2], mse_scores, 'Pixel MSE Recovery\n(1 - MSE_hybrid/MSE_corr, from exp 25)'))

    for ax, scores, title in panels:
        for factor in FACTOR_ORDER:
            vals_x, vals_y = [], []
            for b in SPLIT_BLOCKS:
                v = scores[factor].get(b)
                if v is not None:
                    vals_x.append(b)
                    vals_y.append(v)
            if vals_x:
                ax.plot(vals_x, vals_y, '-o', lw=2, ms=7, color=colors[factor], label=factor)

        ax.axhline(0.5, color='gray', ls='--', lw=1.2, alpha=0.5, label='50% threshold')
        ax.set_xlabel('Split block (corrupted→clean switch point)', fontsize=11)
        ax.set_ylabel('Recovery score', fontsize=11)
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(-2, 62)

        for factor in FACTOR_ORDER:
            for b in SPLIT_BLOCKS:
                v = scores[factor].get(b)
                if v is not None and v > 0.5:
                    ax.axvline(b, color=colors[factor], alpha=0.18, ls='--')
                    ax.text(b, 0.52, f'{factor[:4]}', fontsize=7,
                            color=colors[factor], ha='center', va='bottom')
                    break

    plt.tight_layout()
    path = f"{OUT_DIR}/figures/25b_bcause_clip_curves.png"
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
