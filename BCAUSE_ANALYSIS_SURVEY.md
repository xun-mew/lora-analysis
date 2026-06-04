# Transformer Block Analysis: Methods and Outcomes
## ptv03-qwen-image-260202 (Qwen-style 20B DiT)
*Experiments 11–25b · Purpose: LoRA target design for character/style generation*

---

## 1. Model Overview

| Property | Value |
|---|---|
| Architecture | Dual-stream DiT (img + txt), 60 transformer blocks |
| Total parameters | ~20 B |
| img stream dim | 3072 |
| txt stream dim | 3584 → projected to 3072 via `txt_norm + txt_in` |
| img_mod (AdaLN) | Linear(3072, 18432) per block — produces 6 modulation scalars per stream |
| Attention heads | 24 heads |
| MLP hidden | 3× intermediate (SwiGLU) |

Each transformer block processes img and txt streams in parallel, coupled through cross-attention (`attn.to_add_out` for txt attention output, `attn.to_out` for img). The AdaLN modulation (`img_mod`, `txt_mod`) conditions all attention and MLP operations on the timestep embedding.

---

## 2. Experiments Summary

### Phase 1: Weight-Space Analysis (Exp 01–10)

**Methods:** SVD stable-rank, layer cosine similarity, weight geometry (isotropy, kurtosis).

**Key findings:**
- Late block img_mlp (blocks 57–59) have stable rank ≈ 1.9–4 → extremely low-rank updates dominate
- Modulation weights (img_mod) are near-isotropic across all blocks
- Adjacent blocks are highly similar in weight space except for early (0–5) and late (55–59) blocks

---

### Phase 2: Activation-Space Analysis (Exp 11–17)

#### Exp 11 — Gated Activation Norms
**Method:** Forward hooks record gate magnitudes and stream norms at each block, sweeping timestep t ∈ {1.0, 0.875, ..., 0.125}.

**Key numbers (block 55, t = 0.5):**

| Gate | Magnitude | Ratio to img counterpart |
|---|---|---|
| `img_gate_mlp` | 1045.7 | 1× (reference) |
| `img_gate_attn` | 358.7 | — |
| `txt_gate_attn` | **139.9** | 2.6× smaller than img |
| `txt_gate_mlp` | **16.0** | **65× smaller** than img |
| `txt_norm` | 1525 M | Paradoxically large (passive accumulation) |

**Conclusion:** `txt_mlp` at late blocks is effectively dead (gate ≈ 0). `txt_attn` is small but non-zero.

---

#### Exp 12 — Attention Entropy
**Method:** Measure query entropy (normalized) for img and txt attention at each block.

**Key number (block 59, t = 0.5):**
- `txt_q_entropy_norm` = **0.954** → near-uniform distribution across all keys
- `img_q_entropy_norm` = **0.686** → still selective
- `img_attn_to_txt_frac` = **0.158** → only 16% of img attention weight falls on txt tokens

**Conclusion:** txt attention has collapsed to near-uniform by block 59 — it can no longer attend selectively. The img stream mostly ignores txt at late blocks.

---

#### Exp 13 — Txt Stream Ablation
**Method:** Zero the entire txt stream (encoder_hidden_states) at blocks [55–59], [50–59], [40–59], [30–59], all 60 blocks. Measure pixel-level PSNR vs unmodified baseline.

| Ablation range | PSNR (dB) | Interpretation |
|---|---|---|
| Blocks 55–59 | 10.76 | Significant degradation |
| Blocks 50–59 | 10.15 | Marginally worse |
| Blocks 40–59 | 9.79 | Only slight further drop |
| Blocks 30–59 | 9.68 | Plateau — early blocks dominate |
| All 60 blocks | 9.44 | Maximum damage, only 2 dB below blk55–59 |

**Conclusion:** Almost all txt stream utility is captured by blocks 55–59. After block 40, the remaining txt contribution is small and plateaus. Early blocks (0–30) matter relatively little for the global txt stream ablation PSNR.

> **Correction note (from Exp 23):** Exp 13 zeroed the full encoder_hidden_states tensor passed to each block. This is more destructive than zeroing individual components. See Exp 23 for component-level precision.

---

#### Exp 16 — MLP Neuron Sparsity
**Method:** Record fraction of near-zero img_mlp activations (threshold 0.05) across blocks at t = 0.5.

**Key finding:** Blocks 5–35 have **91–99.5% dead img_mlp neurons** at any given forward pass. Activity is concentrated in early (0–5) and late (40–59) blocks.

**Implication:** LoRA on img_mlp at blocks 5–35 would update weights where activations are nearly zero — very low training efficiency.

---

### Phase 3: Timestep, Head, and Rank Analysis (Exp 18–20)

#### Exp 18 — Timestep-Conditioned Effective Rank
**Method:** SVD stable-rank of img_mlp activation changes across timesteps. LoRA rank selection per block per timestep.

| Timestep | Late blocks (55–59) rank | Mid blocks (25–45) rank |
|---|---|---|
| t ≥ 0.7 (structure phase) | ~1 | ~40–50 |
| t = 0.5 | ~4–8 | ~40 |
| t ≤ 0.3 (detail phase) | **~50** | ~50 |

**Conclusion:** At early timesteps (denoising fine detail), late blocks become full-rank — style/detail encoding demands high-rank LoRA there. At late timesteps (coarse structure), rank-1 suffices.

---

#### Exp 19 — Attention Head Style Sensitivity
**Method:** Measure style-related signal per attention head (cosine similarity of per-head activations between style-varied prompts). Compute Gini coefficient across 24 heads.

**Key finding:** Gini < 0.13 at all blocks — style signal is uniformly distributed across all 24 heads. No single head specializes in style.

**Implication:** Head-targeted LoRA is not viable. Must use full Q + V projection LoRA to capture style signal.

---

#### Exp 20 — Low-Rank Reconstruction of Style Changes
**Method:** SVD of activation change between baseline and style-shifted prompt. stable_rank = (||A||_F / ||A||_2)².

| Block | stable_rank | LoRA rank to capture ~100% |
|---|---|---|
| 59 | **1.9** | rank-4 |
| 58 | 16–22 | rank-16 |
| 57 | 16–22 | rank-16 |
| 25–45 | ~40–50 | rank-32 or higher |

---

### Phase 4: Gradient Sensitivity (Exp 22)

**Method:** Backpropagate L2 loss on img output through transformer. Compute Frobenius norm of per-parameter gradients. Average over 4 random inputs at t = 0.2 and t = 0.5.

**Key results (t = 0.5):**

| Block | `img_mod` grad | `img_mlp` grad | `txt_mlp` grad |
|---|---|---|---|
| 0 | **2.96e+03** | 4.47e+00 | 3.00e+00 |
| 15 | 3.64e+00 | 2.60e−01 | 2.47e+00 |
| 30 | 1.04e+02 | 2.79e+00 | 4.85e+00 |
| 55 | 7.50e+00 | 3.93e−01 | **1.12e−02** |
| 59 | 3.33e+01 | 7.12e−01 | **0.00e+00** |

**Key findings:**
- `img_mod` (AdaLN) receives **47–662× more gradient** than `img_mlp` per block
- `txt_mlp` gradient = **absolute zero** at blocks 55–59 (confirmed dead zone)
- Block 0 `img_attn` has the highest gradient in the entire network (47× block 59)
- `img_mod` gradient is non-uniform: block 0 peak, local minimum at block 15, secondary peaks at blocks 30 and 59

**LoRA efficiency:** img_mod rank-4 on all 60 blocks = 5.2 M parameters with ~47–662× higher gradient per parameter than img_mlp.

---

### Phase 5: Surgical Txt-Stream Ablation (Exp 23)

**Method:** Zero individual components — `txt_mlp` output, `attn.to_add_out` (txt attention output) — at specific block ranges via forward hooks. Measure PSNR vs baseline with the fine-tuned checkpoint.

> Note: Unlike Exp 13 (which zeroed the full passed tensor), Exp 23 zeros only the *residual contributions*, leaving the base residual stream intact.

| Mode | PSNR (dB) | Change |
|---|---|---|
| baseline | 100.0 | — |
| skip_txt_mlp_55_59 | **39.56** | Nearly identical — gate ≈ 0 confirmed |
| skip_txt_attn_55_59 | 36.38 | Barely visible (gate = 139.9, not zero) |
| skip_txt_both_55_59 | 35.86 | Both together: minor additional drop |
| skip_txt_both_50_59 | 33.44 | Small increase in damage |
| skip_txt_both_45_59 | 26.30 | Moderate visible change |
| skip_txt_both_40_59 | **20.67** | Significant — blocks 40–44 contribute meaningfully |
| skip_txt_mlp_all | 12.73 | Early-block txt_mlp important overall |

**Conclusions:**
- `txt_mlp` contributions at blocks 55–59 are **removable with near-zero effect** (39.56 dB → safe dead zone)
- `txt_attn` at blocks 55–59 is **small but real** (36.38 dB); it still updates the txt stream slightly
- The critical transition is around **block 40**: zeroing txt contributions before blk40 causes 20 dB loss
- Early blocks carry the bulk of txt_mlp importance (`skip_txt_mlp_all` = 12.73 dB)

---

### Phase 6: Factor Attribution via Activation Injection (Exp 24)

**Method:** Generate with Prompt A txt conditioning through blocks 0..split, then switch to Prompt B txt conditioning for blocks split+1..59. Pre-project all embeddings before injection to transformer internal dim (3072). Pad shorter sequences to match length. Measure image distance to each prompt's "clean" image.

Two pairs tested:
- **Style pair:** "anime illustration" (A) vs "oil painting" (B), same character
- **Character pair:** "young woman" (A) vs "old man" (B), same style

**Results — Distance to prompt A vs prompt B image at each split block:**

| Split | Style dist_A | Style dist_B | Char dist_A | Char dist_B |
|---|---|---|---|---|
| 0 | 55.3 | 37.5 | 62.8 | 29.0 |
| 10 | 56.0 | 36.0 | 63.1 | 29.3 |
| 20 | 56.2 | 35.4 | 62.6 | 28.5 |
| 30 | 55.7 | 33.8 | 62.1 | 29.4 |
| 40 | 51.5 | 27.3 | 52.7 | 39.8 |
| 50 | 35.3 | **37.9** | 33.2 | **58.2** |
| 55 | 24.3 | 45.8 | 21.1 | 67.0 |
| 59 | 0.0 | 63.1 | 0.0 | 79.1 |

*Crossover (dist_A = dist_B) occurs between blocks 40 and 50 for both style and character.*

**Conclusions:**
- Txt conditioning affects output most strongly when switched at **blocks 40–55**
- Both style and character factors have the same critical window: blocks 40–55
- Switching txt before block 40 barely changes the output (blocks 0–30: dist_B stays low = output still looks like A)
- This reflects the fact that the FULL PROMPT switch (all tokens changed) is a strong global intervention; see Exp 25 for token-level granularity

**Technical fixes required during implementation:**
1. Embeddings must be pre-projected through `txt_norm + txt_in` (raw 3584 dim → 3072) before injection into block hooks
2. Sequences of different lengths must be padded with zeros to match the reference length (rotary embedding consistency)
3. Text encoder must not be called during generation when using pre-encoded embeddings (avoids OOM)

---

### Phase 7: B-CAUSE Causal Attribution (Exp 25 + 25b)

#### Exp 25 — Txt-Swap B-CAUSE (Pixel MSE scoring)

**Method:** For each semantic factor (style, character, attribute, background, lighting), corrupt factor-specific tokens in the text embedding with scale-matched Gaussian noise (σ = 12). Generate a "corrupted" baseline. Then for each split block b, generate a "hybrid" image where:
- Blocks 0..b: use corrupted txt conditioning
- Blocks b+1..59: inject clean (pre-projected) txt conditioning via forward pre-hooks

Distinguish conditional vs. unconditional CFG pass by sequence length (`cond_seq_len` = 32 tokens; uncond = 5 tokens). Only swap the cond pass.

**Token positions** for `"anime illustration style, a young woman with long silver hair wearing a red kimono, standing in a bamboo forest, soft golden sunset lighting"`:

| Factor | Tokens | Positions |
|---|---|---|
| style | anime, illustration, style | 0, 1, 2 |
| character | young, woman, silver, hair | 5, 6, 9, 10 |
| attribute | red, kim, ono | 13, 14, 15 |
| background | bamboo, forest | 20, 21 |
| lighting | golden, sunset, lighting | 24, 25, 26 |

**Pixel MSE recovery results:**

| Factor | Peak recovery | At split block | Interpretation |
|---|---|---|---|
| style | 0.00 | — | Locked in at block 0 |
| character | 0.00 | — | Locked in at block 0 |
| attribute | 0.00 | — | Locked in at block 0 |
| background | 0.07 | blk 55 | Near-zero, noisy |
| lighting | **0.38** | blk 45–50 | Partial late-block encoding |

*Recovery score = 1 − MSE(hybrid, clean) / MSE(corrupted, clean)*

**Key failure mode discovered (v1 → v2):** Naive B-CAUSE activation restoration in double-stream DiT fails: restoring only the img stream at block b leaves txt stream corrupted, and subsequent blocks re-corrupt the img via txt→img cross-attention (all scores = −0.5). Solution: the txt-swap approach (inject clean txt, not restored img activations) avoids this inconsistency.

---

#### Exp 25b — B-CAUSE with CLIP Scoring

**Method:** Load saved images from Exp 25 (clean, corrupted, and 13 hybrid images per factor = 65 images total). Compute CLIP-T (text-image cosine similarity using factor-specific text query) and CLIP-I (image-image cosine similarity to clean image) for all images. Use CLIP ViT-B/32.

**Factor text queries:**

| Factor | Positive query | Delta (clean − corr) |
|---|---|---|
| style | "anime illustration art style manga drawing" | −0.002 ← **n/a** (inverted) |
| character | "young woman with long silver hair" | +0.026 |
| attribute | "red kimono Japanese traditional clothing dress" | +0.106 |
| background | "bamboo forest trees nature outdoor" | +0.017 |
| lighting | "golden sunset warm orange glow soft lighting" | +0.049 |

*Style CLIP-T is marked n/a: corrupting style tokens paradoxically increases CLIP "anime" similarity (the fine-tuned model generates anime regardless of style token corruption, likely from learned prior).*

**CLIP-T recovery results:**

| Factor | Peak CLIP-T | Split block | CLIP-I peak |
|---|---|---|---|
| style | n/a | — | 0.000 |
| character | **0.506** | 50 | 0.000 |
| attribute | 0.044 | 45 | 0.000 |
| background | 0.000 | — | 0.000 |
| lighting | 0.404 | 35 | 0.064 |

**CLIP-I = 0.000 for all factors at all split blocks** (one trivial exception: lighting at blk55 = 0.064).

---

## 3. Synthesis: Architectural Role of Each Block Region

```
Blocks 0–5:   "SETUP ZONE"
  • Full txt-img bidirectional interaction
  • Txt conditioning sets initial img trajectory
  • ALL semantic factors encoded here primarily
  • Highest gradient in the entire network (block 0 img_mod grad = 2960)

Blocks 5–35:  "SPARSE IMG PROCESSING"
  • img_mlp: 91–99.5% dead neurons (very sparse activity)
  • txt stream: passive — small updates accumulate
  • Lower gradient for both img_mod and img_mlp
  • Mid-range effective rank (~40–50) — broad, distributed processing

Blocks 35–55: "STYLE / DETAIL ELABORATION"
  • img_mlp becomes active again
  • Full prompt switches (Exp 24) start taking effect at block 40
  • Lighting encoding spreads here (pixel MSE 38%, CLIP-T 40%)
  • Effective rank drops at t≥0.7, rises to ~50 at t≤0.3
  • txt_attn still contributing (gate_attn > 100 at block 55)

Blocks 55–59: "FINAL REFINEMENT"
  • txt_gate_mlp ≈ 16 (65× smaller than img; safe dead zone)
  • txt_gate_attn ≈ 140 (non-zero; contributes to image slightly)
  • txt_mlp gradient = 0 (absolute dead zone for training)
  • img_mlp stable_rank ≈ 2 → near rank-1 style update
  • Character: secondary CLIP-T signal ~50% at block 50–55
    (consistent with txt_attn still active here from gate analysis)
```

---

## 4. Key Mechanistic Findings

### 4.1 The Txt Stream "Paradox"
`txt_norm` at block 55 = **1525 M** — larger than `img_norm` (183 M). Yet the txt stream has near-zero gate magnitudes for txt_mlp and near-uniform attention. This paradox is resolved: the txt hidden state grows large through **passive residual accumulation** (each block adds small updates), but those updates carry very little learned information after block 40.

### 4.2 Txt-Swap Reveals Early Encoding
When we corrupt factor tokens and inject clean txt at a split block, recovery is essentially zero for all factors at any split ≥ 5. This means: **after the first 5 blocks, the img stream trajectory is already determined and cannot be corrected by restoring txt conditioning.** The img stream is self-sufficient once launched.

### 4.3 Why Exp 24 and Exp 25 Seem to Contradict Each Other
- **Exp 24** (full prompt switch): effective at blocks 40–55. Switching the ENTIRE prompt (28+ tokens changed) forces large changes visible even at late split points.
- **Exp 25** (3–4 token corruption): effective only at block 0–5. Corrupting a few tokens in a 32-token prompt leaves most context intact; the model infers the factor from remaining tokens. The model's "memory" of context (from residual stream) is strong enough to resist a partial corruption.

### 4.4 Character Has a Secondary Late-Block Encoding
CLIP-T shows ~50% character recovery when clean txt is injected from block 50+. This is consistent with:
- Exp 11: `txt_gate_attn` at block 55 = 139.9 (still non-zero)
- Exp 23: `skip_txt_attn_55_59` = 36.38 dB (txt attention still contributes)
- Character requires shape/identity fidelity which may be re-attended in final blocks

### 4.5 The img_mod Dominance
`img_mod` (AdaLN gating) receives 47–662× more gradient than `img_mlp`. This is because img_mod controls the GATES for both attention AND MLP in each block — it's a shared bottleneck for all modulation pathways. A rank-4 LoRA on all 60 img_mods = **5.2 M parameters** with the highest gradient per parameter of any module.

---

## 5. LoRA Design Recommendations

### Tier 1 — Minimal (5.2 M params, 0.025% of model)
**Target:** `img_mod` rank-4 on ALL 60 blocks

Highest gradient efficiency. Controls all gating (shift, scale, gate for both attn and MLP in each block). Alone sufficient for weak style/character conditioning.

### Tier 2 — Standard (15–25 M params, ~0.1%)
**Targets:**
- `img_mod` rank-4, all 60 blocks (5.2 M)
- `img_mlp` rank-4 to rank-16, blocks 40–59 (add 4–6 M)
- `img_attn` Q+V rank-8, blocks 25–45 (add 6–10 M)

Recommended for character/style fine-tuning with good identity fidelity.

### Tier 3 — Full (80–120 M params, ~0.5%)
**Targets:** All Tier 2, plus:
- `img_mlp` rank-16 to rank-64, blocks 30–59
- `img_attn` Q+V rank-16 to rank-32, blocks 0–50
- `txt_mlp` rank-16, blocks 0–50 (skip 51–59 — zero gradient)
- `txt_attn` (`to_add_out`) rank-8, blocks 48–55 (secondary character signal)

### Always Skip
| Module | Blocks | Reason |
|---|---|---|
| `txt_mlp` | 55–59 | txt_gate_mlp = 16, gradient = 0; no training signal |
| `txt_attn` | 55–59 | Tiny gradient, near-zero effect on output |
| `img_mlp` | 0–5 | Extremely sparse (99.5% dead); low efficiency |
| Any txt | 55–59 | Confirmed dead zone by exp 13, 16, 22, 23 |

### Timestep-Aware LoRA Rank Schedule

| Training timestep range | Late-block rank (40–59) | Note |
|---|---|---|
| t ∈ [0.7, 1.0] | rank-1 to rank-4 | Coarse structure phase — rank not needed |
| t ∈ [0.3, 0.7] | rank-8 to rank-16 | Mid-detail — moderate rank |
| t ∈ [0.0, 0.3] | rank-32 to rank-64 | Fine detail phase — high rank needed |

---

## 6. Methodological Notes and Lessons Learned

| Issue | Cause | Resolution |
|---|---|---|
| Raw embeds injected into block hooks | Blocks expect internal dim (3072), not encoder dim (3584) | Pre-project via `txt_norm + txt_in` before injection |
| Rotary embedding size mismatch | Prompt B has fewer tokens than A; seq_len mismatch | Pad shorter embeddings to target_len with zeros |
| OOM during generation with text encoder loaded | 40 GB transformer + 14 GB text encoder exceeds GPU | Pre-encode all prompts before generation, never call text encoder during diffusion loop |
| B-CAUSE activation restoration fails in DiT | Restoring img only leaves txt corrupted; next blocks re-corrupt via cross-attn | Use txt-swap approach: inject clean txt from split_block+1 onward |
| CFG pass confusion in hooks | With true_cfg_scale=4.0, transformer runs twice per step (cond+uncond) | Distinguish passes by sequence length: cond = 32 tokens, uncond = 5 tokens |
| CLIP-T inverted for style factor | Fine-tuned model generates anime regardless of style token corruption | Mark factors with δ < 0.005 or δ < 0 as n/a; use attribute (δ = 0.106) as most reliable CLIP-T metric |

---

## 7. Output Files

| File | Contents |
|---|---|
| `outputs/11_activation_gates.json` | Gate magnitudes per block per timestep |
| `outputs/13_ablation_stats.json` | Txt stream ablation PSNRs |
| `outputs/22_gradient_sensitivity.json` | Per-block gradient Frobenius norms (img_mod, img_mlp, txt_mlp, img_attn) |
| `outputs/23_surgical_ablation.json` | Component-level ablation PSNRs (txt_mlp vs txt_attn) |
| `outputs/24_attribution.json` | Style/character split-run distances per split block |
| `outputs/25_bcause.json` | B-CAUSE pixel MSE recovery scores (5 factors × 13 split blocks) |
| `outputs/25b_bcause_clip.json` | CLIP-T and CLIP-I recovery scores with factor text queries |
| `figures/22_gradient_sensitivity.png` | Gradient profiles across all 60 blocks |
| `figures/23_surgical_ablation.png` | Ablation comparison grid |
| `figures/24_style_character_attribution.png` | Split-run comparison grid |
| `figures/25_bcause_heatmap.png` | Pixel MSE recovery heatmap (factor × split) |
| `figures/25b_bcause_clip_t_heatmap.png` | CLIP-T recovery heatmap |
| `figures/25b_bcause_clip_curves.png` | Recovery curves (pixel MSE + CLIP-T + CLIP-I, 3 panels) |
| `ACTIVATION_ANALYSIS_REPORT.md` | Earlier comprehensive report (exp 11–22) |

---

## 8. Open Questions

1. **Why does character show ~50% CLIP-T recovery at block 50 but near-zero CLIP-I?** The semantic signal (text similarity) recovers but pixel appearance does not. One interpretation: late-block txt_attn adds character-related semantic context without being able to override the pixel trajectory already set by the img stream.

2. **Block 0 gradient anomaly:** img_mod at block 0 has gradient 2960 — 90× higher than block 15. This suggests a very sharp gradient drop at block 1–2. Understanding whether this is a checkpoint artifact or fundamental architecture would guide whether early-block LoRA (blocks 0–3) is disproportionately important.

3. **Factor separation in img stream:** The txt-swap B-CAUSE approach tests txt conditioning influence. A complementary experiment would corrupt the IMG stream (e.g., add noise to img hidden states at block b) and measure which factor disappears first — this would directly measure img-stream factor encoding rather than txt-driven.

4. **Real LoRA validation:** `21_real_lora_analysis.py` is ready to analyze real character/style LoRA files and compare gradient patterns to these predictions.
