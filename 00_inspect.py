"""
Tool 00: Model Architecture Inspection
- Full tensor inventory with shapes/sizes/dtypes
- Parameter breakdown by component type
- Architecture summary
"""
import sys, json, re
from pathlib import Path
from collections import defaultdict
from safetensors import safe_open

MODEL_PATH = "/data/xun/checkpoints/ptv03-qwen-image-260202/ema.safetensors"
OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def human_size(n):
    for unit in ['', 'K', 'M', 'B']:
        if n < 1000:
            return f"{n:.1f}{unit}"
        n /= 1000
    return f"{n:.1f}T"


def main():
    print("=" * 70)
    print("MODEL ARCHITECTURE INSPECTION")
    print("=" * 70)

    with safe_open(MODEL_PATH, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        info = {}
        for k in keys:
            sl = f.get_slice(k)
            shape = list(sl.get_shape())
            n = 1
            for d in shape:
                n *= d
            dtype = str(sl.get_dtype())
            info[k] = {"shape": shape, "params": n, "dtype": dtype}

    total_params = sum(v["params"] for v in info.values())
    print(f"\nFile: {MODEL_PATH}")
    print(f"Total tensors: {len(keys)}")
    print(f"Total parameters: {total_params:,} ({total_params/1e9:.3f}B)")
    print(f"Data type (sample): {list(info.values())[10]['dtype']}")

    # Block count
    block_nums = set()
    for k in keys:
        m = re.match(r'transformer_blocks\.(\d+)', k)
        if m:
            block_nums.add(int(m.group(1)))
    n_blocks = len(block_nums)
    print(f"Transformer blocks: {n_blocks}")

    # Parameter breakdown by component
    buckets = defaultdict(int)
    for k, v in info.items():
        if k.startswith("transformer_blocks."):
            rest = re.sub(r'transformer_blocks\.\d+\.', '', k)
            if 'attn.to_q' in rest or 'attn.to_k' in rest or 'attn.to_v' in rest:
                buckets['img_attn_qkv'] += v["params"]
            elif 'attn.to_out' in rest or 'attn.add_k_proj' in rest or 'attn.add_q_proj' in rest or 'attn.add_v_proj' in rest or 'attn.to_add_out' in rest:
                buckets['img_txt_attn_proj'] += v["params"]
            elif 'attn.norm' in rest:
                buckets['attn_norms'] += v["params"]
            elif 'img_mlp' in rest:
                buckets['img_mlp'] += v["params"]
            elif 'txt_mlp' in rest:
                buckets['txt_mlp'] += v["params"]
            elif 'img_mod' in rest:
                buckets['img_adaLN_mod'] += v["params"]
            elif 'txt_mod' in rest:
                buckets['txt_adaLN_mod'] += v["params"]
            else:
                buckets['other_block'] += v["params"]
        elif k.startswith("time_text_embed"):
            buckets['time_embed'] += v["params"]
        elif k.startswith("img_in"):
            buckets['img_in'] += v["params"]
        elif k.startswith("txt_in") or k.startswith("txt_norm"):
            buckets['txt_in'] += v["params"]
        elif k.startswith("norm_out") or k.startswith("proj_out"):
            buckets['output_head'] += v["params"]
        else:
            buckets['misc'] += v["params"]

    print("\n=== Parameter Breakdown ===")
    for name, count in sorted(buckets.items(), key=lambda x: -x[1]):
        pct = count / total_params * 100
        print(f"  {name:<25s}: {human_size(count):>8s}  ({pct:5.1f}%)")

    # Block 0 detailed shape table
    print("\n=== Block 0 - Detailed Shapes ===")
    block0 = {k: v for k, v in info.items() if k.startswith("transformer_blocks.0.")}
    for k, v in block0.items():
        short_k = k.replace("transformer_blocks.0.", "")
        print(f"  {short_k:<40s}: {str(v['shape']):<20s} {human_size(v['params'])}")

    # Architecture summary
    b0_attn_q = info["transformer_blocks.0.attn.to_q.weight"]["shape"]
    hidden_dim = b0_attn_q[0]
    head_dim = list(info["transformer_blocks.0.attn.norm_q.weight"]["shape"])[0]
    n_heads = hidden_dim // head_dim
    mlp_dim = info["transformer_blocks.0.img_mlp.net.0.proj.weight"]["shape"][0]
    txt_in_dim = info["txt_in.weight"]["shape"][1]
    mod_dim = info["transformer_blocks.0.img_mod.1.weight"]["shape"][0]  # 18432 = 6 * hidden
    n_mod = mod_dim // hidden_dim  # should be 6

    print("\n=== Architecture Summary ===")
    print(f"  Architecture type      : Double-stream DiT (Flux-style)")
    print(f"  Num double blocks      : {n_blocks}")
    print(f"  Hidden dimension       : {hidden_dim}")
    print(f"  Num attention heads    : {n_heads}")
    print(f"  Head dimension         : {head_dim}")
    print(f"  MLP intermediate dim   : {mlp_dim}  (ratio: {mlp_dim/hidden_dim:.1f}x)")
    print(f"  Text encoder dim (in)  : {txt_in_dim}  (→ Qwen2-7B style)")
    print(f"  AdaLN mod outputs      : {mod_dim} = {n_mod} × {hidden_dim}")
    print(f"  Input patch dim        : {info['img_in.weight']['shape'][1]}")
    print(f"  Output patch dim       : {info['proj_out.weight']['shape'][0]}")

    # Save JSON inventory
    out = {
        "total_params": total_params,
        "n_tensors": len(keys),
        "n_blocks": n_blocks,
        "hidden_dim": hidden_dim,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "mlp_dim": mlp_dim,
        "txt_in_dim": txt_in_dim,
        "breakdown": {k: int(v) for k, v in buckets.items()},
        "tensor_info": {k: {"shape": v["shape"], "params": v["params"], "dtype": v["dtype"]} for k, v in info.items()},
    }
    with open(OUT_DIR / "00_inspect.json", "w") as fj:
        json.dump(out, fj, indent=2)
    print(f"\nSaved: {OUT_DIR}/00_inspect.json")


if __name__ == "__main__":
    main()
