"""
Master runner: executes all analysis tools in sequence and reports timing.
"""
import subprocess, sys, time
from pathlib import Path

PYTHON = "/opt/venv/bin/python3"

TOOLS = [
    ("00_inspect.py", "Architecture Inspection"),
    ("01_weight_stats.py", "Weight Statistics"),
    ("02_svd_rank.py", "SVD & Effective Rank"),
    ("03_head_analysis.py", "Attention Head Analysis"),
    ("04_layer_similarity.py", "Cross-Layer Similarity"),
    ("05_modulation_analysis.py", "AdaLN Modulation"),
    ("06_isotropy_balance.py", "Isotropy & Stream Balance"),
    ("07_weight_geometry.py", "Weight Space Geometry"),
    ("08_deepdive_specialization.py", "Specialization Analysis"),
]

script_dir = Path(__file__).parent

print("=" * 70)
print("PTVO3-QWEN-IMAGE DiT MODEL ANALYSIS SUITE")
print("=" * 70)
total_start = time.time()

results = []
for script, desc in TOOLS:
    print(f"\n{'=' * 50}")
    print(f"Running: {desc}")
    print(f"{'=' * 50}")
    start = time.time()
    ret = subprocess.run([PYTHON, str(script_dir / script)], capture_output=False)
    elapsed = time.time() - start
    status = "OK" if ret.returncode == 0 else "FAILED"
    results.append((script, desc, status, elapsed))
    print(f"[{status}] {desc} — {elapsed:.1f}s")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE — SUMMARY")
print("=" * 70)
for script, desc, status, elapsed in results:
    emoji = "✓" if status == "OK" else "✗"
    print(f"  {emoji} {desc:<35} {elapsed:>8.1f}s")

total = time.time() - total_start
print(f"\nTotal runtime: {total:.1f}s ({total/60:.1f} min)")
print(f"\nFigures: {script_dir}/figures/")
print(f"Data:    {script_dir}/outputs/")
