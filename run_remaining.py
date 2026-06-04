"""Run remaining tools (02 SVD fix + 04-10)"""
import subprocess, sys, time
from pathlib import Path

PYTHON = "/opt/venv/bin/python3"
script_dir = Path(__file__).parent

TOOLS = [
    ("02_svd_rank.py", "SVD & Effective Rank (fix + save JSON)"),
    ("04_layer_similarity.py", "Cross-Layer Similarity (optimized)"),
    ("05_modulation_analysis.py", "AdaLN Modulation"),
    ("06_isotropy_balance.py", "Isotropy & Stream Balance"),
    ("07_weight_geometry.py", "Weight Space Geometry"),
    ("08_deepdive_specialization.py", "Specialization Analysis"),
    ("10_modulation_kurtosis_deepdive.py", "Modulation Kurtosis Deep Dive"),
    ("09_generate_report.py", "Report Generation"),
]

print("=" * 70)
print("REMAINING ANALYSIS SUITE")
print("=" * 70)
total_start = time.time()

results = []
for script, desc in TOOLS:
    print(f"\n{'='*50}\nRunning: {desc}\n{'='*50}")
    start = time.time()
    ret = subprocess.run([PYTHON, str(script_dir / script)], capture_output=False)
    elapsed = time.time() - start
    status = "OK" if ret.returncode == 0 else "FAILED"
    results.append((script, desc, status, elapsed))
    print(f"[{status}] {desc} — {elapsed:.1f}s")

print("\n" + "=" * 70)
for script, desc, status, elapsed in results:
    print(f"  {'✓' if status == 'OK' else '✗'} {desc:<40} {elapsed:>8.1f}s")
print(f"\nTotal: {time.time()-total_start:.1f}s")
