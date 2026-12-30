"""Merge measured CSVs from the same machine; no synthetic GPU values."""
import argparse
import csv
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("cpu", type=Path)
p.add_argument("gpu", type=Path)
args = p.parse_args()
with args.cpu.open(newline="") as f:
    cpu = {int(row["elements"]): row for row in csv.DictReader(f)}
with args.gpu.open(newline="") as f:
    gpu = list(csv.DictReader(f))
if not gpu:
    p.error("GPU CSV is empty")
print("| Elements | CPU (ms) | GPU kernel (ms) | GPU transfer-inclusive (ms) | Kernel speedup | Transfer-inclusive speedup |")
print("| ---: | ---: | ---: | ---: | ---: | ---: |")
def speedup(a, b):
    return f"{a/b:.2f}×" if b > 0 else "N/A"
for row in sorted(gpu, key=lambda r: int(r["elements"])):
    n = int(row["elements"])
    if n not in cpu:
        p.error(f"missing CPU sample for {n}")
    c = cpu[n]
    if c["verified"] != "true" or row["verified"] != "true":
        p.error(f"unverified sample for {n}")
    ct, kt, et = map(float, (c["cpu_ms"], row["gpu_kernel_ms"], row["gpu_e2e_ms"]))
    print(f"| {n:,} | {ct:.6f} | {kt:.6f} | {et:.6f} | {speedup(ct,kt)} | {speedup(ct,et)} |")
