import torch
import time

size = 8000
n_runs = 3

# --- CPU ---
a_cpu = torch.randn(size, size)
b_cpu = torch.randn(size, size)

# Warm up (let BLAS initialize threads / prime caches)
_ = a_cpu @ b_cpu

cpu_times = []
for i in range(n_runs):
    start = time.time()
    c_cpu = a_cpu @ b_cpu
    cpu_times.append(time.time() - start)
cpu_time = sum(cpu_times) / n_runs
print(f"CPU: {cpu_time:.3f}s (avg of {n_runs})")

# --- GPU (Apple Silicon MPS) ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
    a_gpu = torch.randn(size, size, device=device)
    b_gpu = torch.randn(size, size, device=device)
    torch.mps.synchronize()

    # Warm up: the first MPS call triggers kernel compilation (JIT), which
    # would otherwise inflate the timed runs below. Discard the result.
    _ = a_gpu @ b_gpu
    torch.mps.synchronize()

    gpu_times = []
    for i in range(n_runs):
        start = time.time()
        c_gpu = a_gpu @ b_gpu
        torch.mps.synchronize()  # MPS ops are async — block until the matmul actually completes
        gpu_times.append(time.time() - start)
    gpu_time = sum(gpu_times) / n_runs
    print(f"GPU: {gpu_time:.3f}s (avg of {n_runs})")
    print(f"Speedup: {cpu_time / gpu_time:.1f}x")
else:
    print("MPS not available on this device.")
