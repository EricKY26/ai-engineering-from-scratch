import torch
import time

size = 8000
n_runs = 3

print(f"Matrix size: {size}x{size}, runs: {n_runs}\n")


def bench(a, b):
    """Warm up once, then time a matmul n_runs times and return the average.

    Handles MPS synchronization internally so the caller doesn't have to
    remember the async-timing trap.
    """
    on_mps = a.is_mps
    sync = torch.mps.synchronize if on_mps else (lambda: None)

    _ = a @ b          # warm up (BLAS init / MPS JIT compilation); result discarded
    sync()
    times = []
    for _ in range(n_runs):
        start = time.time()
        _ = a @ b
        sync()         # block until the GPU actually finishes (ops are async)
        times.append(time.time() - start)
    return sum(times) / n_runs


# ===== CPU (float32) — baseline =====
a_cpu = torch.randn(size, size)
b_cpu = torch.randn(size, size)
cpu_time = bench(a_cpu, b_cpu)
print(f"CPU  (fp32): {cpu_time:.3f}s")

# ===== GPU (Apple Silicon MPS) =====
if torch.backends.mps.is_available():
    device = torch.device("mps")

    # float32 on GPU — isolates the GPU architecture advantage vs CPU
    a_gpu = torch.randn(size, size, device=device)
    b_gpu = torch.randn(size, size, device=device)
    gpu_time = bench(a_gpu, b_gpu)
    print(f"GPU  (fp32): {gpu_time:.3f}s   ({cpu_time / gpu_time:.1f}x vs CPU fp32)")

    # float16 on GPU — isolates the half-precision advantage
    a_gpu16 = a_gpu.to(torch.float16)
    b_gpu16 = b_gpu.to(torch.float16)
    gpu16_time = bench(a_gpu16, b_gpu16)
    print(f"GPU  (fp16): {gpu16_time:.3f}s   ({gpu_time / gpu16_time:.1f}x vs GPU fp32)")
    print(f"\nTotal speedup GPU fp16 vs CPU fp32: {cpu_time / gpu16_time:.1f}x")
else:
    print("MPS not available on this device.")
