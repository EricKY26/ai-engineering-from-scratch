import torch

# Check if Apple Silicon GPU acceleration (MPS) is available
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Success: Using Apple Silicon GPU (MPS)!")
else:
    device = torch.device("cpu")
    print("MPS not found. Falling back to CPU.")

# Create a random tensor and move it to the Mac GPU
x = torch.randn(10, 10, device=device)
y = torch.mm(x, x)  # Runs fast on the Mac GPU cores

# print the result
print("\n--- 计算结果 ---")
print("结果的设备 (Device):", y.device)
print("结果的形状 (Shape):", y.shape)
print("矩阵具体内容:\n", y)