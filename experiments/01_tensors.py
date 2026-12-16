import torch

scalar = torch.tensor(5)

vector = torch.tensor([1, 2, 3])

matrix = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

print("Scalar:", scalar)
print("Vector:", vector)
print("Matrix:", matrix)

print("Scalar shape:", scalar.shape)
print("Vector shape:", vector.shape)
print("Matrix shape:", matrix.shape)

weights = torch.randn(3, 3)

print(weights)
print("Total parameters:", weights.numel())