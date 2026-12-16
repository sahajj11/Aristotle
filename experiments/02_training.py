import torch

x=torch.tensor(2.0)
actual = torch.tensor(10.0)

w=torch.tensor(3.0, requires_grad=True)

# Forward propogation
prediction = x * w

# Loss calculation
loss = (prediction - actual) ** 2

# Backward propagation
loss.backward()

print("Weight:", w.item())
print("Prediction:", prediction.item())
print("Loss:", loss.item())
print("Gradient:", w.grad.item())
