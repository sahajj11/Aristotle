import torch

x = torch.tensor(2.0)
actual = torch.tensor(10.0)

w = torch.tensor(3.0, requires_grad=True)

learning_rate = 0.1
epochs = 10

for epoch in range(epochs):

    #forwrard propagation
    prediction = x * w

    #loss calculation
    loss=(prediction-actual)**2

    #back propogation
    loss.backward()

    #update wieight
    with torch.no_grad():
        w -= learning_rate * w.grad

    #recent gradients
    w.grad.zero_()

    print(
        f"Epoch {epoch + 1} | "
        f"Weight: {w.item():.6f} | "
        f"Loss: {loss.item():.6f}"
    )


print("\nTraining complete!")
print("Final weight:", w.item())
print("Final prediction:", (x * w).item())