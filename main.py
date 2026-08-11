"""
Machine-Learning-Engineer_5_Day_Part_5
Day 05 - PyTorch

Author: Naeim Mousavi
Copyright: © 2026 Naeim Mousavi

Purpose:
Educational machine-learning foundation project created for
learning, practice, and reference.

Usage:
This project may be used for personal learning and educational
reference with proper attribution to the original author.

Commercial use is not permitted without prior written permission
from the author.
"""

# ============================================================
# Machine-Learning-Engineer_5_Day_Part_5
# Day 05 - PyTorch
# Author: Naeim Mousavi
# Copyright © 2026 Naeim Mousavi
# ============================================================

print("Machine-Learning-Engineer_5_Day_Part_5")
print("******* by Naeim Mousavi 2026 *******")


# ============================================================
# DAY 05 - PYTORCH
# ============================================================


# ============================================================
# PART 1: PyTorch and Tensors
# ============================================================

import torch

print("\nPyTorch version:")
print(torch.__version__)


# Create a tensor

numbers = torch.tensor([1, 2, 3, 4, 5])

print("\nTensor:")
print(numbers)

print("\nTensor shape:")
print(numbers.shape)


# Tensor operation

print("\nTensor multiplied by 2:")
print(numbers * 2)


# ============================================================
# PART 2: Autograd
# ============================================================

# PyTorch can calculate gradients automatically.

x = torch.tensor(2.0, requires_grad=True)

y = x ** 3

y.backward()

print("\nGradient:")
print(x.grad)

# Gradient of x^3 is 3x^2


# ============================================================
# PART 3: Neural Network
# ============================================================

import torch.nn as nn

# Create a simple neural network

model = nn.Linear(1, 1)

print("\nNeural network:")
print(model)


# ============================================================
# PART 4: Loss Function
# ============================================================

loss_function = nn.MSELoss()

input_data = torch.tensor([[10.0]])

actual = torch.tensor([[10.0]])

prediction = model(input_data)

loss = loss_function(prediction, actual)

print("\nPrediction:")
print(prediction)

print("\nLoss:")
print(loss)


# ============================================================
# PART 5: Optimizer
# ============================================================

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)

print("\nOptimizer created!")


# ============================================================
# PART 6: Simple Training Loop
# ============================================================

X = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0]
])

y = torch.tensor([
    [2.0],
    [4.0],
    [6.0],
    [8.0]
])


for epoch in range(100):

    prediction = model(X)

    loss = loss_function(prediction, y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()


print("\nTraining completed!")


# Make a prediction

new_data = torch.tensor([[5.0]])

prediction = model(new_data)

print("\nPrediction for 5 (expected approximately 10):")
print(prediction)


# ============================================================
# PART 7: Save and Load Model
# ============================================================

torch.save(model.state_dict(), "model.pth")

print("\nModel saved!")

new_model = nn.Linear(1, 1)

new_model.load_state_dict(
    torch.load("model.pth", weights_only=True)
)

new_model.eval()

print("Model loaded!")


# ============================================================
# PART 8: Image Tensor
# ============================================================

# A small image can be stored as a tensor.

image = torch.rand(1, 28, 28)

print("\nImage shape:")
print(image.shape)


# ============================================================
# COMPLETION
# ============================================================

print("\n==============================")
print("Day 05 PyTorch completed!")
print("==============================")