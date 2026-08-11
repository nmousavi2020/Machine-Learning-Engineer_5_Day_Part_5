"""
Machine-Learning-Engineer_5_Day_Part_5

Day 05 - PyTorch Project
Student Score Prediction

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
# Day 05 - PyTorch Project
# Student Score Prediction
#
# Author: Naeim Mousavi
# Copyright © 2026 Naeim Mousavi
# ============================================================


import torch
import torch.nn as nn


# ============================================================
# PART 1: Create the Data
# ============================================================

# Number of hours students studied

X = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0],
    [5.0],
    [6.0],
    [7.0],
    [8.0]
])


# Exam scores

y = torch.tensor([
    [35.0],
    [42.0],
    [50.0],
    [55.0],
    [65.0],
    [70.0],
    [78.0],
    [85.0]
])


print("Student Score Prediction")
print("========================")

print("\nInput data:")
print(X)

print("\nTarget scores:")
print(y)


# ============================================================
# PART 2: Create the Neural Network
# ============================================================

class StudentModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)


# Create the model

model = StudentModel()

print("\nModel created:")
print(model)


# ============================================================
# PART 3: Create the Loss Function
# ============================================================

# MSELoss measures how different
# the predictions are from the real answers.

loss_function = nn.MSELoss()


# ============================================================
# PART 4: Create the Optimizer
# ============================================================

# The optimizer helps the model
# improve its predictions.

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.001
)


# ============================================================
# PART 5: Train the Model
# ============================================================

print("\nTraining the model...")


for epoch in range(1000):

    # Make predictions

    predictions = model(X)

    # Calculate the error

    loss = loss_function(predictions, y)

    # Clear old gradients

    optimizer.zero_grad()

    # Calculate new gradients

    loss.backward()

    # Update the model

    optimizer.step()

    # Show progress every 100 steps

    if (epoch + 1) % 100 == 0:

        print(
            "Epoch:",
            epoch + 1,
            "Loss:",
            loss.item()
        )


# ============================================================
# PART 6: Make a Prediction
# ============================================================

# We want to predict the score
# for a student who studied 9 hours.

new_hours = torch.tensor([[9.0]])

prediction = model(new_hours)


print("\nHours studied:")
print(new_hours)

print("\nPredicted exam score:")
print(prediction.item())


# ============================================================
# PART 7: Save the Model
# ============================================================

torch.save(
    model.state_dict(),
    "student_model.pth"
)

print("\nModel saved as student_model.pth")


# ============================================================
# PART 8: Load the Model
# ============================================================

loaded_model = StudentModel()

loaded_model.load_state_dict(
    torch.load(
        "student_model.pth",
        weights_only=True
    )
)

loaded_model.eval()

loaded_prediction = loaded_model(new_hours)


print("\nPrediction from loaded model:")
print(loaded_prediction.item())


# ============================================================
# PROJECT COMPLETION
# ============================================================

print("\n================================")
print("Day 05 PyTorch project completed!")
print("================================")
