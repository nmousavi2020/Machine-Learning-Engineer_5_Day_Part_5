# Machine-Learning-Engineer_5_Day_Part_5

**Day 05 - PyTorch**

**Author:** Naeim Mousavi
**Copyright:** © 2026 Naeim Mousavi

---

## 📚 Project Overview

This is **Day 05** of my **Machine Learning Engineer 5-Day Foundation Challenge**.

The purpose of this challenge is to build a strong foundation in Python and the core tools commonly used in Machine Learning.

On Day 05, I learned the fundamentals of **PyTorch** and used them to build a simple neural-network project for predicting student exam scores based on study hours.

---

## 🎯 Learning Objectives

In this project, I practiced:

* Understanding PyTorch
* Creating tensors
* Working with tensor operations
* Understanding `torch.nn`
* Creating a neural network
* Creating a loss function
* Using an optimizer
* Training a model
* Understanding gradients and backpropagation
* Making predictions
* Saving a trained model
* Loading a trained model
* Working with model parameters
* Understanding a basic Machine Learning training loop

---

## 🧠 Topics Covered

### 1. PyTorch and Tensors

PyTorch provides tensors for storing and processing numerical data.

Example:

```python
numbers = torch.tensor([1, 2, 3, 4, 5])
```

---

### 2. Neural Networks

I created a simple neural network using:

```python
class StudentModel(nn.Module):
```

The model contains a single linear layer:

```python
self.linear = nn.Linear(1, 1)
```

The model receives the number of hours studied and learns to predict an exam score.

---

### 3. Loss Function

The project uses Mean Squared Error:

```python
loss_function = nn.MSELoss()
```

The loss measures how different the model's predictions are from the actual exam scores.

---

### 4. Optimizer

The project uses Stochastic Gradient Descent:

```python
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.001
)
```

The optimizer updates the model's parameters to improve its predictions.

---

### 5. Training Loop

The model is trained for 1,000 epochs.

The basic training process is:

```text
Make prediction
       ↓
Calculate loss
       ↓
Clear old gradients
       ↓
Calculate new gradients
       ↓
Update model
       ↓
Repeat
```

---

## 📊 Project — Student Score Prediction

### Goal

The goal is to predict a student's exam score based on the number of hours they studied.

### Training Data

| Hours Studied | Exam Score |
| ------------: | ---------: |
|             1 |         35 |
|             2 |         42 |
|             3 |         50 |
|             4 |         55 |
|             5 |         65 |
|             6 |         70 |
|             7 |         78 |
|             8 |         85 |

The model is then given:

```text
9 hours
```

and produces a predicted exam score.

---

## 💾 Saving the Model

After training, the model parameters are saved using:

```python
torch.save(
    model.state_dict(),
    "student_model.pth"
)
```

This creates:

```text
student_model.pth
```

The saved model can then be loaded again without training from the beginning.

---

## 🔄 Loading the Model

The saved parameters are loaded into a new model:

```python
loaded_model = StudentModel()

loaded_model.load_state_dict(
    torch.load(
        "student_model.pth",
        weights_only=True
    )
)
```

The loaded model is then used to make another prediction.

---

## 📁 Project Structure

```text
Machine-Learning-Engineer_5_Day_Part_5
│
├── main.py
├── project.py
├── student_model.pth
└── README.md
```

> `student_model.pth` is generated after running the project.

---

## ▶️ How to Run

Open **CMD** and navigate to the Day 05 folder.

Example:

```cmd
cd C:\Users\Naeim\Desktop\Machine-Learning-Engineer_5_Day_Challenge\Machine-Learning-Engineer_5_Day_Part_5
```

Run the main lesson:

```cmd
python main.py
```

Run the project:

```cmd
python project.py
```

---

## 🛠️ Technologies Used

* Python
* PyTorch
* Windows CMD
* Notepad
* Git
* GitHub

---

## 📌 What I Learned

During Day 05, I learned that a neural network can learn a relationship between input data and target values.

In this project:

```text
Hours Studied → Neural Network → Predicted Exam Score
```

I also learned the basic PyTorch training process:

```text
Data
 ↓
Model
 ↓
Prediction
 ↓
Loss
 ↓
Gradient
 ↓
Optimizer
 ↓
Updated Model
```

---

## ⚠️ Important Note

This is a **beginner educational project** created as part of my Machine Learning foundation challenge.

The dataset is intentionally small and simple for learning purposes.

It should **not** be considered a real-world student performance prediction system.

Real Machine Learning projects require larger and more representative datasets, proper data preparation, validation, testing, and evaluation.

---

## 👤 Author

**Naeim Mousavi**

Machine Learning Engineer — Foundation Challenge

© 2026 Naeim Mousavi

---

## 📜 Usage and Attribution

This project is provided for **educational and reference purposes**.

If you use, reference, or learn from this work, **proper attribution to Naeim Mousavi is required**.

Commercial use, commercial redistribution, or incorporation into a commercial product is **not permitted without prior written permission from the author**.

For licensing or commercial-use permission, please contact the author.

---

## ⭐ Learning Progress

### Machine Learning Engineer — 5 Day Foundation Challenge

* ✅ Day 01 — Python Foundations
* ✅ Day 02 — NumPy
* ✅ Day 03 — pandas
* ✅ Day 04 — scikit-learn
* ✅ Day 05 — PyTorch

**5-Day Foundation Challenge Completed! 🎉**

---

## 📄 Copyright

Copyright © 2026 **Naeim Mousavi**.

All rights reserved except for the educational and reference permissions explicitly stated above.
