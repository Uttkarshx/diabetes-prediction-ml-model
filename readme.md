Diabetes Prediction Model (Women-Specific)
📌 Overview

This project implements a Machine Learning–based Diabetes Prediction System using Support Vector Machine (SVM).
The model is trained on the PIMA Indians Diabetes Dataset, which contains female-only medical records, making predictions female-specific by design.

📊 Dataset

Source: Kaggle – PIMA Diabetes Dataset

Population: Female patients only

Features Include:

Pregnancies

Glucose

Blood Pressure

Skin Thickness

Insulin

BMI

Diabetes Pedigree Function

Age

Target Variable:

0 → Non-Diabetic

1 → Diabetic

⚙️ Tech Stack

Python

NumPy

Pandas

Scikit-learn

Matplotlib (optional for analysis)

🧠 Model & Approach

Algorithm: Support Vector Machine (Linear Kernel)

Preprocessing: StandardScaler

Train-Test Split: 80% / 20% (Stratified)

📈 Model Performance
Metric	Accuracy
Training Accuracy	~80%
Test Accuracy	~77%

These results indicate good generalization with minimal overfitting.

🔮 Prediction System

The model supports single-patient prediction by:

Converting input data into NumPy array

Reshaping for a single instance

Applying the same standardization used during training

Predicting diabetic / non-diabetic outcome

⚠️ Note:
This model is intended for female patient data only.