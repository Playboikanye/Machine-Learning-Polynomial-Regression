# Auto MPG Prediction: Linear vs. Polynomial Regression

This repository contains a Python-based machine learning project that analyzes and predicts a vehicle's fuel efficiency (**Miles Per Gallon - MPG**) based on its engine **displacement**. The project implements and visualizes both standard **Linear Regression** and non-linear **Polynomial Regression (Degree 4)** to showcase how capturing non-linear relationships can improve model accuracy.

---

## 📌 Project Overview
The relationship between a car's engine size (displacement) and its fuel economy (MPG) is inherently non-linear; as displacement increases, MPG drops sharply at first and then flattens out. 

This project explores:
* **Linear Regression:** Fits a straight line to the data. It serves as a baseline but fails to capture curvilinear trends.
* **Polynomial Regression (Degree 4):** Transforms the original feature space into higher-degree polynomials ($X, X^2, X^3, X^4$) using `PolynomialFeatures`. This allows a standard linear model to fit a flexible, smooth curve to complex data shapes.

---

## 📊 Dataset
The project utilizes the classic **Auto MPG Dataset** (`auto-mpg.csv`).
* **Feature Used ($X$):** `displacement` (Engine displacement in cubic inches).
* **Target Variable ($y$):** `mpg` (Miles per gallon).

---

## 🛠️ Requirements & Installation

To run this script locally, make sure you have Python installed along with the required libraries:

```bash
pip install numpy pandas matplotlib scikit-learn
