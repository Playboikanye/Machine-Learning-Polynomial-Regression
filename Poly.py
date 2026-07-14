import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score


df = pd.read_csv("auto-mpg.csv")
X = df[["displacement"]]
y = df["mpg"]   

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)
linear_pred = model.predict(X_test)


poly = PolynomialFeatures(degree=4)
X_train_poly = poly.fit_transform(X_train)  
X_test_poly = poly.transform(X_test)        

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)        
poly_pred = poly_model.predict(X_test_poly)  
mse_linear = mean_squared_error(y_test, linear_pred)
r2_linear = r2_score(y_test, linear_pred)

mse_poly = mean_squared_error(y_test, poly_pred)
r2_poly = r2_score(y_test, poly_pred)

print(f"Linear Model     -> MSE: {mse_linear:.2f}, R2: {r2_linear:.4f}")
print(f"Polynomial Model -> MSE: {mse_poly:.2f}, R2: {r2_poly:.4f}")


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

ax1.scatter(X_test, y_test, color='gray', alpha=0.7, label='Actual Data')
ax1.plot(X_test, linear_pred, color='red', linewidth=2, label='Linear Fit')
ax1.set_xlabel("Displacement")
ax1.set_ylabel("MPG")
title_linear = f"Linear Regression\nMSE: {mse_linear:.2f} | R²: {r2_linear:.4f}"
ax1.set_title(title_linear, fontsize=12, fontweight='bold')
ax1.legend()


ax2.scatter(X_test, y_test, color='gray', alpha=0.7, label='Actual Data')

sort_idx = np.argsort(X_test.iloc[:, 0])
ax2.plot(X_test.iloc[sort_idx, 0], poly_pred[sort_idx], color='blue', linewidth=2, label='Polynomial Fit (Deg 4)')
ax2.set_xlabel("Displacement")
ax2.set_ylabel("MPG")
title_poly = f"Polynomial Regression (Deg 4)\nMSE: {mse_poly:.2f} | R²: {r2_poly:.4f}"
ax2.set_title(title_poly, fontsize=12, fontweight='bold')
ax2.legend()


plt.tight_layout()
plt.show()