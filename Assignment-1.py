# AI-ML Assignment 1 - Medical Insurance Cost Prediction using Multiple Linear Regression

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------------------------------
# Task 1: Data Understanding
# -----------------------------------------------------

df = pd.read_csv("insurance.csv")

print("First five records:")
print(df.head())

numericalFeatures = ["age", "bmi", "children"]
categoricalFeatures = ["sex", "smoker", "region"]
targetVariable = "charges"

print("\nNumerical features:", numericalFeatures)
print("Categorical features:", categoricalFeatures)
print("Target variable:", targetVariable)

# -----------------------------------------------------
# Task 2: Data Preprocessing
# -----------------------------------------------------

print("\nMissing values per column:")
print(df.isnull().sum())

dfEncoded = df.copy()
dfEncoded["sex"] = dfEncoded["sex"].map({"male": 0, "female": 1})
dfEncoded["smoker"] = dfEncoded["smoker"].map({"no": 0, "yes": 1})
dfEncoded = pd.get_dummies(dfEncoded, columns=["region"], drop_first=True)

featureColumns = [col for col in dfEncoded.columns if col != "charges"]
xData = dfEncoded[featureColumns]
yData = dfEncoded["charges"]

xTrain, xTest, yTrain, yTest = train_test_split(
    xData, yData, test_size=0.2, random_state=42
)

print("\nTraining set size:", xTrain.shape)
print("Testing set size:", xTest.shape)

# -----------------------------------------------------
# Task 3: Model Development
# -----------------------------------------------------

model = LinearRegression()
model.fit(xTrain, yTrain)

yPred = model.predict(xTest)

print("\nModel coefficients:")
for featureName, coefficient in zip(featureColumns, model.coef_):
    print(f"  {featureName}: {coefficient:.2f}")
print("Intercept:", model.intercept_)

# -----------------------------------------------------
# Task 4: Model Evaluation
# -----------------------------------------------------

mae = mean_absolute_error(yTest, yPred)
mse = mean_squared_error(yTest, yPred)
r2 = r2_score(yTest, yPred)

print("\nModel Evaluation Metrics:")
print(f"MAE: {mae:.2f}")
print(f"MSE: {mse:.2f}")
print(f"R2 Score: {r2:.4f}")

plt.figure(figsize=(8, 6))
plt.scatter(yTest, yPred, alpha=0.6, color="steelblue")
plt.plot([yTest.min(), yTest.max()], [yTest.min(), yTest.max()], "r--", linewidth=2)
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.title("Actual vs Predicted Insurance Charges")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.show()

# Observations (printed for reference, also copy into README/notebook markdown):
# 1. Smoker status has by far the largest positive coefficient, meaning smokers are
#    predicted to pay substantially higher insurance charges than non-smokers.
# 2. Age and BMI both push charges upward, consistent with higher medical risk in
#    older and higher-BMI individuals.
# 3. The R2 score shows the model explains a good portion of the variance, but the
#    scatter plot shows the model underpredicts for very high actual charges, since
#    a straight line struggles to capture the smoker/non-smoker split seen in the data.

# -----------------------------------------------------
# Task 5: Conclusion
# -----------------------------------------------------

conclusion = """
This project used Multiple Linear Regression to predict medical insurance charges
from personal and health-related attributes. The model was trained on 80% of the
data and tested on the remaining 20%, using age, sex, BMI, number of children,
smoker status, and region as predictors. Smoker status emerged as the strongest
driver of insurance charges, followed by age and BMI, which aligns with real-world
expectations since smoking and higher BMI are linked to greater health risk. The
model achieved a reasonable R2 score, indicating it captures a meaningful portion
of the variation in charges, though the MAE and MSE show prediction error remains
non-trivial for high-cost cases. A key limitation of Linear Regression here is that
it assumes a purely linear, additive relationship between features and charges, so
it cannot fully capture interaction effects (for example, how smoking combined with
high BMI multiplies risk rather than just adding to it) or the sharp, non-linear
jump in cost between smokers and non-smokers.
"""

print("\nConclusion:")
print(conclusion)
