
# SIMPLE LINEAR REGRESSION PROJECT


# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import joblib


# LOAD DATASET


df = pd.read_csv("C://Users//Admin//Desktop//student_scores.csv")

print("First 5 Rows")
print(df.head())


# BASIC INFORMATION


print("\nDataset Info")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

print("\nStatistical Summary")
print(df.describe())


# DATA CLEANING


# Remove duplicate rows
df = df.drop_duplicates()

# Check missing values again
print("\nMissing Values After Cleaning")
print(df.isnull().sum())


# OUTLIER DETECTION


plt.figure(figsize=(6,4))
sns.boxplot(x=df["Hours"])
plt.title("Boxplot for Hours")
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x=df["Scores"])
plt.title("Boxplot for Scores")
plt.show()

# IQR Method for Outlier Removal

Q1 = df["Hours"].quantile(0.25)
Q3 = df["Hours"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df = df[
    (df["Hours"] >= lower_bound) &
    (df["Hours"] <= upper_bound)
]

print("\nDataset Shape After Removing Outliers")
print(df.shape)


# EXPLORATORY DATA ANALYSIS


# Scatter plot
plt.figure(figsize=(8,5))
sns.scatterplot(x=df["Hours"], y=df["Scores"])

plt.title("Hours vs Scores")
plt.xlabel("Study Hours")
plt.ylabel("Scores")
plt.show()

# Correlation
correlation = df.corr()

print("\nCorrelation Matrix")
print(correlation)

sns.heatmap(correlation, annot=True, cmap="Blues")
plt.show()


# FEATURE SELECTION


X = df[["Hours"]]
y = df["Scores"]


# TRAIN TEST SPLIT


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# MODEL TRAINING


model = LinearRegression()

model.fit(X_train, y_train)


# PREDICTIONS


y_pred = model.predict(X_test)

# MODEL EVALUATION


mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")

print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)


# REGRESSION LINE


plt.figure(figsize=(8,5))

plt.scatter(X_test, y_test, color="blue")

plt.plot(X_test, y_pred, color="red")

plt.xlabel("Hours")

plt.ylabel("Scores")

plt.title("Regression Line")

plt.show()


# SAVE MODEL


joblib.dump(model, "model.pkl")

print("\nModel Saved Successfully!")