# Student Performance Prediction

# Linear Regression using Scikit-Learn

# Import Libraries

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Create Sample Dataset

data = {
"Hours_Studied": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
"Attendance": [60, 65, 70, 75, 80, 85, 90, 92, 95, 98],
"Marks": [35, 40, 45, 50, 60, 65, 75, 80, 90, 95]
}

df = pd.DataFrame(data)

# Display Dataset

print("\nDataset:")
print(df)

# Dataset Information

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Check Missing Values

print("\nMissing Values:")
print(df.isnull().sum())

# Check Duplicate Records

print("\nDuplicate Records:")
print(df.duplicated().sum())

# Data Visualization

plt.scatter(df["Hours_Studied"], df["Marks"])
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Hours Studied vs Marks")
plt.show()

# Feature Selection

X = df[["Hours_Studied", "Attendance"]]
y = df["Marks"]

# Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
X,
y,
test_size=0.2,
random_state=42
)

# Train Model

model = LinearRegression()
model.fit(X_train, y_train)

# Prediction on Test Data

predictions = model.predict(X_test)

print("\nPredicted Values:")
print(predictions)

# Model Evaluation

mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Performance")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# Predict New Student Performance

new_student = pd.DataFrame({
"Hours_Studied": [7],
"Attendance": [85]
})

predicted_marks = model.predict(new_student)

print("\nNew Student Prediction")
print("Hours Studied: 7")
print("Attendance: 85")
print("Predicted Marks:", round(predicted_marks[0], 2))

# Actual vs Predicted Visualization

plt.plot(y_test.values, label="Actual")
plt.plot(predictions, label="Predicted")
plt.title("Actual vs Predicted Marks")
plt.legend()
plt.show()

print("\nProject Executed Successfully!")
