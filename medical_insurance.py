import streamlit as st
import pandas as pd
import numpy as np
st.title("Medical Insurance Prediction")
df=pd.read_csv("insurance.csv")
df.head()
conditions = [
    (df["bmi"] <= 18.5),
    (df["bmi"] > 18.5) & (df["bmi"] <= 25),
    (df["bmi"] > 25) & (df["bmi"] <= 30),
    (df["bmi"] > 30)
]
categories = ["Underweight", "Normal weight", "Overweight", "Obese"]
# Set default to empty string to match string dtype
df["BMI_category"] = np.select(conditions, categories, default="")

# Age Group feature
age_conditions = [
    (df['age'] < 30),
    (df['age'] >= 30) & (df['age'] <= 50),
    (df['age'] > 50)
]
age_groups = ['Young', 'Middle-aged', 'Senior']
df['Age_group'] = np.select(age_conditions, age_groups, default='')

# Interaction feature: smoker × BMI
df['smoker_bmi'] = df['smoker'].map({'yes': 1, 'no': 0}) * df['bmi']

# Outlier removal using IQR method
def remove_outliers(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return df[(df[column] >= lower) & (df[column] <= upper)]

for col in ['age', 'bmi', 'charges']:
    df = remove_outliers(df, col)

# One-hot encoding for categorical variables
df = pd.get_dummies(df, columns=['sex', 'region', 'smoker', 'BMI_category', 'Age_group'], drop_first=True)

# Prepare features and target
X = df.drop('charges', axis=1)
y = df['charges']

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# Random Forest
rf = RandomForestRegressor(random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

def print_metrics(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    # Compute RMSE manually for compatibility
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f'{model_name} MAE: {mae:.2f}')
    print(f'{model_name} RMSE: {rmse:.2f}')
    print(f'{model_name} R^2: {r2:.2f}\n')

print_metrics(y_test, y_pred_lr, 'Linear Regression')
print_metrics(y_test, y_pred_rf, 'Random Forest')

# Save the best model (Random Forest)
joblib.dump(rf, 'insurance_model.joblib')
print('Model saved as insurance_model.joblib')

# Streamlit UI
st.title("Medical Insurance Charge Prediction")

# Only use the provided dataset (insurance.csv)
st.subheader("Default Dataset Preview")
st.dataframe(df.head())

# Feature engineering for df (already done above)
# One-hot encoding (align columns with training data)
df_encoded = df.copy()  # Already encoded

# Align columns with training features
missing_cols = set(X.columns) - set(df_encoded.columns)
for col in missing_cols:
    df_encoded[col] = 0
df_encoded = df_encoded[X.columns]

# Load model
def load_model():
    import joblib
    return joblib.load("insurance_model.joblib")

model = load_model()

# Show model evaluation metrics before prediction UI
st.subheader("Model Evaluation Metrics")
mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)
mae_lr = mean_absolute_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
r2_lr = r2_score(y_test, y_pred_lr)
st.write(f"Random Forest MAE: {mae_rf:.2f}")
st.write(f"Random Forest RMSE: {rmse_rf:.2f}")
st.write(f"Random Forest R²: {r2_rf:.2f}")
st.write(f"Linear Regression MAE: {mae_lr:.2f}")
st.write(f"Linear Regression RMSE: {rmse_lr:.2f}")
st.write(f"Linear Regression R²: {r2_lr:.2f}")

# User input form for prediction
st.subheader("Enter Details for Prediction")
with st.form("prediction_form"):
    age = st.number_input("Age", min_value=0, max_value=120, value=30)
    sex = st.selectbox("Sex", ["male", "female"])
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
    children = st.number_input("Children", min_value=0, max_value=10, value=0)
    smoker = st.selectbox("Smoker", ["yes", "no"])
    region = st.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"])
    model_choice = st.selectbox("Model", ["Random Forest", "Linear Regression"])
    submitted = st.form_submit_button("Predict Charge")

if 'submitted' in locals() and submitted:
    # Feature engineering for user input
    user = pd.DataFrame({
        'age': [age],
        'sex': [sex],
        'bmi': [bmi],
        'children': [children],
        'smoker': [smoker],
        'region': [region]
    })
    # BMI Category
    user["BMI_category"] = np.select([
        (user["bmi"] <= 18.5),
        (user["bmi"] > 18.5) & (user["bmi"] <= 25),
        (user["bmi"] > 25) & (user["bmi"] <= 30),
        (user["bmi"] > 30)
    ], ["Underweight", "Normal weight", "Overweight", "Obese"], default="")
    # Age Group
    user["Age_group"] = np.select([
        (user["age"] < 30),
        (user["age"] >= 30) & (user["age"] <= 50),
        (user["age"] > 50)
    ], ["Young", "Middle-aged", "Senior"], default="")
    # Interaction
    user["smoker_bmi"] = user["smoker"].map({"yes": 1, "no": 0}) * user["bmi"]
    # One-hot encoding
    user_encoded = pd.get_dummies(user, columns=["sex", "region", "smoker", "BMI_category", "Age_group"], drop_first=True)
    # Align columns
    for col in X.columns:
        if col not in user_encoded:
            user_encoded[col] = 0
    user_encoded = user_encoded[X.columns]
    # Predict
    if model_choice == "Random Forest":
        pred = rf.predict(user_encoded)[0]
    else:
        pred = lr.predict(user_encoded)[0]
    st.success(f"Predicted Insurance Charge: ₹{pred:.2f}")
