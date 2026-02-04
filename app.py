import pandas as pd
import numpy as np
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

st.title("Employee Attrition Prediction App")

# Load dataset
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Preprocess
df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})
df = pd.get_dummies(df, drop_first=True)

X = df.drop('Attrition', axis=1)
y = df['Attrition']

# Scale
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train
model = LogisticRegression()
model.fit(X, y)

st.success("Model trained successfully!")

st.write("### Dataset Preview")
st.dataframe(df.head())
