import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt
import pandas as pd

# Module to predict data
def data_predict(data):
    df = data.copy()
    
    # Encoding categorical variables
    gender = {'M': 1, 'F': 0}
    cp_type = {'ATA': 1, 'NAP': 2, 'ASY': 3, 'TA': 4}
    resting_ecg = {'Normal': 1, 'ST': 2, 'LVH': 3}
    exercise_angina = {'N': 1, 'Y': 0}
    st_slope = {'Up': 1, 'Flat': 2, 'Down': 3}
    
    # Apply mappings
    df['Sex'] = df['Sex'].map(gender)
    df['ChestPainType'] = df['ChestPainType'].map(cp_type)
    df['RestingECG'] = df['RestingECG'].map(resting_ecg)
    df['ExerciseAngina'] = df['ExerciseAngina'].map(exercise_angina)
    df['ST_Slope'] = df['ST_Slope'].map(st_slope)
    
    return df

# Load the model
model = joblib.load(r'C:\Users\kcbar\Desktop\MachineLearning_Class\Lr_model.pt')

# Title
st.title("Upload CSV file to predict the Heart Attack Risk")

# Get the data from user
file = st.file_uploader('Upload the file', type='csv')

try:
    if file is not None:
        data = pd.read_csv(file)
        st.subheader("First Five Rows of the Data")
        st.write(data.head())
        
        df_p = data_predict(data)
        st.subheader("Encoded Data")
        st.write(df_p.head())

        # Predict
        predictions = model.predict(df_p)
        data['HeartAttackRisk'] = predictions
        st.subheader("Prediction Output")
        st.write(data.head())
        
    else:
        st.write("Empty files cannot be read.")
except Exception as e:
    st.error(f"Exception: {e}")

finally:
    st.info("Thank you for visiting us!")
