import streamlit as st
import numpy as np
import pandas as pd
import joblib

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

#load the model
model=joblib.load(r'C:\Users\kcbar\Desktop\MachineLearning_Class\Lr_model.pt')

#title
st.title('HEART ATTACK PREDICTION')

age=st.number_input('Enter the age')
sex=st.radio('Select Gender',['M','F'])
chestpaintype=st.radio('Chest Pain Type',['ATA','NAP','ASY','TA'])
BP=st.number_input('Enter the restingBP',max_value=180,min_value=60)
Cholestrol=st.number_input('Cholestrol')
FastingBS=st.number_input('FastingBS')
ECG=st.radio('RestingECG',['Normal', 'ST', 'LVH'])
HR=st.number_input('Max HeartRate')
ExcAngina=st.radio('Excercise Angina',['Y','N'])
oldpeak=st.text_input('Oldpeak')
st_slope=st.radio('ST_Slope',['Up','Flat','Down'])

# to convert the user input into the dictionary
input_dict = {
    'Age': [age],
    'Sex': [sex],
    'ChestPainType': [chestpaintype],
    'RestingBP': [BP],
    'Cholesterol': [Cholestrol],
    'FastingBS': [FastingBS],
    'RestingECG': [ECG],
    'MaxHR': [HR],
    'ExerciseAngina': [ExcAngina],
    'Oldpeak': [float(oldpeak) if oldpeak else 0.0],
    'ST_Slope': [st_slope]
}

# to convert the dictionary into the dataframe
df=pd.DataFrame(input_dict) 
st.subheader('Given Input')
st.write(df)

#encoded user_input
encoded_df=data_predict(df)
st.subheader('Encoded Data')
st.write(encoded_df)

#predict the heartattack

prediction=model.predict(encoded_df)
df['HeartAttackRisk'] = prediction
heartattack=df['HeartAttackRisk']
heartattack = prediction[0] #prediction is an array and it takes the value from the HeartAttackRisk
st.subheader("Prediction Output")
st.write(df)

#Final Readable message
st.subheader("Final Result")
if heartattack == 1:
    st.error("⚠️ There is a **risk of heart attack**.")
else:
    st.success("✅ There is **no significant risk of heart attack**.")



