import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, PowerTransformer

st.title('Car Price Estimation')

@st.cache_data
def load_data():
    train = pd.read_csv('train.csv')
    df = train.copy()
    df['Levy'] = df['Levy'].replace('-', np.nan).astype(float)
    df['Levy'] = df['Levy'].fillna(df['Levy'].mean())
    df['Engine volume'] = df['Engine volume'].str.replace(' Turbo', '', regex=False)
    df['Engine volume'] = pd.to_numeric(df['Engine volume'], errors='coerce')
    df['Engine volume'] = df['Engine volume'].fillna(df['Engine volume'].mean())
    df['Mileage'] = df['Mileage'].str.replace(' km', '', regex=False)
    df['Mileage'] = pd.to_numeric(df['Mileage'], errors='coerce')
    df['Mileage'] = df['Mileage'].fillna(df['Mileage'].mean())
    le = LabelEncoder()
    df['Manufacturer_1'] = le.fit_transform(df['Manufacturer'])
    df['Category_1'] = le.fit_transform(df['Category'])
    df['Model_1'] = le.fit_transform(df['Model'])
    df['Leather interior'] = le.fit_transform(df['Leather interior'])
    df['Fuel type'] = le.fit_transform(df['Fuel type'])
    pt = PowerTransformer(method='yeo-johnson')
    df['Engine volume_normal'] = pt.fit_transform(df[['Engine volume']])
    df['Mileage_normal'] = pt.fit_transform(df[['Mileage']])
    df['Price_pt'] = pt.fit_transform(df[['Price']])
    return df, pt

@st.cache_resource
def train_model():
    df, pt = load_data()
    X = df[['Engine volume_normal','Mileage_normal','Prod. year','Cylinders','Airbags']]
    y = df['Price_pt']
    model = LinearRegression()
    model.fit(X, y)
    return model, pt

model, pt = train_model()

st.header('Enter Car Details')
engine_volume = st.number_input('Engine Volume', min_value=0.5, max_value=10.0, value=2.0, step=0.1)
mileage = st.number_input('Mileage (km)', min_value=0, max_value=500000, value=50000, step=1000)
prod_year = st.number_input('Production Year', min_value=1980, max_value=2025, value=2020, step=1)
cylinders = st.number_input('Cylinders', min_value=1, max_value=16, value=4, step=1)
airbags = st.number_input('Airbags', min_value=0, max_value=20, value=2, step=1)

if st.button('Predict Price'):
    # Normalize input using PowerTransformer fitted on training data
    df, pt = load_data()
    engine_volume_normal = pt.fit(df[['Engine volume']]).transform([[engine_volume]])[0][0]
    mileage_normal = pt.fit(df[['Mileage']]).transform([[mileage]])[0][0]
    input_df = pd.DataFrame([{
        'Engine volume_normal': engine_volume_normal,
        'Mileage_normal': mileage_normal,
        'Prod. year': prod_year,
        'Cylinders': cylinders,
        'Airbags': airbags
    }])
    pred_pt = model.predict(input_df)[0]
    price = pt.fit(df[['Price']]).inverse_transform([[pred_pt]])[0][0]
    st.success(f'Estimated Car Price: {price:,.2f}')
