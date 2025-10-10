import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, PowerTransformer
from flask import Flask, request, jsonify, render_template
import os

app = Flask(__name__)

# Load and preprocess data (train.csv)
def load_and_preprocess():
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

def train_model():
    df, pt = load_and_preprocess()
    X = df[['Engine volume_normal','Mileage_normal','Prod. year','Cylinders','Airbags']]
    y = df['Price_pt']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=80)
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model, pt

model, pt = train_model()

@app.route('/')
def home():
    return "<h2>Car Price Estimation API</h2>"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    try:
        input_df = pd.DataFrame([data])
        # Assume input is already normalized or provide normalization logic here
        pred_pt = model.predict(input_df)[0]
        price = pt.inverse_transform(np.array([[pred_pt]]))[0][0]
        return jsonify({'predicted_price': float(price)})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
