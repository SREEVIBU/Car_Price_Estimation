# Car Price Estimation

This project predicts car prices using a linear regression model trained on a dataset of car features. The solution includes a Jupyter notebook for data analysis and model building, and a Flask API for serving predictions.

## Project Structure

- `Car_Price_Estimation (1).ipynb` — Data cleaning, feature engineering, model training, and evaluation.
- `app.py` — Flask API for car price prediction.
- `train.csv` — Training dataset.
- `test.csv` — Test dataset.
- `requirements.txt` — List of required Python packages.

## Setup Instructions

1. **Clone the repository and navigate to the project folder.**
2. **Create a virtual environment (optional but recommended):**
   ```powershell
   python -m venv myvenv
   .\myvenv\Scripts\activate
   ```
3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   pip install flask
   ```
4. **Run the Flask API:**
   ```powershell
   python app.py
   ```
   The API will be available at `http://127.0.0.1:5000/`.

## API Usage

- **Endpoint:** `/predict`
- **Method:** POST
- **Payload Example:**
  ```json
  {
    "Engine volume_normal": 20,
    "Mileage_normal": 15,
    "Prod. year": 2022,
    "Cylinders": 4,
    "Airbags": 6
  }
  ```
- **Response Example:**
  ```json
  { "predicted_price": 12345.67 }
  ```

## Notes
- The model expects normalized values for `Engine volume_normal` and `Mileage_normal` as per the notebook's transformation. For raw input support, update the API to preprocess inputs.
- For data exploration and model details, refer to the Jupyter notebook.

## Conclusion

This project demonstrates a complete workflow for car price estimation, from data preprocessing and feature engineering to model training and deployment as an API. By leveraging linear regression and proper data transformation, the solution provides a practical approach to predicting car prices based on key features. The modular structure allows for easy extension and integration with other applications. This project can serve as a foundation for more advanced machine learning solutions in the automotive domain.

