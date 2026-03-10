from fastapi import FastAPI, Form
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib

app = FastAPI()
model = joblib.load("model/model.pkl")

class CustomerData(BaseModel):
    data: list  # List of numerical features

@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API"}

@app.post("/predict")
def predict(customer: CustomerData):
    # Convert input list to numpy array
    input_data = np.array(customer.data).reshape(1, -1)

    prediction = model.predict(input_data)

    return {"prediction": int(prediction[0])}