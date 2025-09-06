import gradio as gr
import joblib
import numpy as np
import os

# Debug: Check if model file exists
print("Files in directory:", os.listdir())

# Load model
try:
    model = joblib.load("best_rf_model.pkl")
    print("Model loaded successfully!")
except Exception as e:
    print(f"Model loading failed: {e}")
    raise

# Define input fields
feature_names = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol"
]

def predict_quality(*args):
    try:
        input_data = np.array(args).reshape(1, -1)
        prediction = model.predict(input_data)
        return f"Predicted Quality: {prediction[0]:.2f}"
    except Exception as e:
        return f"Error: {e}"

# Create Gradio interface
inputs = [gr.Number(label=name) for name in feature_names]
demo = gr.Interface(
    fn=predict_quality,
    inputs=inputs,
    outputs="text",
    title="Wine Quality Predictor"
)

demo.launch()