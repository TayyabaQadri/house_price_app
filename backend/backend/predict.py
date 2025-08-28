# Write a Flask backend for a machine learning model API.
# Requirements:
# 1. The backend should load a trained scikit-learn model from "model.joblib".
# 2. Create an endpoint POST /predict that accepts JSON input with fields:
#    OverallQual, GrLivArea, YearBuilt, TotalBsmtSF, FullBath, BedroomAbvGr, GarageCars.
# 3. Convert the input into a feature list in the same order and pass it to the model's predict method.
# 4. Return the prediction as JSON: { "prediction": <float_value> }.
# 5. Add CORS support so it can be called from a React/Next.js frontend running on localhost:3000.
# 6. Run the app on port 5000 with debug enabled.
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

app = Flask(__name__)
CORS(app, origins=["http://localhost:3000"])

# Load the trained model
model = joblib.load("house_price_model.pkl")

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    # Extract features in the required order
    features = [
        data.get("OverallQual"),
        data.get("GrLivArea"),
        data.get("YearBuilt"),
        data.get("TotalBsmtSF"),
        data.get("FullBath"),
        data.get("BedroomAbvGr"),
        data.get("GarageCars"),
    ]
    prediction = model.predict([features])[0]
    return jsonify({"prediction": float(prediction)})

if __name__ == "__main__":
    app.run(port=5000, debug=True)
