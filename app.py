from pathlib import Path
import pickle
import warnings

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.exceptions import InconsistentVersionWarning

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

app = Flask(__name__)

# The bundled LinearRegression model was saved with scikit-learn 1.1.3.  Its
# serialized structure remains compatible with the supported current release.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
    with (MODEL_DIR / "model.pkl").open("rb") as model_file:
        model = pickle.load(model_file)
with (MODEL_DIR / "columns.pkl").open("rb") as columns_file:
    columns = pickle.load(columns_file)["data_columns"]


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/predict-new")
def predict_new():
    return render_template("predict.html", locations=columns[3:])


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON request body."), 400

    try:
        location = str(data["location"]).strip()
        sqft = float(data["total_sqft"])
        bhk = int(data["bhk"])
        bath = int(data["bath"])
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Location, total_sqft, bhk, and bath must be valid values."), 400

    if location not in columns[3:]:
        return jsonify(error="Choose a supported location."), 400
    if sqft <= 0 or bhk <= 0 or bath <= 0:
        return jsonify(error="Area, bedrooms, and bathrooms must be greater than zero."), 400

    features = np.zeros(len(columns))
    features[:3] = [sqft, bath, bhk]
    features[columns.index(location)] = 1
    feature_frame = pd.DataFrame([features], columns=columns)
    prediction = float(model.predict(feature_frame)[0])
    return jsonify(predicted_price=round(prediction, 2))


if __name__ == "__main__":
    app.run(debug=True)
