import os
from flask import Flask, render_template, request
import joblib
import numpy as np

# Point paths to the parent (root) directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# Load model and scaler from root
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))


@app.route("/api/index")
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        grlivarea = float(request.form["GrLivArea"])
        overallqual = float(request.form["OverallQual"])
        totalbsmtsf = float(request.form["TotalBsmtSF"])
        garagearea = float(request.form["GarageArea"])
        yearbuilt = float(request.form["YearBuilt"])

        features = np.array([[
            grlivarea,
            overallqual,
            totalbsmtsf,
            garagearea,
            yearbuilt
        ]])

        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]

        return render_template(
            "index.html",
            prediction_text=f"Predicted House Price: ${prediction:,.2f}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {e}"
        )


if __name__ == "__main__":
    app.run(debug=True)