from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")


@app.route("/")
def home():
    return render_template("index.html", features=features)


@app.route("/predict", methods=["POST"])
def predict():

    input_data = []

    for feature in features:
        value = request.form.get(feature)

        if value == "" or value is None:
            value = 0

        input_data.append(float(value))

    input_df = pd.DataFrame([input_data], columns=features)

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        result = "⚠️ High Risk of Heart Attack"
    else:
        result = "✅ Low Risk of Heart Attack"

    return render_template(
        "index.html",
        features=features,
        prediction=result,
        probability=round(probability * 100, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)