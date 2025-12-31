from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model & scaler
model = joblib.load('model/svm_model.pkl')
scaler = joblib.load('model/scaler.pkl')

# Gunakan key TANPA spasi
FEATURES = [
    'mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness',
    'mean compactness', 'mean concavity', 'mean concave points', 'mean symmetry', 'mean fractal dimension',
    'radius error', 'texture error', 'perimeter error', 'area error', 'smoothness error',
    'compactness error', 'concavity error', 'concave points error', 'symmetry error', 'fractal dimension error',
    'worst radius', 'worst texture', 'worst perimeter', 'worst area', 'worst smoothness',
    'worst compactness', 'worst concavity', 'worst concave points', 'worst symmetry', 'worst fractal dimension'
]


@app.route('/')
def index():
    return render_template('index.html', features=FEATURES)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ambil input user
        input_data = [float(request.form[key]) for key in FEATURES.keys()]

        # Scaling
        input_scaled = scaler.transform([input_data])

        # Prediksi
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]

        # Mapping kelas BENAR
        result = "Tumor Jinak (Benign)" if prediction == 1 else "Tumor Ganas (Malignant)"

        return render_template(
            'result.html',
            result=result,
            prob_benign=f"{probability[1]*100:.2f}%",
            prob_malignant=f"{probability[0]*100:.2f}%"
        )

    except Exception as e:
        return f"<h3>Error: {str(e)}</h3>"

if __name__ == '__main__':
    app.run(debug=True)
