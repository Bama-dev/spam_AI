from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("./models/modelo_regresion_logistica.pkl")
scaler = joblib.load('./models/scaler_2.pkl')

print(model.classes_)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    
    features = np.array(data["features"]).reshape(1, -1)
    features_scaled = scaler.transform(features)

    # Predicción (clase 1 o 2)
    prediction = model.predict(features_scaled)[0]

    probas = model.predict_proba(features_scaled)[0]
    classes = model.classes_  # [1, 0]

    proba_dict = {classes[i]: probas[i] for i in range(len(classes))}

    # Sacar probabilidades según el significado real
    prob_spam = float(proba_dict[1] * 100)   
    prob_no_spam = float(proba_dict[0] * 100)  

    # Estado final
    estado = "Spam" if prediction == 1 else "No Spam"

    return jsonify({
        "estado": estado,
        "prob_spam": prob_spam,
        "prob_no_spam": prob_no_spam
    })


if __name__ == '__main__':
    app.run()