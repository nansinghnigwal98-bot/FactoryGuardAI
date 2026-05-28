from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route('/predict', methods=['POST'])
def predict():

    data = request.json

    features = np.array([[
        data['air_temp'],
        data['process_temp'],
        data['rotational_speed'],
        data['torque'],
        data['tool_wear']
    ]])

    prediction = model.predict(features)

    return jsonify({
        "Machine Failure Prediction": int(prediction[0])
    })

if __name__ == '__main__':
    
    app.run(debug=True)