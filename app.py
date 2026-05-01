from flask import Flask, request, jsonify
from flask_cors import CORS
import random

app = Flask(__name__)
CORS(app)  # 🔥 Fix CORS issue

class Perceptron:
    def __init__(self, input_size, learning_rate=0.1, epochs=50):
        self.weights = [random.uniform(-1, 1) for _ in range(input_size)]
        self.bias = random.uniform(-1, 1)
        self.lr = learning_rate
        self.epochs = epochs

    def activation(self, x):
        return 1 if x >= 0 else 0

    def predict(self, inputs):
        total = sum(w * x for w, x in zip(self.weights, inputs)) + self.bias
        return self.activation(total)

    def train(self, X, y):
        for _ in range(self.epochs):
            for inputs, label in zip(X, y):
                prediction = self.predict(inputs)
                error = label - prediction

                for i in range(len(self.weights)):
                    self.weights[i] += self.lr * error * inputs[i]
                self.bias += self.lr * error

@app.route('/train', methods=['POST'])
def train_model():
    data = request.get_json()

    X = data.get('inputs')
    y = data.get('labels')

    if not X or not y:
        return jsonify({"error": "Invalid data"}), 400

    model = Perceptron(input_size=len(X[0]))
    model.train(X, y)

    return jsonify({
        "weights": model.weights,
        "bias": model.bias
    })

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    weights = data.get('weights')
    bias = data.get('bias')
    inputs = data.get('input')

    if weights is None or bias is None or inputs is None:
        return jsonify({"error": "Missing data"}), 400

    total = sum(w * x for w, x in zip(weights, inputs)) + bias
    output = 1 if total >= 0 else 0

    return jsonify({"prediction": output})

if __name__ == "__main__":
    app.run(debug=True)