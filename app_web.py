# Flask Web Application for Cart Abandonment Prediction
from flask import Flask, render_template, request, jsonify
import pickle
import os
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import pandas as pd

app = Flask(__name__)

# Get the directory where the script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, "model.pkl")
features_path = os.path.join(script_dir, "features.pkl")
csv_path = os.path.join(script_dir, "cart_data.csv")

# Load model and features
model = None
feature_names = []
data = None

try:
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")

try:
    with open(features_path, 'rb') as f:
        feature_names = pickle.load(f)
    print(f"✓ Features loaded: {feature_names}")
except Exception as e:
    print(f"Error loading features: {e}")

try:
    data = pd.read_csv(csv_path)
    print(f"✓ Data loaded successfully - shape: {data.shape}")
except Exception as e:
    print(f"Error loading data: {e}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 400
        
        input_data = request.json
        print(f"Received prediction request: {input_data}")
        
        # Extract features in correct order
        features = []
        for f in feature_names:
            if f in input_data:
                features.append(float(input_data[f]))
            else:
                return jsonify({'error': f'Missing feature: {f}'}), 400
        
        print(f"Features for prediction: {features}")
        
        # Make prediction
        prediction = model.predict([features])[0]
        probability = model.predict_proba([features])[0]
        
        result = {
            'prediction': int(prediction),
            'result': 'WILL ABANDON' if prediction == 1 else 'WILL COMPLETE',
            'prob_abandon': float(probability[1]) * 100,
            'prob_complete': float(probability[0]) * 100,
            'confidence': float(max(probability)) * 100
        }
        
        print(f"Prediction result: {result}")
        return jsonify(result)
    except Exception as e:
        print(f"Error in predict: {e}")
        return jsonify({'error': str(e)}), 400

@app.route('/api/features', methods=['GET'])
def get_features():
    return jsonify({'features': feature_names})

@app.route('/api/stats', methods=['GET'])
def stats():
    try:
        if model is None or data is None:
            return jsonify({'error': 'Model or data not loaded'}), 400
        
        # Calculate statistics
        X = data.drop("cart_abandoned", axis=1)
        y = data["cart_abandoned"]
        
        # Model performance on full dataset
        y_pred = model.predict(X)
        accuracy = accuracy_score(y, y_pred)
        cm = confusion_matrix(y, y_pred)
        
        stats_data = {
            'total_samples': len(data),
            'abandoned_count': int(y.sum()),
            'completed_count': int((y == 0).sum()),
            'accuracy': float(accuracy) * 100,
            'confusion_matrix': [[int(cm[0][0]), int(cm[0][1])], 
                                [int(cm[1][0]), int(cm[1][1])]],
            'feature_names': feature_names,
            'dataset_shape': f"{len(data)} samples, {len(feature_names)} features"
        }
        
        print(f"✓ Stats generated: accuracy={accuracy*100:.2f}%")
        return jsonify(stats_data)
    except Exception as e:
        print(f"Error in stats: {e}")
        return jsonify({'error': str(e)}), 400

@app.route('/api/feature-importance', methods=['GET'])
def feature_importance():
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 400
        
        coefficients = model.coef_[0]
        importance = [
            {'feature': feature_names[i], 'coefficient': float(coefficients[i])}
            for i in range(len(feature_names))
        ]
        importance.sort(key=lambda x: abs(x['coefficient']), reverse=True)
        print(f"✓ Feature importance calculated: {len(importance)} features")
        return jsonify(importance)
    except Exception as e:
        print(f"Error in feature_importance: {e}")
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    print("\n" + "="*60)
    print("FLASK WEB APPLICATION - Cart Abandonment Predictor")
    print("="*60)
    print(f"Model loaded: {model is not None}")
    print(f"Features loaded: {len(feature_names)} features")
    print(f"Data loaded: {data is not None}")
    print(f"Features: {feature_names}")
    print("="*60)
    print("Starting Flask server on http://127.0.0.1:5000")
    print("="*60 + "\n")
    app.run(debug=True, host='127.0.0.1', port=5000)
