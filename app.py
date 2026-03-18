from flask import Flask, render_template, request, jsonify
import numpy as np
import cv2
import os
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename
from video_detector import analyze_video

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max

# Load model once
model = load_model("ai_detector_model.h5")

ALLOWED_IMAGE = {'png', 'jpg', 'jpeg', 'webp'}
ALLOWED_VIDEO = {'mp4', 'avi', 'mov'}

def allowed_file(filename, allowed):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed

def predict_image_file(filepath):
    img = cv2.imread(filepath)
    img = cv2.resize(img, (128, 128))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    score = model.predict(img)[0][0]
    return {
        "verdict": "AI-Generated" if score > 0.5 else "Real",
        "confidence": round(float(score) * 100, 2)
    }

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"})
    
    file = request.files['file']
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    # Check if image or video
    if allowed_file(filename, ALLOWED_IMAGE):
        result = predict_image_file(filepath)
        result['type'] = 'image'
    elif allowed_file(filename, ALLOWED_VIDEO):
        result = analyze_video(filepath)
        result['type'] = 'video'
    else:
        result = {"error": "Unsupported file type"}
    
    return jsonify(result)

if __name__ == '__main__':
    os.makedirs('uploads', exist_ok=True)
    app.run(debug=True)
