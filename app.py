import os
import numpy as np
import json
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)
model = load_model("emotion_mobilenetv2_model.h5")

# ✅ Load correct class labels from JSON
if os.path.exists("class_labels.json"):
    with open("class_labels.json", "r") as f:
        class_indices = json.load(f)
    # Reverse mapping {0: 'angry', 1: 'disgust', ...}
    class_labels = {v: k for k, v in class_indices.items()}
else:
    # Fallback if JSON not found
    class_labels = {
        0: 'angry',
        1: 'disgust',
        2: 'fear',
        3: 'happy',
        4: 'neutral',
        5: 'sad',
        6: 'surprise'
    }

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route("/")
def loading():
    return render_template("loading.html")

@app.route('/index')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return 'No file uploaded', 400

    file = request.files['image']
    if file.filename == '':
        return "No file selected", 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # ✅ Match training input size
    img = image.load_img(filepath, target_size=(100, 100))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction[0])
    predicted_class = class_labels[predicted_index]
    confidence = round(100 * np.max(prediction[0]), 2)

    return render_template(
        'index.html',
        prediction=predicted_class,
        confidence=confidence,
        image_path=filepath
    )

if __name__ == '__main__':
    app.run(debug=True)
