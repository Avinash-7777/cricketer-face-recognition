from flask import Flask, render_template, request, jsonify
import os
import cv2
import numpy as np
import pandas as pd
import joblib
from keras_facenet import FaceNet
from mtcnn import MTCNN
from werkzeug.utils import secure_filename

# =============================
# App Setup
# =============================
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# =============================
# Load Models
# =============================
embedder = FaceNet()
detector = MTCNN()

clf = joblib.load("notebooks/face_classifier.pkl")
label_encoder = joblib.load("notebooks/label_encoder.pkl")
meta_df = pd.read_csv("dataset/final_player_metadata.csv")

# =============================
# Utils
# =============================

def json_safe(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if pd.isna(v):
        return None
    return v


def extract_face(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(rgb)

    if len(faces) == 0:
        return None

    x, y, w, h = faces[0]["box"]
    x, y = max(0, x), max(0, y)
    face = rgb[y:y+h, x:x+w]

    if face.size == 0:
        return None

    face = cv2.resize(face, (160, 160))
    return face


def get_embedding(face):
    face = face.astype("float32")
    return embedder.embeddings([face])[0]


def find_player(player):
    key = player.replace("_", " ").lower()
    df = meta_df.copy()
    df["key"] = df["Player_Name"].str.lower().str.replace("_", " ")
    row = df[df["key"] == key]
    return None if row.empty else row.iloc[0]

# =============================
# Routes
# =============================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files.get("image")
        threshold = float(request.form.get("threshold", 0.10))

        if not file:
            return jsonify({"success": False, "message": "No image uploaded"})

        path = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(file.filename))
        file.save(path)

        img = cv2.imread(path)
        if img is None:
            return jsonify({"success": False, "message": "Invalid image file"})

        face = extract_face(img)
        if face is None:
            return jsonify({"success": False, "message": "No face detected"})

        emb = get_embedding(face).reshape(1, -1)
        probs = clf.predict_proba(emb)[0]

        idx = int(np.argmax(probs))
        confidence = float(probs[idx])

        if confidence < threshold:
            return jsonify({
                "success": False,
                "message": "Low confidence",
                "confidence": confidence
            })

        label = clf.classes_[idx]
        player = label_encoder.inverse_transform([label])[0]
        row = find_player(player)

        if row is None:
            return jsonify({"success": False, "message": "Stats not found"})

        def clean_value(v):
            if v is None:
                return 0
            if isinstance(v, (np.integer,)):
                return int(v)
            if isinstance(v, (np.floating,)):
                return float(v) if not np.isnan(v) else 0
            return v

        stats = {
            "ODI_Mat": clean_value(row.get("ODI_Mat")),
            "ODI_Runs": clean_value(row.get("ODI_Runs")),
            "ODI_Ave": clean_value(row.get("ODI_Ave")),

            "T20_Mat": clean_value(row.get("T20_Mat")),
            "T20_Runs": clean_value(row.get("T20_Runs")),
            "T20_Ave": clean_value(row.get("T20_Ave")),

            "Test_Mat": clean_value(row.get("Test_Mat")),
            "Test_Runs": clean_value(row.get("Test_Runs")),
            "Test_Ave": clean_value(row.get("Test_Ave")),

            "IPL_Mat": clean_value(row.get("IPL_Mat")),
            "IPL_Runs": clean_value(row.get("IPL_Runs")),
            "IPL_Wkts": clean_value(row.get("IPL_Wkts")),
            "IPL_Econ": clean_value(row.get("IPL_Econ")),
        }

        return jsonify({
            "success": True,
            "player": player,
            "confidence": confidence,
            "stats": stats
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
