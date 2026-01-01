import os
import tempfile

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import cv2
from keras_facenet import FaceNet

# ---------------------------
# 1. Setup paths and load model
# ---------------------------

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
NOTEBOOKS_DIR = os.path.join(PROJECT_ROOT, "notebooks")
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")

# load classifier + encoder + metadata
model = joblib.load(os.path.join(NOTEBOOKS_DIR, "face_classifier.pkl"))
label_encoder = joblib.load(os.path.join(NOTEBOOKS_DIR, "label_encoder.pkl"))
meta_df = pd.read_csv(os.path.join(DATASET_DIR, "final_player_metadata.csv"))

# facenet embedder
embedder = FaceNet()

# ---------------------------
# 2. Helper functions
# ---------------------------

def get_embedding_from_array(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype("float32")
    emb = embedder.embeddings([img_rgb])[0]
    return emb

def show_player_stats(player_name: str):
    search_name = player_name.replace("_", " ").strip().lower()

    names_norm = (
        meta_df["Player_Name"]
        .astype(str)
        .str.replace("_", " ", regex=False)
        .str.strip()
        .str.lower()
    )

    mask = names_norm == search_name
    info = meta_df[mask]
    if info.empty:
        st.warning(f"No stats found for: {player_name}")
        return None
    return info.iloc[0]

def predict_from_image(image_bgr, threshold: float = 0.45):
    emb = get_embedding_from_array(image_bgr)
    X = emb.reshape(1, -1)

    probs = model.predict_proba(X)[0]
    best_idx = np.argmax(probs)
    best_prob = probs[best_idx]

    if best_prob < threshold:
        return None, best_prob

    class_label = model.classes_[best_idx]
    player_name = label_encoder.inverse_transform([class_label])[0]
    return player_name, best_prob

# ---------------------------
# 3. Streamlit UI
# ---------------------------

st.set_page_config(page_title="Cricketer Face Recognition", page_icon="🏏", layout="centered")

st.title("Cricketer Face Recognition 🏏")
st.markdown(
    "Upload a cricketer image and get the **predicted player** along with "
    "ODI / T20 / Test / IPL stats."
)

uploaded_file = st.file_uploader(
    "Upload a face image",
    type=["jpg", "jpeg", "png"],
    help="Use a clear face image of one of the 45 players."
)

threshold = st.slider("Confidence threshold", 0.10, 0.90, 0.45, 0.01)

if uploaded_file is not None:
    # display image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img_bgr is None:
        st.error("Could not read image.")
    else:
        st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption="Uploaded image", use_column_width=True)

        if st.button("Predict player"):
            with st.spinner("Identifying player..."):
                name, prob = predict_from_image(img_bgr, threshold=threshold)

            if name is None:
                st.error(f"Low confidence prediction (<{threshold:.2f}). Player marked as Unknown.")
            else:
                st.success(f"Predicted: **{name}**  (confidence: {prob:.2f})")

                row = show_player_stats(name)
                if row is not None:
                    # nice stats card
                    st.markdown("---")
                    st.subheader("Player statistics")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("**ODI**")
                        st.write(f"Matches: {row['ODI_Mat']}")
                        st.write(f"Runs: {row['ODI_Runs']}")
                        st.write(f"Average: {row['ODI_Ave']}")

                        st.markdown("**T20I**")
                        st.write(f"Matches: {row['T20_Mat']}")
                        st.write(f"Runs: {row['T20_Runs']}")
                        st.write(f"Average: {row['T20_Ave']}")

                    with col2:
                        st.markdown("**Test**")
                        st.write(f"Matches: {row['Test_Mat']}")
                        st.write(f"Runs: {row['Test_Runs']}")
                        st.write(f"Average: {row['Test_Ave']}")

                        st.markdown("**IPL**")
                        st.write(f"Matches: {row['IPL_Mat']}")
                        st.write(f"Runs: {row['IPL_Runs']}")
                        st.write(f"Wickets: {row['IPL_Wkts']}")
                        st.write(f"Econ: {row['IPL_Econ']}")
