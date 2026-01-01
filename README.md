🏏 Cricketer Vision – Face Recognition AI



Cricketer Vision is a machine learning–based face recognition system that identifies international cricketers from uploaded images and displays their career statistics using a deep learning pipeline.



🚀 Features

\- Face detection using MTCNN

\- Face embeddings using FaceNet

\- SVM classifier for cricketer identification

\- Adjustable confidence threshold

\- Flask-based web application

\- Real-time prediction with player statistics



🧠 Technology Stack

\- Python

\- Flask

\- TensorFlow / Keras

\- FaceNet

\- OpenCV

\- Scikit-learn

\- Pandas

\- NumPy



📁 Project Structure



cricketer-face-recognition/

│── app\_flask.py

│── dataset/

│── notebooks/

│── static/

│── templates/

│── screenshots/

│ └── demo1.png

│── README.md

│── .gitignore



▶️ How to Run the Project



1️⃣ Install Dependencies

bash

pip install -r requirements.txt



2️⃣ Run the Flask App

python app\_flask.py



3️⃣ Open in Browser

http://127.0.0.1:5000



⚠️ Important Notes



Trained model files (.pkl, .h5) are intentionally excluded from GitHub.

Train or load models locally before running predictions.

Clear frontal face images give the best recognition accuracy.

Low-confidence predictions are marked as Unknown.



📸 Demo



!\[Demo](screenshots/demo1.png)



📌 Future Improvements



Improve accuracy with more training images

Add multi-face detection support

Deploy application to cloud (Render / AWS / Railway)

Convert to REST API



👨‍💻 Author

Avinash Sai



✅ FINAL GIT COMMANDS (RUN ONCE)



bash

git add .

git commit -m "Add complete README with demo image"

git push



🏆 RESULT



✔ Demo image visible to everyone

✔ README looks professional

✔ Project ready for resume \& recruiters

