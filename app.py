import numpy as np 
import streamlit as st
import cv2
import os 

# ================== CONSTANTS ==================
DATASET_DIR = "dataset"
MODEL_FILE = "trainer.yml"

os.makedirs(DATASET_DIR, exist_ok=True)

# ================== FACE DETECTOR ==================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ================== HELPER FUNCTIONS ==================

def get_user_dir(username):
    path = os.path.join(DATASET_DIR, username)
    os.makedirs(path, exist_ok=True)
    return path


def capture_faces(username, num_samples=20):
    user_dir = get_user_dir(username)
    cap = cv2.VideoCapture(0)
    count = 0

    st.info("📸 Press Q to stop capturing early")

    while count < num_samples:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            face_img = gray[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (200, 200))

            cv2.imwrite(f"{user_dir}/{count}.jpg", face_img)

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(frame, f"{username}", (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        cv2.imshow("Register Face", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    st.success(f"✅ {count} face samples captured for {username}")


def prepare_training_data():
    faces = []
    labels = []
    label_map = {}
    current_label = 0

    for user in os.listdir(DATASET_DIR):
        user_path = os.path.join(DATASET_DIR, user)
        if not os.path.isdir(user_path):
            continue

        label_map[current_label] = user

        for img in os.listdir(user_path):
            img_path = os.path.join(user_path, img)
            gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue

            faces.append(gray)
            labels.append(current_label)

        current_label += 1

    return faces, np.array(labels), label_map


def train_model():
    faces, labels, label_map = prepare_training_data()

    if len(faces) == 0:
        st.error("❌ No data found to train")
        return None, None

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, labels)
    recognizer.save(MODEL_FILE)

    st.success("🎯 Model trained and saved as trainer.yml")
    return recognizer, label_map


def recognize_faces():
    if not os.path.exists(MODEL_FILE):
        st.error("❌ Train the model first")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)

    _, _, label_map = prepare_training_data()

    cap = cv2.VideoCapture(0)
    st.info("🟢 Press Q to stop recognition")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x,y,w,h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))

            label, confidence = recognizer.predict(face)

            name = label_map[label] if confidence < 70 else "Unknown"

            cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)
            cv2.putText(frame, f"{name}",
                        (x,y-10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255,0,0), 2)

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ================== STREAMLIT UI ==================

st.title("🧠 Face Recognition System using Streamlit & OpenCV")

menu = st.sidebar.selectbox(
    "Select Option",
    ["Register User", "Train Model", "Recognize Face"]
)

if menu == "Register User":
    st.header("👤 Register New User")
    username = st.text_input("Enter User Name")

    if st.button("Capture Face"):
        if username.strip() == "":
            st.warning("⚠️ Enter a valid name")
        else:
            capture_faces(username)

elif menu == "Train Model":
    st.header("🎯 Train Face Recognition Model")
    if st.button("Train Now"):
        train_model()

elif menu == "Recognize Face":
    st.header("🔍 Live Face Recognition")
    if st.button("Start Camera"):
        recognize_faces() 