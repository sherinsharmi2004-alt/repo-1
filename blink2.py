import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import pyautogui
import time
from pushbullet import Pushbullet
import requests

# ======================================
# CONFIGURATION
# ======================================

MODEL_PATH = r"C:\Users\HP\Desktop\sof\final_blink_model.keras"
PUSHBULLET_API_KEY = "o.3R5lafeb6GgXlgkmnIDMyiXvZRoDQm0o"

BLINK_INTERVAL = 1.0   # seconds between counting blinks
BLINK_THRESHOLD = 0.5  # model probability thresholdy
BLINK_MESSAGES = {
    3: "Need water",
    4: "Need help",
    5: "Call caretaker"
}

# NodeMCU Configuration
NODEMCU_IP = "192.168.1.100"  # replace with your NodeMCU IP
NODEMCU_PORT = 80

# ======================================
# NODEMCU COMMUNICATION
# ======================================

def send_to_nodemcu(command, retries=3, retry_delay=0.5):
    url = f"http://{NODEMCU_IP}:{NODEMCU_PORT}/{command}"
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=3)
            if response.status_code == 200:
                print(f"✅ NodeMCU: {command} successful")
                return True
            else:
                print(f"⚠️ NodeMCU status code: {response.status_code}")
        except requests.exceptions.RequestException as e:
            print(f"❌ NodeMCU error ({attempt+1}/{retries}): {e}")
            time.sleep(retry_delay)
    return False

def test_nodemcu_connection():
    try:
        response = requests.get(f"http://{NODEMCU_IP}:{NODEMCU_PORT}/", timeout=5)
        if response.status_code == 200:
            print("✅ NodeMCU ONLINE")
            return True
    except:
        print("❌ NodeMCU not reachable")
    return False

# ======================================
# PUSHBULLET NOTIFICATIONS
# ======================================

def send_pushbullet_notification(title, body):
    try:
        pb = Pushbullet(PUSHBULLET_API_KEY)
        pb.push_note(title, body)
        print(f"📱 Pushbullet sent: {body}")
    except Exception as e:
        print(f"❌ Pushbullet error: {e}")

# ======================================
# LOAD BLINK MODEL
# ======================================

def load_blink_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model file not found")
    model = load_model(MODEL_PATH)
    print("✅ Blink model loaded")
    return model

# ======================================
# MULTI-PERSON BLINK DETECTOR
# ======================================

class MultiBlinkDetector:
    def __init__(self, model):
        self.model = model
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Camera not accessible")

        self.person_blinks = {}  # Track each person
        self.next_id = 0

        self.input_height = self.model.input_shape[1]
        self.input_width = self.model.input_shape[2]

        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    # Detect faces
    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        return [[x, y, x+w, y+h] for (x, y, w, h) in faces]

    # Predict blink
    def detect_blink(self, face_img):
        face_img = cv2.resize(face_img, (self.input_width, self.input_height))
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        face_img = face_img / 255.0
        face_img = face_img.reshape(1, self.input_height, self.input_width, 3)
        prediction = self.model.predict(face_img, verbose=0)
        return prediction[0][0]

    # Match person
    def match_person(self, face_box):
        x1, y1, x2, y2 = face_box
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        for pid, data in self.person_blinks.items():
            bx1, by1, bx2, by2 = data.get('box', (0,0,0,0))
            bcx = (bx1 + bx2) // 2
            bcy = (by1 + by2) // 2
            if abs(cx - bcx) < 50 and abs(cy - bcy) < 50:
                data['box'] = face_box
                return pid

        self.person_blinks[self.next_id] = {'count': 0, 'last_time': 0, 'box': face_box}
        self.next_id += 1
        return self.next_id - 1

    # Handle blink actions
    def handle_blink_action(self, person_id, count):
        print(f"\n👁️ Person {person_id} Blink #{count}")
        if count == 1:
            send_to_nodemcu("LED_ON")
        elif count == 2:
            send_to_nodemcu("LED_OFF")
        elif count in BLINK_MESSAGES:
            message = BLINK_MESSAGES[count]
            pyautogui.alert(message, f"Person {person_id} Blink {count}")
            send_pushbullet_notification(f"Person {person_id} Blink {count}", message)

    # Main loop
    def run(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            faces = self.detect_faces(frame)

            for (x1, y1, x2, y2) in faces:
                face_img = frame[y1:y2, x1:x2]
                blink_prob = self.detect_blink(face_img)
                person_id = self.match_person((x1, y1, x2, y2))

                current_time = time.time()
                if blink_prob > BLINK_THRESHOLD:
                    if current_time - self.person_blinks[person_id]['last_time'] > BLINK_INTERVAL:
                        self.person_blinks[person_id]['count'] += 1
                        self.person_blinks[person_id]['last_time'] = current_time
                        count = self.person_blinks[person_id]['count']
                        self.handle_blink_action(person_id, count)

                # Draw box and blink count
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                blink_count = self.person_blinks[person_id]['count']
                cv2.putText(frame, f"ID:{person_id} Blinks:{blink_count}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.imshow("Multi-Blink2Act", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()

# ======================================
# MAIN
# ======================================

def main():
    print("🚀 Multi-Blink2Act System Starting")

    if not test_nodemcu_connection():
        choice = input("Continue without NodeMCU? (y/n): ")
        if choice.lower() != 'y':
            return

    model = load_blink_model()
    detector = MultiBlinkDetector(model)
    input("Press ENTER to start...")
    detector.run()

if __name__ == "__main__":
    main()
