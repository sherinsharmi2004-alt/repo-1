import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import pyautogui
import time
from pushbullet import Pushbullet
import requests

# ======================================
# CONFIGURATION SECTION
# ======================================

NODEMCU_IP = "192.168.1.100"
NODEMCU_PORT = 80

MODEL_PATH = r"C:\Users\HP\Desktop\sof\final_blink_model.keras"

PUSHBULLET_API_KEY = "o.3R5lafeb6GgXlgkmnIDMyiXvZRoDQm0o"

BLINK_INTERVAL = 1.0
BLINK_THRESHOLD = 0.5

BLINK_MESSAGES = {
    3: "Need water",
    4: "Need help",
    5: "Call caretaker",
    6: "Emergency",
    7: "Urgent assistance",
    8: "Assistance needed",
    9: "Immediate help",
    10: "Critical situation"
}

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

        except requests.exceptions.Timeout:
            print(f"⏳ Timeout ({attempt + 1}/{retries})")
            time.sleep(retry_delay)

        except requests.exceptions.ConnectionError:
            print(f"🔌 Connection failed ({attempt + 1}/{retries})")
            time.sleep(retry_delay)

        except requests.exceptions.RequestException as e:
            print(f"❌ Request error: {e}")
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
# PUSHBULLET
# ======================================

def send_pushbullet_notification(title, body):
    try:
        pb = Pushbullet(PUSHBULLET_API_KEY)
        pb.push_note(title, body)
        print(f"📱 Pushbullet sent: {body}")
    except Exception as e:
        print(f"❌ Pushbullet error: {e}")

# ======================================
# MODEL LOADING
# ======================================

def load_blink_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model file not found")

    model = load_model(MODEL_PATH)
    print("✅ Blink model loaded")
    return model

# ======================================
# BLINK DETECTOR CLASS
# ======================================

class BlinkDetector:
    def __init__(self, model):
        self.model = model
        self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            raise RuntimeError("Camera not accessible")

        self.blink_count = 0
        self.last_blink_time = 0
        self.running = True

    def detect_blink(self, frame):
        frame = cv2.resize(frame, (224, 224))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = frame / 255.0
        frame = frame.reshape(1, 224, 224, 3)

        prediction = self.model.predict(frame, verbose=0)
        return prediction[0][0]

    def handle_blink_action(self, count):
        print(f"\n👁️ Blink #{count}")

        if count == 1:
            send_to_nodemcu("LED_ON")

        elif count == 2:
            send_to_nodemcu("LED_OFF")

        elif count in BLINK_MESSAGES:
            message = BLINK_MESSAGES[count]
            pyautogui.alert(message, "Blink2Act Alert")
            send_pushbullet_notification(f"Blink {count}", message)

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            blink_prob = self.detect_blink(frame)

            current_time = time.time()
            if blink_prob > BLINK_THRESHOLD:
                if current_time - self.last_blink_time > BLINK_INTERVAL:
                    self.blink_count += 1
                    self.last_blink_time = current_time
                    self.handle_blink_action(self.blink_count)

            cv2.putText(
                frame,
                f"Blinks: {self.blink_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {blink_prob:.2f}",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow("Blink2Act", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()

# ======================================y
# MAIN FUNCTION
# ======================================

def main():
    print("🚀 Blink2Act System Starting")

    if not test_nodemcu_connection():
        choice = input("Continue without NodeMCU? (y/n): ")
        if choice.lower() != 'y':
            return

    model = load_blink_model()
    detector = BlinkDetector(model)

    input("Press ENTER to start...")
    detector.run()

# ======================================
# RUN
# ======================================

if __name__ == "__main__":
    main()
