import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import pyautogui
import time
from pushbullet import Pushbullet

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

def send_pushbullet_notification(title, body):
    try:
        pb = Pushbullet(PUSHBULLET_API_KEY)
        pb.push_note(title, body)
        print(f"📱 Pushbullet sent: {body}")
    except Exception as e:
        print(f"❌ Pushbullet error: {e}")

def load_blink_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model file not found")
    model = load_model(MODEL_PATH)
    print("✅ Blink model loaded")
    return model

class BlinkDetector:
    def __init__(self, model):
        self.model = model
        self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            raise RuntimeError("Camera not accessible")

        self.blink_count = 0
        self.last_blink_time = 0
        self.running = True

        # Get model input size dynamically
        self.input_height = self.model.input_shape[1]
        self.input_width = self.model.input_shape[2]

    def detect_blink(self, frame):
        frame = cv2.resize(frame, (self.input_width, self.input_height))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = frame / 255.0
        frame = frame.reshape(1, self.input_height, self.input_width, 3)
        prediction = self.model.predict(frame, verbose=0)
        return prediction[0][0]

    def handle_blink_action(self, count):
        print(f"\n👁️ Blink #{count}")

        if count in BLINK_MESSAGES:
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

# ======================================
# MAIN FUNCTION
# ======================================

def main():
    print("🚀 Blink2Act System Starting")

    model = load_blink_model()
    detector = BlinkDetector(model)

    input("Press ENTER to start...")
    detector.run()

# ======================================
# RUN
# ======================================

if __name__ == "__main__":
    main()

