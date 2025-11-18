import cv2
import face_recognition
import os
import time
from datetime import datetime
from PIL import Image
import numpy as np
import ctypes
import sqlite3
import uuid
import csv

# ============================================================
#                    CONFIGURATION
# ============================================================
IMAGES_PATH = "images"
DATABASE_FILE = "face_recognition.db"
CSV_FILE = "attendance.csv"
ATTENDANCE_IMAGE_DIR = "attendance_images"

NO_FACE_SCREEN_SLEEP_TIME = 60     # 1 minute
FRAME_RESIZE_FACTOR = 0.25
WINDOW_NAME = "Face Recognition"
FACE_MATCH_THRESHOLD = 0.6


# ============================================================
#                    INITIAL SETUP
# ============================================================
def init_db():
    """Create DB table and enable WAL mode."""
    conn = sqlite3.connect(DATABASE_FILE, timeout=10)
    cursor = conn.cursor()

    try:
        cursor.execute("PRAGMA journal_mode=WAL;")
    except:
        pass

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            status TEXT NOT NULL,
            image_path TEXT
        )
    """)

    conn.commit()
    conn.close()
    print("[DB] Ready.")


def ensure_csv():
    """Create CSV file if missing."""
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "name", "date", "time", "image_path"])
        print("[CSV] Created.")


def ensure_image_dir():
    if not os.path.exists(ATTENDANCE_IMAGE_DIR):
        os.makedirs(ATTENDANCE_IMAGE_DIR)
        print("[FS] Created directory for cropped faces.")


# ============================================================
#                    IMAGE PROCESSING
# ============================================================
def safe_load_image_rgb(path):
    """Safe loader for known faces."""
    try:
        img = Image.open(path).convert("RGB")
        arr = np.array(img, dtype=np.uint8)
        return np.ascontiguousarray(arr)
    except:
        print(f"[ERROR] Cannot load: {path}")
        return None


def save_cropped_face(frame, box, name):
    """Save detected face image."""
    try:
        top, right, bottom, left = box
        h, w = frame.shape[:2]

        top = max(0, top)
        left = max(0, left)
        bottom = min(h, bottom)
        right = min(w, right)

        face_img = frame[top:bottom, left:right]
        if face_img.size == 0:
            return None

        filename = f"{name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{uuid.uuid4().hex[:6]}.jpg"
        filepath = os.path.join(ATTENDANCE_IMAGE_DIR, filename)
        cv2.imwrite(filepath, face_img)

        return filepath
    except:
        return None


# ============================================================
#                    ATTENDANCE SYSTEM
# ============================================================
def db_mark_attendance_once_per_day(name, image_path=None):
    """Add attendance only once per day."""
    try:
        conn = sqlite3.connect(DATABASE_FILE, timeout=10)
        cursor = conn.cursor()

        today = str(datetime.now().date())
        now_time = datetime.now().strftime("%H:%M:%S")

        cursor.execute("SELECT id FROM attendance WHERE name=? AND date=?", (name, today))
        existing = cursor.fetchone()

        if existing is None:
            cursor.execute("""
                INSERT INTO attendance (name, date, time, status, image_path)
                VALUES (?, ?, ?, ?, ?)
            """, (name, today, now_time, "Present", image_path))

            conn.commit()
            print(f"[DB] Attendance marked: {name} at {now_time}")

    except Exception as e:
        print("[ERROR] DB:", e)
    finally:
        try:
            conn.close()
        except:
            pass


def csv_log_detection(name, image_path=None):
    """Log every detection to CSV."""
    try:
        next_id = 30

        if os.path.exists(CSV_FILE):
            with open(CSV_FILE, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
                if len(rows) > 1:
                    try:
                        next_id = int(rows[-1][0]) + 1
                    except:
                        next_id = len(rows)

        now_date = str(datetime.now().date())
        now_time = datetime.now().strftime("%H:%M:%S")

        with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([next_id, name, now_date, now_time, image_path or ""])

        print(f"[CSV] Logged: {name} at {now_time}")

    except Exception as e:
        print("[ERROR] CSV:", e)


# ============================================================
#                    SCREEN CONTROL
# ============================================================
def turn_screen_off():
    try:
        ctypes.windll.user32.SendMessageW(0xFFFF, 0x112, 0xF170, 2)
    except:
        print("[WARN] Cannot turn screen OFF.")


def wake_screen():
    try:
        ctypes.windll.user32.mouse_event(1, 1, 0, 0, 0)
        ctypes.windll.user32.mouse_event(1, -1, 0, 0, 0)
    except:
        print("[WARN] Cannot wake screen.")


# ============================================================
#                    LOAD KNOWN FACES
# ============================================================
print("[INFO] Loading known faces...")

init_db()
ensure_csv()
ensure_image_dir()

known_encodings = []
known_names = []

if os.path.isdir(IMAGES_PATH):
    for f in sorted(os.listdir(IMAGES_PATH)):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            name = os.path.splitext(f)[0].replace("_", " ").strip()
            print(f"[INFO] Encoding: {name}")

            img = safe_load_image_rgb(os.path.join(IMAGES_PATH, f))
            if img is None:
                continue

            try:
                enc = face_recognition.face_encodings(img)
                if enc:
                    known_encodings.append(enc[0])
                    known_names.append(name)
            except:
                print("[ERROR] Encoding failed")

print(f"[INFO] Loaded {len(known_encodings)} known faces.")


# ============================================================
#                    START RECOGNITION
# ============================================================
print("[INFO] Starting webcam... Press 'q' to quit.")

video = cv2.VideoCapture(0)
if not video.isOpened():
    print("[ERROR] Webcam not found.")
    exit()

last_face_time = time.time()
screen_sleeping = False

while True:
    ret, frame = video.read()
    if not ret:
        print("[ERROR] Webcam read failed.")
        break

    small = cv2.resize(frame, (0, 0), fx=FRAME_RESIZE_FACTOR, fy=FRAME_RESIZE_FACTOR)
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    face_locs = face_recognition.face_locations(rgb_small)
    face_encs = face_recognition.face_encodings(rgb_small, face_locs)

    if face_locs:
        if screen_sleeping:
            wake_screen()
            print("[INFO] Face detected → waking screen.")
            screen_sleeping = False

        last_face_time = time.time()

        for enc, loc in zip(face_encs, face_locs):
            name = "Unknown"

            if known_encodings:
                distances = face_recognition.face_distance(known_encodings, enc)
                best = np.argmin(distances)
                if distances[best] < FACE_MATCH_THRESHOLD:
                    name = known_names[best]

            # scale coordinates
            top, right, bottom, left = loc
            scale = int(1 / FRAME_RESIZE_FACTOR)
            top *= scale
            right *= scale
            bottom *= scale
            left *= scale

            if name != "Unknown":
                saved_path = save_cropped_face(frame, (top, right, bottom, left), name)
                csv_log_detection(name, saved_path)
                db_mark_attendance_once_per_day(name, saved_path)

            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    else:
        # no face detected for over 1 minute
        if not screen_sleeping and (time.time() - last_face_time) > NO_FACE_SCREEN_SLEEP_TIME:
            print("[INFO] No face → Screen OFF")
            turn_screen_off()
            screen_sleeping = True

    cv2.imshow(WINDOW_NAME, frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()