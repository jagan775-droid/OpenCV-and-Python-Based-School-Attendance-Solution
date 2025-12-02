#!/usr/bin/env python3
"""
FINAL CLEAN VERSION – Only requirements:
 - Save ONLY first cropped image per person (once in lifetime)
 - No CSV at all
 - DB attendance once per day
 - Screen sleep after 60 seconds no face
 - Stable & simple
"""

import cv2
import face_recognition
import os
import time
import sqlite3
import ctypes
import uuid
import numpy as np
from datetime import datetime
from PIL import Image

# ---------------- CONFIG ----------------
IMAGES_PATH = "images"
DATABASE_FILE = "face_recognition.db"
ATTENDANCE_IMAGE_DIR = "attendance_images"

NO_FACE_SCREEN_SLEEP_TIME = 60
FRAME_RESIZE_FACTOR = 0.25
WINDOW_NAME = "Face Recognition"
FACE_MATCH_THRESHOLD = 0.6


# ---------------- INIT ----------------
def init_db():
    conn = sqlite3.connect(DATABASE_FILE, timeout=10)
    c = conn.cursor()

    c.execute("""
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


def ensure_image_dir():
    if not os.path.exists(ATTENDANCE_IMAGE_DIR):
        os.makedirs(ATTENDANCE_IMAGE_DIR)
        print("[FS] Created folder:", ATTENDANCE_IMAGE_DIR)


def ensure_saved_photos_tracker():
    """Create a tracker file containing names whose photos were already saved."""
    path = "saved_photos.txt"
    if not os.path.exists(path):
        open(path, "w").close()
    return path


def load_saved_photos_list(path):
    """Load list of names whose first photo is already saved."""
    with open(path, "r") as f:
        return set(line.strip() for line in f.readlines())


def save_name_as_saved(path, name):
    with open(path, "a") as f:
        f.write(name + "\n")


# ---------------- IMAGE UTILS ----------------
def safe_load_image_rgb(path):
    try:
        img = Image.open(path).convert("RGB")
        arr = np.array(img, dtype=np.uint8)
        return np.ascontiguousarray(arr)
    except Exception as e:
        print("[ERROR] Failed to load:", path, e)
        return None


def save_cropped_face(frame, box, name):
    try:
        top, right, bottom, left = box
        h, w = frame.shape[:2]

        top = max(0, top)
        left = max(0, left)
        bottom = min(h, bottom)
        right = min(w, right)

        cropped = frame[top:bottom, left:right]
        if cropped.size == 0:
            return None

        filename = f"{name}_{uuid.uuid4().hex[:6]}.jpg"
        path = os.path.join(ATTENDANCE_IMAGE_DIR, filename)
        cv2.imwrite(path, cropped)
        print(f"[PHOTO] Saved first photo of {name} → {path}")
        return path
    except:
        return None


# ---------------- ATTENDANCE ----------------
def db_mark_attendance_once_per_day(name, image_path=None):
    try:
        conn = sqlite3.connect(DATABASE_FILE)
        c = conn.cursor()

        today = str(datetime.now().date())
        time_now = datetime.now().strftime("%H:%M:%S")

        c.execute("SELECT id FROM attendance WHERE name=? AND date=?", (name, today))
        exists = c.fetchone()

        if exists is None:
            c.execute("""
                INSERT INTO attendance (name, date, time, status, image_path)
                VALUES (?, ?, ?, ?, ?)
            """, (name, today, time_now, "Present", image_path))

            conn.commit()
            print(f"[DB] Attendance marked for {name} at {time_now}")

        conn.close()

    except Exception as e:
        print("[ERROR] DB:", e)


# ---------------- SCREEN CONTROL ----------------
def turn_screen_off():
    try:
        ctypes.windll.user32.SendMessageW(0xFFFF, 0x112, 0xF170, 2)
        print("[SCREEN] Turned off")
    except:
        print("[WARN] Could not turn off screen")


def wake_screen():
    try:
        ctypes.windll.user32.mouse_event(1, 1, 0, 0, 0)
        ctypes.windll.user32.mouse_event(1, -1, 0, 0, 0)
        print("[SCREEN] Wake")
    except:
        print("[WARN] Could not wake screen")


# ============================================================
#                       MAIN PROGRAM
# ============================================================
print("[INFO] Loading system...")

init_db()
ensure_image_dir()
saved_list_path = ensure_saved_photos_tracker()
saved_names = load_saved_photos_list(saved_list_path)

# ---------------- Load known faces ----------------
known_enc = []
known_names = []

if os.path.isdir(IMAGES_PATH):
    for f in os.listdir(IMAGES_PATH):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            name = os.path.splitext(f)[0]
            img = safe_load_image_rgb(os.path.join(IMAGES_PATH, f))
            if img is None:
                continue
            encs = face_recognition.face_encodings(img)
            if encs:
                known_enc.append(encs[0])
                known_names.append(name)
                print("[INFO] Loaded face:", name)

print(f"[INFO] Total known faces: {len(known_enc)}")

# ---------------- Start webcam ----------------
video = cv2.VideoCapture(0)
if not video.isOpened():
    print("[ERROR] Webcam not found")
    exit()

last_face_time = time.time()
screen_sleeping = False

print("[INFO] Running... Press Q to quit.")

while True:
    ret, frame = video.read()
    if not ret:
        break

    small = cv2.resize(frame, (0, 0), fx=FRAME_RESIZE_FACTOR, fy=FRAME_RESIZE_FACTOR)
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    locs = face_recognition.face_locations(rgb_small)
    encs = face_recognition.face_encodings(rgb_small, locs)

    if locs:
        if screen_sleeping:
            wake_screen()
            screen_sleeping = False

        last_face_time = time.time()

        for enc, loc in zip(encs, locs):
            name = "Unknown"

            if known_enc:
                dist = face_recognition.face_distance(known_enc, enc)
                idx = np.argmin(dist)
                if dist[idx] < FACE_MATCH_THRESHOLD:
                    name = known_names[idx]

            # Scale box to full frame
            t, r, b, l = loc
            s = int(1 / FRAME_RESIZE_FACTOR)
            t, r, b, l = t*s, r*s, b*s, l*s
            box = (t, r, b, l)

            # Only save FIRST photo ever
            if name != "Unknown" and name not in saved_names:
                saved_path = save_cropped_face(frame, box, name)
                if saved_path:
                    save_name_as_saved(saved_list_path, name)
                    saved_names.add(name)

                db_mark_attendance_once_per_day(name, saved_path)

            # Draw box
            cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
            cv2.putText(frame, name, (l, b + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    else:
        if not screen_sleeping and (time.time() - last_face_time) > NO_FACE_SCREEN_SLEEP_TIME:
            turn_screen_off()
            screen_sleeping = True

    cv2.imshow(WINDOW_NAME, frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
