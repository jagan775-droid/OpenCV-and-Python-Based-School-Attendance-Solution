#!/usr/bin/env python3
"""
faceRecog.py - improved version

Key improvements:
 - attendance cropped images saved reliably into attendance_images/
 - DB & CSV store the image filename (basename) so the web UI can serve it
 - Camera-based proximity: wake/sleep display using face detection + motion
 - Screen stays awake for SCREEN_ON_DURATION seconds after detection
 - Photo saved once/day per person; CSV logged once per hour per person
 - Robust error handling and diagnostic prints
"""

import os
import time
import json
import uuid
import csv
import sqlite3
from datetime import datetime
from PIL import Image
import numpy as np
import cv2
import ctypes
import face_recognition
import signal
import sys

# -------------------- CONFIGURATION --------------------
IMAGES_PATH = "images"
DATABASE_FILE = "face_recognition.db"
CSV_FILE = "attendance.csv"
ATTENDANCE_IMAGE_DIR = "attendance_images"
STATE_FILE = "rate_state.json"       # stores last csv photo times

NO_FACE_SCREEN_SLEEP_TIME = 60       # seconds before turning screen off
SCREEN_ON_DURATION = 8               # seconds to keep screen on after a detection
FRAME_RESIZE_FACTOR = 0.25
WINDOW_NAME = "Face Recognition PRO"
FACE_MATCH_THRESHOLD = 0.6
CSV_HOURLY_COOLDOWN = 3600           # seconds (1 hour)
MOTION_DETECTION_THRESHOLD = 3000    # tuned: number of changed pixels to consider 'nearby motion'

# -------------------- STATE & RATE LIMITERS --------------------
def load_state():
    try:
        if os.path.exists(STATE_FILE):
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        print(f"[WARN] load_state failed: {e}")
    return {}

def save_state(state):
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
    except Exception as e:
        print(f"[WARN] save_state failed: {e}")

state = load_state()

def should_save_photo(name):
    return not bool(state.get(name, {}).get("photo_saved_once", False))

def save_photo_state(name, filename):
    state.setdefault(name, {})
    state[name]["photo_saved_once"] = True
    state[name]["photo_saved_path"] = filename
    save_state(state)

def should_write_csv(name):
    now = time.time()
    last = float(state.get(name, {}).get("last_csv_ts", 0) or 0)
    return (now - last) >= CSV_HOURLY_COOLDOWN

def save_csv_state(name):
    state.setdefault(name, {})
    state[name]["last_csv_ts"] = str(time.time())
    save_state(state)

# -------------------- FILESYSTEM / DB SETUP --------------------
def ensure_csv():
    if not os.path.exists(CSV_FILE):
        try:
            with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["id", "name", "date", "time", "image_path"])
            print(f"[CSV] Created {CSV_FILE}")
        except Exception as e:
            print(f"[ERROR] Creating CSV failed: {e}")

def ensure_image_dir():
    if not os.path.exists(ATTENDANCE_IMAGE_DIR):
        try:
            os.makedirs(ATTENDANCE_IMAGE_DIR, exist_ok=True)
            print(f"[FS] Created folder: {ATTENDANCE_IMAGE_DIR}")
        except Exception as e:
            print(f"[ERROR] Could not create folder {ATTENDANCE_IMAGE_DIR}: {e}")

def init_db():
    try:
        conn = sqlite3.connect(DATABASE_FILE, timeout=10)
        cur = conn.cursor()
        try:
            cur.execute("PRAGMA journal_mode=WAL;")
        except Exception:
            pass
        cur.execute("""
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
        print("[DB] Initialized/verified database.")
    except Exception as e:
        print(f"[ERROR] init_db: {e}")

# -------------------- IMAGE HELPERS --------------------
def safe_load_image_rgb(path):
    try:
        img = Image.open(path).convert("RGB")
        arr = np.array(img, dtype=np.uint8)
        return np.ascontiguousarray(arr)
    except Exception as e:
        print(f"[WARN] safe_load_image_rgb failed for {path}: {e}")
        return None

def save_cropped_face(frame, box, name):
    """
    Save cropped face image.
    - frame: full-size BGR image
    - box: (top, right, bottom, left) in pixel coords (ints)
    Returns basename filename on success, None on failure.
    """
    try:
        top, right, bottom, left = box
        h, w = frame.shape[:2]
        top = max(0, int(top)); left = max(0, int(left))
        bottom = min(h, int(bottom)); right = min(w, int(right))
        if bottom <= top or right <= left:
            return None

        face_img = frame[top:bottom, left:right]
        if face_img.size == 0:
            return None

        filename = f"{name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{uuid.uuid4().hex[:6]}.jpg"
        filepath = os.path.join(ATTENDANCE_IMAGE_DIR, filename)
        ok = cv2.imwrite(filepath, face_img)
        if ok:
            # store only basename (so web UI can request /images/<basename>)
            return filename
        else:
            print(f"[ERROR] cv2.imwrite returned False for {filepath}")
            return None
    except Exception as e:
        print(f"[ERROR] save_cropped_face failed: {e}")
        return None

# -------------------- ATTENDANCE / CSV --------------------
def db_mark_once_per_day(name, image_filename):
    try:
        conn = sqlite3.connect(DATABASE_FILE, timeout=10)
        cur = conn.cursor()
        today = str(datetime.now().date())
        now_t = datetime.now().strftime("%H:%M:%S")
        cur.execute("SELECT id FROM attendance WHERE name=? AND date=?", (name, today))
        if cur.fetchone() is None:
            cur.execute("INSERT INTO attendance (name, date, time, status, image_path) VALUES (?, ?, ?, ?, ?)",
                        (name, today, now_t, "Present", image_filename))
            conn.commit()
            print(f"[DB] Marked attendance for {name} at {now_t}")
        conn.close()
    except Exception as e:
        print(f"[ERROR] db_mark_once_per_day: {e}")

def csv_log_name(name, image_filename):
    try:
        next_id = 1
        if os.path.exists(CSV_FILE):
            with open(CSV_FILE, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
                if len(rows) > 1:
                    try:
                        last = rows[-1]
                        next_id = int(last[0]) + 1
                    except Exception:
                        next_id = len(rows)
        now_d = str(datetime.now().date())
        now_t = datetime.now().strftime("%H:%M:%S")
        with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([next_id, name, now_d, now_t, image_filename or ""])
        print(f"[CSV] Logged {name} at {now_t}")
    except Exception as e:
        print(f"[ERROR] csv_log_name: {e}")

# -------------------- DISPLAY (Windows) --------------------
def turn_screen_off():
    try:
        ctypes.windll.user32.SendMessageW(0xFFFF, 0x112, 0xF170, 2)
        print("[INFO] Screen off requested.")
    except Exception as e:
        print(f"[WARN] turn_screen_off failed: {e}")

def wake_screen():
    try:
        ctypes.windll.user32.mouse_event(1, 1, 0, 0, 0)
        ctypes.windll.user32.mouse_event(1, -1, 0, 0, 0)
        print("[INFO] Wake screen (mouse nudge).")
    except Exception as e:
        print(f"[WARN] wake_screen failed: {e}")

# -------------------- UI DRAW HELPERS --------------------
def draw_box(img, left, top, right, bottom, color=(0,255,0), thickness=2):
    try:
        cv2.rectangle(img, (left, top), (right, bottom), color, thickness, cv2.LINE_AA)
    except Exception:
        pass

def draw_label(img, left, top, text, color=(0,255,0)):
    try:
        font = cv2.FONT_HERSHEY_DUPLEX
        scale = 0.7
        thickness = 1
        (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
        cv2.rectangle(img, (left, top - h - 8), (left + w + 8, top), color, -1, cv2.LINE_AA)
        cv2.putText(img, text, (left + 4, top - 4), font, scale, (255,255,255), thickness, cv2.LINE_AA)
    except Exception:
        pass

def draw_fps(img, fps):
    try:
        cv2.putText(img, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2, cv2.LINE_AA)
    except Exception:
        pass

# -------------------- MAIN LOOP --------------------
def main():
    print("[INFO] Starting face recognition (PRO).")
    ensure_csv()
    ensure_image_dir()
    init_db()

    # load known faces
    known_encodings = []
    known_names = []
    if os.path.isdir(IMAGES_PATH):
        for fn in sorted(os.listdir(IMAGES_PATH)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                name = os.path.splitext(fn)[0]
                path = os.path.join(IMAGES_PATH, fn)
                img = safe_load_image_rgb(path)
                if img is None:
                    print(f"[WARN] Could not load reference image: {path}")
                    continue
                try:
                    encs = face_recognition.face_encodings(img)
                except Exception as e:
                    print(f"[WARN] face_encodings on {fn} failed: {e}")
                    encs = []
                if encs:
                    known_encodings.append(encs[0])
                    known_names.append(name)
                    print(f"[INFO] Loaded reference face: {name}")
    else:
        print(f"[WARN] images folder missing: {IMAGES_PATH}")

    print(f"[INFO] {len(known_encodings)} known faces ready.")

    # camera open
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        sys.exit(1)

    prev_time = time.time()
    last_face_time = time.time()
    screen_sleeping = False
    last_proximity_time = 0

    # motion detection buffer: use a blurred grayscale previous frame
    prev_gray = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            now = time.time()
            dt = now - prev_time
            fps = 1.0/dt if dt > 1e-6 else 0.0
            prev_time = now

            # small frame for detection (speed)
            try:
                small = cv2.resize(frame, (0,0), fx=FRAME_RESIZE_FACTOR, fy=FRAME_RESIZE_FACTOR)
                rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            except Exception:
                rgb_small = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # face locations + encodings (safe)
            try:
                locations = face_recognition.face_locations(rgb_small)
            except Exception as e:
                locations = []
                print(f"[WARN] face_locations failed: {e}")

            try:
                encs = face_recognition.face_encodings(rgb_small, locations) if locations else []
            except Exception as e:
                encs = []
                print(f"[WARN] face_encodings failed: {e}")

            # simple motion detection on full frame as proximity supplement
            motion_detected = False
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray_blur = cv2.GaussianBlur(gray, (21,21), 0)
                if prev_gray is None:
                    prev_gray = gray_blur
                diff = cv2.absdiff(prev_gray, gray_blur)
                _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                motion_score = int(np.sum(thresh) / 255)  # number of changed pixels
                prev_gray = gray_blur
                if motion_score > MOTION_DETECTION_THRESHOLD:
                    motion_detected = True
            except Exception:
                motion_detected = False

            faces_detected = len(locations) > 0
            proximity = faces_detected or motion_detected

            if proximity:
                last_proximity_time = time.time()
                last_face_time = time.time()
                if screen_sleeping:
                    wake_screen()
                    screen_sleeping = False
                    print("[INFO] Screen awakened by proximity.")

            # process each detected face
            for enc, loc in zip(encs, locations):
                # default unknown
                name = "Unknown"
                if known_encodings:
                    try:
                        distances = face_recognition.face_distance(known_encodings, enc)
                        if len(distances) > 0:
                            idx = int(np.argmin(distances))
                            if distances[idx] < FACE_MATCH_THRESHOLD:
                                name = known_names[idx]
                    except Exception as e:
                        print(f"[WARN] face_distance error: {e}")
                        name = "Unknown"

                # convert loc (top,right,bottom,left) from small frame to full frame
                t, r, b, l = loc
                scale = 1.0 / FRAME_RESIZE_FACTOR
                top = int(round(t * scale))
                right = int(round(r * scale))
                bottom = int(round(b * scale))
                left = int(round(l * scale))

                color = (0,200,0) if name != "Unknown" else (0,0,255)
                draw_box(frame, left, top, right, bottom, color=color, thickness=2)
                draw_label(frame, left, max(top, 24), name, color=color)

                if name != "Unknown":
                    saved_filename = None
                    # save photo once per day (if allowed)
                    try:
                        if should_save_photo(name):
                            saved_filename = save_cropped_face(frame, (top, right, bottom, left), name)
                            if saved_filename:
                                save_photo_state(name, saved_filename)
                                print(f"[FS] Saved: {saved_filename}")
                            else:
                                print("[WARN] save_cropped_face returned None")
                        else:
                            saved_filename = state.get(name, {}).get("photo_saved_path")
                    except Exception as e:
                        print(f"[WARN] Photo saving error: {e}")

                    # CSV log once per hour
                    try:
                        if should_write_csv(name):
                            csv_log_name(name, saved_filename)
                            save_csv_state(name)
                    except Exception as e:
                        print(f"[WARN] CSV logging failed: {e}")

                    # DB mark once per day
                    try:
                        db_mark_once_per_day(name, saved_filename)
                    except Exception as e:
                        print(f"[WARN] DB mark failed: {e}")

            # If no face and no proximity for long -> turn screen off
            if (not screen_sleeping) and ((time.time() - last_proximity_time) > SCREEN_ON_DURATION) and ((time.time() - last_face_time) > NO_FACE_SCREEN_SLEEP_TIME):
                try:
                    turn_screen_off()
                except Exception:
                    pass
                screen_sleeping = True

            # overlay fps
            draw_fps(frame, fps)

            # show the frame
            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] 'q' pressed - exit")
                break

    except KeyboardInterrupt:
        print("[INFO] Interrupted by user.")
    except Exception as e:
        print(f"[ERROR] Main loop exception: {e}")
    finally:
        try:
            save_state(state)
        except Exception:
            pass
        try:
            cap.release()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        print("[INFO] Exiting.")

if __name__ == "__main__":
    main()
