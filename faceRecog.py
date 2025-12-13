#!/usr/bin/env python3
"""
faceRecog.py - patched to:
 - DB attendance: once per day per person (unchanged)
 - CSV attendance: once per run per person (no repeated writes every second)
 - Photo saved: once per run per person into attendance_images/
 - Web UI friendly: DB and CSV store only the basename of the saved image
 - Keeps screen wake/sleep behavior and robust error handling
"""

import os
import time
import json
import uuid
import csv
import sqlite3
import sys
import signal
from datetime import datetime
from PIL import Image
import numpy as np
import cv2
import ctypes
import face_recognition

# -------------------- CONFIGURATION --------------------
IMAGES_PATH = "images"
DATABASE_FILE = "face_recognition.db"
CSV_FILE = "attendance.csv"
ATTENDANCE_IMAGE_DIR = "attendance_images"

NO_FACE_SCREEN_SLEEP_TIME = 60       # seconds before turning screen off
SCREEN_ON_DURATION = 8              # seconds to keep screen on after a detection
FRAME_RESIZE_FACTOR = 0.25
WINDOW_NAME = "Face Recognition PRO"
FACE_MATCH_THRESHOLD = 0.6

# -------------------- STATE --------------------
# This run's id — used to ensure we only write CSV/save photo once per run per person
RUN_ID = uuid.uuid4().hex
# In-memory trackers for this run (not persisted)
csv_logged_in_run = set()     # names that have been CSV-logged in this run
photo_saved_in_run = set()    # names whose photo has been saved in this run

# A small persistent per-person state file (keeps historical info if you want)
STATE_FILE = "rate_state.json"
def load_state():
    try:
        if os.path.exists(STATE_FILE):
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {}

def save_state(state):
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
    except Exception:
        pass

state = load_state()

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
            return filename  # store basename only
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

def csv_log_once_per_run(name, image_filename):
    """
    Log a single CSV row for 'name' once per script run.
    """
    if name in csv_logged_in_run:
        return False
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
        csv_logged_in_run.add(name)
        print(f"[CSV] (run) Logged {name} at {now_t}")
        return True
    except Exception as e:
        print(f"[ERROR] csv_log_once_per_run: {e}")
        return False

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

# -------------------- SIGNAL / CLEANUP --------------------
cap = None
def cleanup_and_exit(code=0):
    global cap
    try:
        if cap is not None:
            cap.release()
    except Exception:
        pass
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass
    # persist minimal state if desired
    try:
        save_state(state)
    except Exception:
        pass
    print("[INFO] Exiting.")
    sys.exit(code)

def sigint_handler(sig, frame):
    print("\n[INFO] SIGINT -> exiting")
    cleanup_and_exit(0)

signal.signal(signal.SIGINT, sigint_handler)

# -------------------- MAIN LOOP --------------------
def main():
    global cap
    print("[INFO] Starting faceRecog (single-run CSV/photo behavior).")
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

    print(f"[INFO] {len(known_encodings)} known faces ready. RUN_ID={RUN_ID[:8]}")

    # open camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        cleanup_and_exit(1)

    prev_time = time.time()
    last_face_time = time.time()
    screen_sleeping = False
    last_proximity_time = 0

    # simple motion detection buffer
    prev_gray = None
    MOTION_DETECTION_THRESHOLD = 3000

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

            # small frame for detection
            try:
                small = cv2.resize(frame, (0,0), fx=FRAME_RESIZE_FACTOR, fy=FRAME_RESIZE_FACTOR)
                rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            except Exception:
                rgb_small = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # face detection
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

            # motion detection (optional)
            motion_detected = False
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray_blur = cv2.GaussianBlur(gray, (21, 21), 0)
                if prev_gray is None:
                    prev_gray = gray_blur
                diff = cv2.absdiff(prev_gray, gray_blur)
                _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                motion_score = int(np.sum(thresh) / 255)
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

            # process detections
            for enc, loc in zip(encs, locations):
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

                # scale to full frame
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
                    # Save photo once per run per person
                    saved_filename = None
                    if name not in photo_saved_in_run:
                        try:
                            saved_filename = save_cropped_face(frame, (top, right, bottom, left), name)
                            if saved_filename:
                                photo_saved_in_run.add(name)
                                print(f"[FS] Saved photo for {name}: {saved_filename}")
                            else:
                                print("[WARN] save_cropped_face returned None")
                        except Exception as e:
                            print(f"[WARN] Photo save error: {e}")
                    else:
                        # pick last saved filename from state if exists (not required)
                        saved_filename = state.get(name, {}).get("photo_saved_path")

                    # CSV: once per run per person
                    try:
                        csv_written = csv_log_once_per_run(name, saved_filename)
                    except Exception as e:
                        print(f"[WARN] CSV log error: {e}")

                    # DB: once per day per person
                    try:
                        db_mark_once_per_day(name, saved_filename)
                    except Exception as e:
                        print(f"[WARN] DB mark failed: {e}")

            # auto-turn screen off if no proximity for a while
            if (not screen_sleeping) and ((time.time() - last_proximity_time) > SCREEN_ON_DURATION) and ((time.time() - last_face_time) > NO_FACE_SCREEN_SLEEP_TIME):
                try:
                    turn_screen_off()
                except Exception:
                    pass
                screen_sleeping = True

            # overlay fps
            draw_fps(frame, fps)

            # show frame
            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] 'q' pressed - exit")
                break

    except KeyboardInterrupt:
        print("[INFO] Interrupted by user.")
    except Exception as e:
        print(f"[ERROR] Main loop exception: {e}")
    finally:
        # Save state (optional)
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
