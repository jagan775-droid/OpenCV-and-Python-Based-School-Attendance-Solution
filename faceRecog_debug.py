#!/usr/bin/env python3
"""
Debug / Demo version of faceRecog:
- verbose logs for every candidate (distance + chosen)
- lower threshold and N_CONSISTENT for reliability in demo
- prints reasons when skipping save/log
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
import face_recognition
import sys

# ------------------------- PROJECT PATHS -------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
IMAGES_PATH = os.path.join(PROJECT_ROOT, "images")
DATABASE_FILE = os.path.join(PROJECT_ROOT, "face_recognition.db")
CSV_FILE = os.path.join(PROJECT_ROOT, "attendance.csv")
ATTENDANCE_IMAGE_DIR = os.path.join(PROJECT_ROOT, "attendance_images")
STATE_FILE = os.path.join(PROJECT_ROOT, "rate_state.json")

print("[INIT] PROJECT_ROOT:", PROJECT_ROOT)
print("[INIT] ATTENDANCE_IMAGE_DIR:", ATTENDANCE_IMAGE_DIR)
os.makedirs(ATTENDANCE_IMAGE_DIR, exist_ok=True)

# ------------------------- SETTINGS (demo-friendly) -------------------------
NO_FACE_SCREEN_SLEEP_TIME = 60
FRAME_RESIZE_FACTOR = 0.25
WINDOW_NAME = "Face Recognition DEBUG"
# Lower threshold for demo (less false negatives). For more strict use 0.45 or 0.4.
FACE_MATCH_THRESHOLD = 0.50
CSV_HOURLY_COOLDOWN = 3600
MOTION_DETECTION_THRESHOLD = 3000

# Stability parameters — set to 1 for demo (fast), increase for reliability
N_CONSISTENT = 1
POST_LOG_COOLDOWN = 5   # seconds (short cooldown for demo)

# ------------------------- STATE -------------------------
def load_state():
    try:
        if os.path.exists(STATE_FILE):
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        print("[WARN] load_state failed:", e)
    return {}

def save_state(state):
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
    except Exception as e:
        print("[WARN] save_state failed:", e)

state = load_state()

def should_save_photo(name):
    val = not bool(state.get(name, {}).get("photo_saved_once", False))
    print(f"[DEBUG] should_save_photo({name}) => {val}")
    return val

def save_photo_state(name, filename):
    state.setdefault(name, {})
    state[name]["photo_saved_once"] = True
    state[name]["photo_saved_path"] = filename
    save_state(state)

def should_write_csv(name):
    now = time.time()
    last = float(state.get(name, {}).get("last_csv_ts", 0) or 0)
    ok = (now - last) >= CSV_HOURLY_COOLDOWN
    print(f"[DEBUG] should_write_csv({name}) => {ok} (last={last})")
    return ok

def save_csv_state(name):
    state.setdefault(name, {})
    state[name]["last_csv_ts"] = str(time.time())
    save_state(state)

# ------------------------- FS / DB -------------------------
def ensure_csv():
    if not os.path.exists(CSV_FILE):
        try:
            with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["id", "name", "date", "time", "image_path"])
            print("[CSV] Created:", CSV_FILE)
        except Exception as e:
            print("[ERROR] Creating CSV failed:", e)

def init_db():
    try:
        conn = sqlite3.connect(DATABASE_FILE, timeout=10)
        cur = conn.cursor()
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
        print("[DB] Initialized/verified DB:", DATABASE_FILE)
    except Exception as e:
        print("[ERROR] init_db:", e)

# ------------------------- IMAGE HELPERS -------------------------
def safe_load_image_rgb(path):
    try:
        img = Image.open(path).convert("RGB")
        arr = np.array(img, dtype=np.uint8)
        return np.ascontiguousarray(arr)
    except Exception as e:
        print("[WARN] safe_load_image_rgb failed for", path, ":", e)
        return None

def save_cropped_face(frame, box, name):
    try:
        top, right, bottom, left = box
        h, w = frame.shape[:2]
        top = max(0, int(top)); left = max(0, int(left))
        bottom = min(h, int(bottom)); right = min(w, int(right))
        if bottom <= top or right <= left:
            print("[WARN] invalid crop coords", (top,right,bottom,left))
            return None
        face_img = frame[top:bottom, left:right]
        if face_img.size == 0:
            print("[WARN] empty face region")
            return None
        filename = f"{name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{uuid.uuid4().hex[:6]}.jpg"
        filepath = os.path.join(ATTENDANCE_IMAGE_DIR, filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        ok = cv2.imwrite(filepath, face_img)
        if not ok:
            print("[ERROR] cv2.imwrite failed for", filepath)
            return None
        print("[FS] Saved face image:", filepath)
        return filename
    except Exception as e:
        print("[ERROR] save_cropped_face:", e)
        return None

# ------------------------- ATTENDANCE -------------------------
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
        else:
            print(f"[DB] Already marked today for {name}")
        conn.close()
    except Exception as e:
        print("[ERROR] db_mark_once_per_day:", e)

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
        print(f"[LOGGED] {name} at {now_d} {now_t}")
    except Exception as e:
        print("[ERROR] csv_log_name:", e)

# ------------------------- UI HELPERS -------------------------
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

# ------------------------- MAIN LOOP (debug) -------------------------
def main():
    print("[INFO] Starting face recognition (DEBUG)")
    ensure_csv_and_db()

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
                    print("[WARN] could not load reference image:", path)
                    continue
                try:
                    encs = face_recognition.face_encodings(img)
                except Exception as e:
                    print("[WARN] face_encodings on", fn, "failed:", e)
                    encs = []
                if encs:
                    known_encodings.append(encs[0])
                    known_names.append(name)
                    print("[INFO] Loaded reference face:", name)
    else:
        print("[WARN] images folder missing:", IMAGES_PATH)

    print("[INFO] Known faces count:", len(known_encodings), "Names:", known_names)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] cannot open camera")
        sys.exit(1)

    prev_time = time.time()
    prev_gray = None

    # stability state:
    last_top_name = None
    consistent_count = 0
    last_logged_time = {}

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.02)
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

            # detect faces
            try:
                locations = face_recognition.face_locations(rgb_small)
            except Exception as e:
                locations = []
                print("[WARN] face_locations failed:", e)

            try:
                encs = face_recognition.face_encodings(rgb_small, locations) if locations else []
            except Exception as e:
                encs = []
                print("[WARN] face_encodings failed:", e)

            # For each detected face, compute distances and log debug
            frame_top_name = None
            frame_min_distance = None

            for i, (enc_small, loc) in enumerate(zip(encs, locations)):
                candidate_name = "Unknown"
                candidate_dist = None
                if known_encodings:
                    try:
                        distances = face_recognition.face_distance(known_encodings, enc_small)
                        idx = int(np.argmin(distances))
                        candidate_dist = float(distances[idx])
                        candidate_name = known_names[idx] if candidate_dist < FACE_MATCH_THRESHOLD else "Unknown"
                    except Exception as e:
                        print("[WARN] distance compare failed:", e)
                        candidate_name = "Unknown"

                # debug print per candidate
                print(f"[CANDIDATE] face#{i} -> name='{candidate_name}', dist={candidate_dist}")

                # scale to full frame for UI
                t, r, b, l = loc
                scale = 1.0 / FRAME_RESIZE_FACTOR
                top = int(round(t * scale)); right = int(round(r * scale))
                bottom = int(round(b * scale)); left = int(round(l * scale))

                color = (0,200,0) if candidate_name != "Unknown" else (0,0,255)
                draw_box(frame, left, top, right, bottom, color=color, thickness=2)
                label = f"{candidate_name} {candidate_dist:.2f}" if candidate_dist is not None else candidate_name
                draw_label(frame, left, max(top, 24), label, color=color)

                # pick best (lowest distance)
                if frame_top_name is None:
                    frame_top_name = candidate_name
                    frame_min_distance = candidate_dist
                else:
                    if candidate_dist is not None and (frame_min_distance is None or candidate_dist < frame_min_distance):
                        frame_top_name = candidate_name
                        frame_min_distance = candidate_dist

            # stability
            if frame_top_name is None:
                last_top_name = None
                consistent_count = 0
            else:
                if frame_top_name == last_top_name:
                    consistent_count += 1
                else:
                    last_top_name = frame_top_name
                    consistent_count = 1
            print(f"[STATE] frame_top_name={frame_top_name}, consistent_count={consistent_count}")

            # act when stable and known
            if frame_top_name and frame_top_name != "Unknown" and consistent_count >= N_CONSISTENT:
                name_to_log = frame_top_name
                last_time = last_logged_time.get(name_to_log, 0)
                if time.time() - last_time >= POST_LOG_COOLDOWN:
                    saved_filename = None
                    try:
                        if should_save_photo(name_to_log):
                            # find bounding box for that known match in encs/locations
                            found_box = None
                            for enc_small, loc in zip(encs, locations):
                                try:
                                    distances = face_recognition.face_distance(known_encodings, enc_small)
                                    idx = int(np.argmin(distances))
                                    if distances[idx] < FACE_MATCH_THRESHOLD and known_names[idx] == name_to_log:
                                        t, r, b, l = loc
                                        scale = 1.0 / FRAME_RESIZE_FACTOR
                                        top = int(round(t * scale)); right = int(round(r * scale))
                                        bottom = int(round(b * scale)); left = int(round(l * scale))
                                        found_box = (top, right, bottom, left)
                                        break
                                except Exception:
                                    continue
                            if found_box:
                                saved_filename = save_cropped_face(frame, found_box, name_to_log)
                                if saved_filename:
                                    save_photo_state(name_to_log, saved_filename)
                            else:
                                print("[WARN] Could not find a bounding box to save for", name_to_log)
                        else:
                            print(f"[INFO] Photo already saved once for {name_to_log}; using stored path")
                            saved_filename = state.get(name_to_log, {}).get("photo_saved_path")
                    except Exception as e:
                        print("[WARN] photo save error:", e)

                    # CSV log
                    try:
                        if should_write_csv(name_to_log):
                            csv_log_name(name_to_log, saved_filename)
                            save_csv_state(name_to_log)
                        else:
                            print(f"[INFO] CSV hourly cooldown active for {name_to_log}")
                    except Exception as e:
                        print("[WARN] csv logging failed:", e)

                    # DB mark
                    try:
                        db_mark_once_per_day(name_to_log, saved_filename)
                    except Exception as e:
                        print("[WARN] db mark failed:", e)

                    last_logged_time[name_to_log] = time.time()
                    print(f"[LOGGED] {name_to_log} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} (consistent_count={consistent_count})")
                else:
                    print(f"[INFO] Post-log cooldown active for {name_to_log}")
            # show FPS
            draw_fps(frame, fps)
            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[INFO] q pressed, exiting")
                break

    except KeyboardInterrupt:
        print("[INFO] interrupted")
    except Exception as e:
        print("[ERROR] main loop:", e)
    finally:
        try:
            save_state(state)
        except:
            pass
        try:
            cap.release()
        except:
            pass
        try:
            cv2.destroyAllWindows()
        except:
            pass
        print("[INFO] exiting")

# helpers
def ensure_csv_and_db():
    ensure_csv()
    init_db()

if __name__ == "__main__":
    # optional: remove rate_state.json once for demo if exists,
    # so saved-photo state resets and images will be saved again.
    if os.path.exists(STATE_FILE):
        try:
            print("[INIT] Removing existing rate_state.json for demo (to allow photo saves).")
            os.remove(STATE_FILE)
        except Exception as e:
            print("[WARN] Could not remove rate_state.json:", e)
    ensure_csv_and_db()
    main()
