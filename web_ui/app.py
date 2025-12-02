# web_ui/app.py
import io
from flask import Flask, jsonify, send_from_directory, request, abort, make_response
import sqlite3
import os
import csv
from datetime import datetime
from flask_cors import CORS

# === CONFIG ===
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DB_PATH = os.path.join(BASE_DIR, "face_recognition.db")         # existing DB
IMAGES_DIR = os.path.join(BASE_DIR, "attendance_images")        # existing folder
CSV_PATH = os.path.join(BASE_DIR, "attendance.csv")             # CSV file (if used)
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")  # web UI files
PAGE_SIZE = 50

app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")
CORS(app)  # allow cross-origin from local browser

# -------------------------
# Database utilities
# -------------------------
def ensure_db_tables():
    """
    Ensure the attendance table exists. Safe to call at startup and after reset.
    """
    try:
        conn = sqlite3.connect(DB_PATH, timeout=10)
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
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
    except Exception as e:
        # do not crash UI on startup — return the error via health check
        print("[WARN] ensure_db_tables failed:", e)
    finally:
        try:
            conn.close()
        except:
            pass

def get_db_connection():
    """
    Returns a sqlite3 connection with row_factory set. If DB file missing,
    create it and ensure table exists.
    """
    # If DB folder doesn't exist, try to create parent (unlikely but safe)
    db_dir = os.path.dirname(DB_PATH)
    if db_dir and not os.path.exists(db_dir):
        os.makedirs(db_dir, exist_ok=True)

    # If DB missing, create empty file and ensure tables
    if not os.path.exists(DB_PATH):
        # create empty file
        open(DB_PATH, "a").close()
        ensure_db_tables()

    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn

# -------------------------
# Small helpers
# -------------------------
def parse_date(s):
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except Exception:
        return None

def safe_remove_file(path):
    try:
        if os.path.exists(path) and os.path.isfile(path):
            os.remove(path)
            return True
    except Exception:
        pass
    return False

def safe_remove_all_files_in_dir(folder):
    """Remove only files (not subdirectories) inside folder."""
    deleted = 0
    if os.path.exists(folder):
        for fname in os.listdir(folder):
            fpath = os.path.join(folder, fname)
            if os.path.isfile(fpath):
                try:
                    os.remove(fpath)
                    deleted += 1
                except Exception:
                    pass
    return deleted

# -------------------------
# Routes / API
# -------------------------
@app.route("/")
def index():
    # serve index.html from static if present
    return send_from_directory(STATIC_DIR, "index.html")

@app.route("/reset_attendance", methods=["POST"])
def reset_attendance():
    """
    Reset attendance safely:
      - delete CSV_PATH if present
      - delete files under IMAGES_DIR (not subfolders)
      - clear attendance table (DELETE) and ensure table exists afterwards
    Returns JSON status.
    """
    # delete CSV if exists
    csv_deleted = False
    try:
        if os.path.exists(CSV_PATH):
            safe_remove_file(CSV_PATH)
            csv_deleted = True
    except Exception as e:
        # ignore, we'll report below
        print("[WARN] CSV removal failed:", e)

    # delete attendance images (only files)
    images_deleted = 0
    try:
        images_deleted = safe_remove_all_files_in_dir(IMAGES_DIR)
    except Exception as e:
        print("[WARN] Images cleanup failed:", e)

    # Reset DB table: delete rows if table exists; if not, create it
    try:
        conn = sqlite3.connect(DB_PATH, timeout=10)
        cur = conn.cursor()
        # If table exists, delete all rows; otherwise create it
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='attendance'")
        if cur.fetchone():
            cur.execute("DELETE FROM attendance")
        else:
            # create attendance table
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
    except Exception as e:
        # return 500 with explanation
        return jsonify({"status": "error", "message": f"DB reset failed: {e}"}), 500

    return jsonify({
        "status": "success",
        "csv_deleted": csv_deleted,
        "images_deleted": images_deleted,
        "message": "Attendance reset (CSV removed, attendance table cleared/recreated)."
    })

@app.route("/api/health")
def health():
    ok = True
    msg = "OK"
    try:
        # ensure DB and table exist before answering
        ensure_db_tables()
        conn = get_db_connection()
        conn.execute("SELECT 1")
        conn.close()
    except Exception as e:
        ok = False
        msg = str(e)
    return jsonify({"ok": ok, "msg": msg})

@app.route("/api/attendance")
def api_attendance():
    """
    GET /api/attendance
    Query params:
      - page (int)
      - per_page (int)
      - name (partial match)
      - date (YYYY-MM-DD)
      - sort (time|name|date) (prefix - for descending, e.g. -time)
    """
    page = max(1, int(request.args.get("page", 1)))
    per_page = min(200, int(request.args.get("per_page", PAGE_SIZE)))
    name_q = request.args.get("name")
    date_q = request.args.get("date")
    sort_q = request.args.get("sort", "time")  # default by time

    where = []
    params = []

    if name_q:
        where.append("name LIKE ?")
        params.append(f"%{name_q}%")
    if date_q:
        d = parse_date(date_q)
        if d:
            where.append("date = ?")
            params.append(d.isoformat())

    where_clause = "WHERE " + " AND ".join(where) if where else ""

    # build order
    order_field = "time"
    order_dir = "ASC"
    if sort_q:
        if sort_q.startswith("-"):
            order_dir = "DESC"
            s = sort_q[1:]
        else:
            s = sort_q
        if s in ("time", "name", "date"):
            order_field = s

    offset = (page - 1) * per_page

    try:
        conn = get_db_connection()
        cur = conn.cursor()

        # total
        total_q = f"SELECT COUNT(*) FROM attendance {where_clause}"
        cur.execute(total_q, params)
        total = cur.fetchone()[0] if cur.fetchone() is None else cur.execute(total_q, params).fetchone()[0]
        # (Note: the above is defensive; use simpler approach normally)
        # fetch rows
        q = f"""
            SELECT id, name, date, time, status, image_path
            FROM attendance
            {where_clause}
            ORDER BY {order_field} {order_dir}
            LIMIT ? OFFSET ?
        """
        cur.execute(q, params + [per_page, offset])
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return jsonify({
            "rows": rows,
            "page": page,
            "per_page": per_page,
            "total": total
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/persons")
def api_persons():
    """
    Return distinct known person names (from attendance table).
    """
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT DISTINCT name FROM attendance ORDER BY name")
        names = [r[0] for r in cur.fetchall()]
        conn.close()
        return jsonify({"persons": names})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/images/<path:filename>")
def serve_image(filename):
    """
    Serves saved attendance images from attendance_images folder.
    Access via /images/<filename>
    """
    safe_path = os.path.normpath(filename)
    # Prevent path traversal
    if ".." in safe_path or safe_path.startswith("/") or safe_path.startswith("\\"):
        abort(400)
    full_path = os.path.join(IMAGES_DIR, safe_path)
    if not os.path.exists(full_path) or not os.path.isfile(full_path):
        abort(404)
    return send_from_directory(IMAGES_DIR, safe_path)

@app.route("/api/export")
def api_export_csv():
    """
    Export attendance query as CSV download (filters supported same as /api/attendance)
    """
    name_q = request.args.get("name")
    date_q = request.args.get("date")

    where = []
    params = []
    if name_q:
        where.append("name LIKE ?")
        params.append(f"%{name_q}%")
    if date_q:
        d = parse_date(date_q)
        if d:
            where.append("date = ?")
            params.append(d.isoformat())
    where_clause = "WHERE " + " AND ".join(where) if where else ""

    try:
        conn = get_db_connection()
        cur = conn.cursor()
        q = f"SELECT id, name, date, time, status, image_path FROM attendance {where_clause} ORDER BY date, time"
        cur.execute(q, params)
        rows = cur.fetchall()
        conn.close()

        # build CSV in memory using StringIO and yield rows
        def generate():
            buf = io.StringIO()
            writer = csv.writer(buf)
            # header
            writer.writerow(["id", "name", "date", "time", "status", "image_path"])
            yield buf.getvalue()
            buf.seek(0); buf.truncate(0)
            for r in rows:
                writer.writerow([str(r[0]), r[1], r[2], r[3], r[4], r[5] or ""])
                yield buf.getvalue()
                buf.seek(0); buf.truncate(0)

        filename = f"attendance_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        response = make_response(generate())
        response.headers["Content-Disposition"] = f"attachment; filename={filename}"
        response.mimetype = "text/csv"
        return response
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# === static assets route fallback (so / loads index.html) ===
@app.errorhandler(404)
def not_found(e):
    # If request looks for a file under static, return static file if exists, otherwise index
    path = request.path.lstrip("/")
    candidate = os.path.join(STATIC_DIR, path)
    if os.path.exists(candidate) and os.path.isfile(candidate):
        return send_from_directory(STATIC_DIR, path)
    return send_from_directory(STATIC_DIR, "index.html")

if __name__ == "__main__":
    print("Starting UI server. DB:", DB_PATH)
    # Ensure DB exists & table present before starting
    ensure_db_tables()
    app.run(host="0.0.0.0", port=5000, debug=True)
