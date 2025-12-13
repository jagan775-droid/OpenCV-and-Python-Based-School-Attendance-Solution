# web_ui/app.py
import io
import uuid
import os
import csv
from datetime import datetime
from flask import Flask, jsonify, send_from_directory, request, abort, make_response
import sqlite3
from flask_cors import CORS

print(">>> THIS IS THE LATEST UPDATED app.py <<<")

# Optional dependencies
try:
    import pandas as pd
except:
    pd = None

try:
    from fpdf import FPDF
except:
    FPDF = None

app = Flask(__name__)

# ---------------- CONFIG ----------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DB_PATH = os.path.join(BASE_DIR, "face_recognition.db")
IMAGES_DIR = os.path.join(BASE_DIR, "attendance_images")
CSV_PATH = os.path.join(BASE_DIR, "attendance.csv")
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
PAGE_SIZE = 50

# Ensure directories exist
os.makedirs(IMAGES_DIR, exist_ok=True)
if os.path.dirname(DB_PATH):
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

# ---------------- APP INIT ----------------
app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")
CORS(app)

# ---------------- DATABASE ----------------
def ensure_db_tables():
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
        print("DB init error:", e)
    finally:
        try: conn.close()
        except: pass

def get_db_connection():
    if not os.path.exists(DB_PATH):
        open(DB_PATH, "a").close()
        ensure_db_tables()
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn

def parse_date(s):
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except:
        return None

def safe_remove_file(path):
    try:
        if os.path.isfile(path):
            os.remove(path)
            return True
    except:
        pass
    return False

def safe_remove_all_files_in_dir(folder):
    count = 0
    if os.path.exists(folder):
        for f in os.listdir(folder):
            fp = os.path.join(folder, f)
            try:
                if os.path.isfile(fp):
                    os.remove(fp)
                    count += 1
            except:
                pass
    return count

# ---------------- ROUTES ----------------
@app.route("/attendance_images/<path:filename>")
def serve_images(filename):
    return send_from_directory(IMAGES_DIR, filename)

@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")

@app.route("/reset_attendance", methods=["POST"])
def reset_attendance():
    csv_deleted = safe_remove_file(CSV_PATH)
    images_deleted = safe_remove_all_files_in_dir(IMAGES_DIR)

    try:
        conn = get_db_connection()
        conn.execute("DELETE FROM attendance")
        conn.commit()
        conn.close()
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

    return jsonify({
        "status": "success",
        "csv_deleted": csv_deleted,
        "images_deleted": images_deleted
    })

@app.route("/images/<path:filename>")
def serve_image(filename):
    safe = os.path.normpath(filename)
    if ".." in safe:
        abort(400)
    full = os.path.join(IMAGES_DIR, safe)
    if not os.path.isfile(full):
        abort(404)
    return send_from_directory(IMAGES_DIR, safe)

@app.after_request
def disable_cache(resp):
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp

@app.route("/api/health")
def health():
    try:
        ensure_db_tables()
        conn = get_db_connection()
        conn.execute("SELECT 1")
        conn.close()
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)})

@app.route("/api/attendance")
def api_attendance():
    page = max(1, int(request.args.get("page", 1)))
    per_page = min(200, int(request.args.get("per_page", PAGE_SIZE)))
    name_q = request.args.get("name")
    date_q = request.args.get("date")
    sort_q = request.args.get("sort", "time")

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

    where_sql = ("WHERE " + " AND ".join(where)) if where else ""

    order = "time ASC"
    if sort_q:
        direction = "DESC" if sort_q.startswith("-") else "ASC"
        field = sort_q.lstrip("-")
        if field in ["name", "date", "time"]:
            order = f"{field} {direction}"

    offset = (page - 1) * per_page

    try:
        conn = get_db_connection()
        cur = conn.cursor()

        # get count
        cur.execute(f"SELECT COUNT(*) FROM attendance {where_sql}", params)
        total = cur.fetchone()[0]

        # get rows
        sql = f"""
            SELECT id, name, date, time, status, image_path
            FROM attendance
            {where_sql}
            ORDER BY {order}
            LIMIT ? OFFSET ?
        """
        cur.execute(sql, params + [per_page, offset])
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()

        return jsonify({"rows": rows, "page": page, "per_page": per_page, "total": total})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/persons")
def api_persons():
    try:
        conn = get_db_connection()
        names = [r[0] for r in conn.execute("SELECT DISTINCT name FROM attendance ORDER BY name")]
        conn.close()
        return jsonify({"persons": names})
    except Exception as e:
        return jsonify({"error": str(e)})

@app.route("/upload_image", methods=["POST"])
def upload_image():
    if "image" not in request.files:
        return jsonify({"error": "no image"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "empty filename"}), 400

    ext = os.path.splitext(file.filename)[1] or ".jpg"
    name = f"{uuid.uuid4().hex}{ext}"
    path = os.path.join(IMAGES_DIR, name)
    try:
        file.save(path)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({"image": name})

@app.route("/api/mark_attendance", methods=["POST"])
def api_mark_attendance():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "invalid json"}), 400

    name = data.get("name")
    status = data.get("status", "present")
    img = data.get("image_path")

    if not name:
        return jsonify({"error": "missing name"}), 400

    now = datetime.now()
    d = now.strftime("%Y-%m-%d")
    t = now.strftime("%H:%M:%S")

    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO attendance (name, date, time, status, image_path)
               VALUES (?, ?, ?, ?, ?)""",
            (name, d, t, status, img)
        )
        conn.commit()
        rid = cur.lastrowid
        conn.close()
        return jsonify({"status": "success", "id": rid})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/export")
def api_export_csv():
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

    where_sql = "WHERE " + " AND ".join(where) if where else ""

    try:
        conn = get_db_connection()
        rows = conn.execute(
            f"SELECT id, name, date, time, status, image_path FROM attendance {where_sql} ORDER BY date, time",
            params
        ).fetchall()
        conn.close()

        def stream():
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["id", "name", "date", "time", "status", "image_path"])
            yield buf.getvalue()
            buf.seek(0); buf.truncate(0)

            for r in rows:
                w.writerow([r[0], r[1], r[2], r[3], r[4], r[5] or ""])
                yield buf.getvalue()
                buf.seek(0); buf.truncate(0)

        filename = f"attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        resp = make_response(stream())
        resp.headers["Content-Disposition"] = f"attachment; filename={filename}"
        resp.mimetype = "text/csv"
        return resp

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/download_excel")
def download_excel():
    if pd is None:
        return api_export_csv()

    try:
        conn = get_db_connection()
        df = pd.read_sql_query(
            "SELECT id, name, date, time, status, image_path FROM attendance ORDER BY date, time",
            conn
        )
        conn.close()

        out = io.BytesIO()
        with pd.ExcelWriter(out, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Attendance")
        out.seek(0)

        filename = f"attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        resp = make_response(out.read())
        resp.headers["Content-Disposition"] = f"attachment; filename={filename}"
        resp.mimetype = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        return resp
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/download_pdf")
def download_pdf():
    if FPDF is None:
        return api_export_csv()

    try:
        conn = get_db_connection()
        rows = conn.execute(
            "SELECT id, name, date, time, status, image_path FROM attendance ORDER BY date, time"
        ).fetchall()
        conn.close()

        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.cell(0, 10, "Attendance Report", ln=True, align="C")
        pdf.ln(5)

        pdf.set_font("Arial", size=10)
        for r in rows:
            pdf.cell(180, 8, f"{r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5] or ''}", ln=True)

        pdf_bytes = pdf.output(dest="S").encode("latin1")
        filename = f"attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"

        resp = make_response(pdf_bytes)
        resp.headers["Content-Disposition"] = f"attachment; filename={filename}"
        resp.mimetype = "application/pdf"
        return resp
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.errorhandler(404)
def not_found(e):
    return send_from_directory(STATIC_DIR, "index.html")

# ---------------- RUN ----------------
if __name__ == "__main__":
    print("=== RUNNING UPDATED app.py ===")
    print("DB:", DB_PATH)
    print("Images:", IMAGES_DIR)
    ensure_db_tables()
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=True, threaded=True)
