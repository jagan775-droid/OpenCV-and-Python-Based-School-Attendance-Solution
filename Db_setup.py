import sqlite3

# Connect to database (creates file if not exists)
conn = sqlite3.connect('face_recognition.db')

# Create cursor (used to execute SQL commands)
cursor = conn.cursor()

# Create attendance table if not exists
cursor.execute('''
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    status TEXT DEFAULT 'Present'
)
''')

conn.commit()
conn.close()

print("✅ Database setup complete! 'face_recognition.db' created with 'attendance' table.")
