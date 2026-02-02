import sqlite3
from datetime import datetime

def connect_db():
    return sqlite3.connect("air_writing.db")

def create_table():
    conn = connect_db()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS recognition_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recognized_text TEXT,
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_result(text):
    conn = connect_db()
    cursor = conn.cursor()
    time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO recognition_results (recognized_text, timestamp) VALUES (?, ?)",
        (text, time)
    )
    conn.commit()
    conn.close()

create_table()