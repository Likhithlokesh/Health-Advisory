import random
import sqlite3
from datetime import datetime, timedelta


DB_PATH = "carementor.db"


def _connect():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def initialize_db():
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS health_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                systolic INTEGER,
                diastolic INTEGER,
                sugar INTEGER,
                weight REAL,
                notes TEXT,
                FOREIGN KEY (patient_id) REFERENCES patients(id)
            );
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS user_accounts (
                username TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.commit()


def get_or_create_patient(name: str) -> int:
    if not name:
        raise ValueError("Patient name is required.")
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute("SELECT id FROM patients WHERE name = ? ORDER BY id DESC LIMIT 1;", (name,))
        row = cur.fetchone()
        if row:
            return int(row[0])
        cur.execute(
            "INSERT INTO patients (name, created_at) VALUES (?, ?);",
            (name, datetime.utcnow().isoformat()),
        )
        conn.commit()
        return int(cur.lastrowid)


def add_log(patient_id: int, metrics: dict):
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO health_logs (patient_id, timestamp, systolic, diastolic, sugar, weight, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                patient_id,
                metrics.get("timestamp", datetime.utcnow().isoformat()),
                metrics.get("systolic"),
                metrics.get("diastolic"),
                metrics.get("sugar"),
                metrics.get("weight"),
                metrics.get("notes"),
            ),
        )
        conn.commit()


def get_recent_trends(patient_id: int, days: int = 30):
    since = (datetime.utcnow() - timedelta(days=days)).isoformat()
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT timestamp, systolic, diastolic, sugar, weight
            FROM health_logs
            WHERE patient_id = ? AND timestamp >= ?
            ORDER BY timestamp ASC;
            """,
            (patient_id, since),
        )
        rows = cur.fetchall()
    return rows


def get_latest_log(patient_id: int):
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT timestamp, systolic, diastolic, sugar, weight
            FROM health_logs
            WHERE patient_id = ?
            ORDER BY timestamp DESC
            LIMIT 1;
            """,
            (patient_id,),
        )
        row = cur.fetchone()
    return row


def seed_patient_data(patient_id: int, days: int = 7):
    """Create a small baseline history for a new patient."""
    now = datetime.utcnow()
    base_sys = random.randint(118, 135)
    base_dia = random.randint(76, 88)
    base_sugar = random.randint(95, 140)
    base_weight = random.randint(62, 82)
    for i in range(days, 0, -1):
        ts = (now - timedelta(days=i)).replace(hour=9, minute=0, second=0, microsecond=0).isoformat()
        add_log(
            patient_id,
            {
                "timestamp": ts,
                "systolic": base_sys + random.randint(-3, 3),
                "diastolic": base_dia + random.randint(-3, 3),
                "sugar": base_sugar + random.randint(-6, 6),
                "weight": base_weight + random.randint(-1, 1),
                "notes": "Starter baseline",
            },
        )


def create_user(username: str, password_hash: str) -> bool:
    if not username or not password_hash:
        return False
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute("SELECT username FROM user_accounts WHERE username = ?;", (username,))
        if cur.fetchone():
            return False
        cur.execute(
            "INSERT INTO user_accounts (username, password_hash, created_at) VALUES (?, ?, ?);",
            (username, password_hash, datetime.utcnow().isoformat()),
        )
        conn.commit()
    return True


def verify_user(username: str, password_hash: str) -> bool:
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT username FROM user_accounts WHERE username = ? AND password_hash = ?;",
            (username, password_hash),
        )
        return cur.fetchone() is not None


def seed_demo_data():
    """Populates the DB with 14 days of mock data for a perfect demo."""
    initialize_db()
    raj_id = get_or_create_patient("Raj")
    sarah_id = get_or_create_patient("Sarah")
    guest_id = get_or_create_patient("Guest")

    with _connect() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM health_logs WHERE patient_id IN (?, ?, ?);", (raj_id, sarah_id, guest_id))
        conn.commit()

    for i in range(14, 0, -1):
        ts = (datetime.utcnow() - timedelta(days=i)).replace(hour=9, minute=0, second=0, microsecond=0).isoformat()

        # Raj: high BP/sugar improving
        raj_systolic = 155 - (14 - i) + random.randint(-2, 2)
        raj_sugar = 260 - (i * 8) + random.randint(-5, 5)
        add_log(
            raj_id,
            {
                "timestamp": ts,
                "systolic": raj_systolic,
                "diastolic": 95,
                "sugar": raj_sugar,
                "weight": 82.5,
                "notes": "Recovering",
            },
        )

        # Sarah: tighter control, tech-savvy trend tracking
        sarah_systolic = 128 - (i // 7) + random.randint(-2, 2)
        sarah_sugar = 190 - (i * 3) + random.randint(-4, 4)
        add_log(
            sarah_id,
            {
                "timestamp": ts,
                "systolic": sarah_systolic,
                "diastolic": 82,
                "sugar": sarah_sugar,
                "weight": 68.0,
                "notes": "Logged via CGM",
            },
        )

        # Guest: clean baseline
        guest_systolic = 118 + random.randint(-3, 3)
        guest_sugar = 105 + random.randint(-6, 6)
        add_log(
            guest_id,
            {
                "timestamp": ts,
                "systolic": guest_systolic,
                "diastolic": 76,
                "sugar": guest_sugar,
                "weight": 72.0,
                "notes": "Demo baseline",
            },
        )
