import csv
import json
import sqlite3
from datetime import datetime
from pathlib import Path


DATABASE_PATH = Path(__file__).resolve().parent / "medscan.db"


def get_connection():
    """Open a SQLite connection and create the parent folder if needed."""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    """Create all required tables if they do not exist."""
    with get_connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS prescriptions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                medicine_name TEXT NOT NULL,
                prescribed_dose TEXT NOT NULL,
                prescribed_times TEXT NOT NULL,
                duration TEXT NOT NULL,
                additional_notes TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS reminder_status (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prescription_id INTEGER NOT NULL,
                scheduled_for TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Upcoming',
                updated_at TEXT,
                FOREIGN KEY (prescription_id) REFERENCES prescriptions(id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scanned_at TEXT NOT NULL,
                medicine_name TEXT,
                expiry_date TEXT,
                complete_ocr_text TEXT,
                manually_corrected TEXT
            );
            """
        )


def add_prescription(medicine_name, prescribed_dose, times, duration, notes=""):
    """Save user-entered prescription details exactly as supplied."""
    if isinstance(times, str):
        times = [times]
    cleaned_times = [str(time).strip() for time in times if str(time).strip()]
    if not medicine_name.strip() or not prescribed_dose.strip():
        raise ValueError("Medicine name and prescribed dose are required.")
    if not cleaned_times:
        raise ValueError("At least one prescribed time is required.")

    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO prescriptions
                (medicine_name, prescribed_dose, prescribed_times, duration,
                 additional_notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                medicine_name.strip(),
                prescribed_dose.strip(),
                json.dumps(cleaned_times),
                duration.strip(),
                notes.strip(),
                datetime.now().isoformat(timespec="minutes"),
            ),
        )
        return cursor.lastrowid


def get_prescriptions():
    """Return saved prescription records as dictionaries."""
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT * FROM prescriptions ORDER BY created_at DESC"
        ).fetchall()
    return [dict_prescription(row) for row in rows]


def dict_prescription(row):
    result = dict(row)
    try:
        result["prescribed_times"] = json.loads(result["prescribed_times"])
    except (json.JSONDecodeError, TypeError):
        result["prescribed_times"] = []
    return result


def get_prescription(prescription_id):
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM prescriptions WHERE id = ?", (prescription_id,)
        ).fetchone()
    return dict_prescription(row) if row else None


def update_prescription(prescription_id, medicine_name, prescribed_dose, times, duration, notes=""):
    """Update an existing prescription."""
    if isinstance(times, str):
        times = [times]
    cleaned_times = [str(time).strip() for time in times if str(time).strip()]
    if not medicine_name.strip() or not prescribed_dose.strip():
        raise ValueError("Medicine name and prescribed dose are required.")
    if not cleaned_times:
        raise ValueError("At least one prescribed time is required.")

    with get_connection() as connection:
        connection.execute(
            """
            UPDATE prescriptions
            SET medicine_name = ?, prescribed_dose = ?, prescribed_times = ?,
                duration = ?, additional_notes = ?
            WHERE id = ?
            """,
            (
                medicine_name.strip(),
                prescribed_dose.strip(),
                json.dumps(cleaned_times),
                duration.strip(),
                notes.strip(),
                prescription_id,
            ),
        )


def delete_prescription(prescription_id):
    with get_connection() as connection:
        connection.execute(
            "DELETE FROM prescriptions WHERE id = ?", (prescription_id,)
        )


def add_reminder(prescription_id, scheduled_for):
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO reminder_status
                (prescription_id, scheduled_for, status, updated_at)
            VALUES (?, ?, 'Upcoming', NULL)
            """,
            (prescription_id, scheduled_for),
        )
        return cursor.lastrowid


def get_reminders():
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT r.id, r.prescription_id, r.scheduled_for, r.status,
                   r.updated_at, p.medicine_name, p.prescribed_dose
            FROM reminder_status r
            JOIN prescriptions p ON p.id = r.prescription_id
            ORDER BY r.scheduled_for ASC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def update_reminder_status(reminder_id, status):
    if status not in ("Taken", "Skipped", "Upcoming"):
        raise ValueError("Invalid reminder status.")
    with get_connection() as connection:
        connection.execute(
            """
            UPDATE reminder_status
            SET status = ?, updated_at = ?
            WHERE id = ?
            """,
            (status, datetime.now().isoformat(timespec="minutes"), reminder_id),
        )


def add_scan_history(medicine_name, expiry_date, complete_ocr_text, corrected=""):
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO scan_history
                (scanned_at, medicine_name, expiry_date, complete_ocr_text,
                 manually_corrected)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(timespec="minutes"),
                medicine_name,
                expiry_date,
                complete_ocr_text,
                corrected,
            ),
        )
        return cursor.lastrowid


def get_scan_history():
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT * FROM scan_history ORDER BY scanned_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def delete_scan_history(record_id):
    with get_connection() as connection:
        connection.execute("DELETE FROM scan_history WHERE id = ?", (record_id,))


def export_to_csv(output_path, table_name):
    """Export an allowed table to CSV and return the output path."""
    allowed_tables = {
        "prescriptions": "prescriptions",
        "reminders": "reminders_export",
        "scan_history": "scan_history",
    }
    if table_name not in allowed_tables:
        raise ValueError("Unsupported export type.")

    if table_name == "prescriptions":
        rows = get_prescriptions()
        if rows:
            rows = [
                {
                    key: (
                        json.dumps(value)
                        if isinstance(value, list)
                        else value
                    )
                    for key, value in row.items()
                }
                for row in rows
            ]
    elif table_name == "scan_history":
        rows = get_scan_history()
    else:
        rows = get_reminders()

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as csv_file:
        if rows:
            writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        else:
            csv_file.write("")
    return str(output)


initialize_database()
