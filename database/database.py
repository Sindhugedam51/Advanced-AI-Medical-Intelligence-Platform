import sqlite3

DATABASE_NAME = "medical_history.db"


def create_database():
    """
    Create the database and prediction table if it does not exist.
    """

    conn = sqlite3.connect(DATABASE_NAME)

    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS predictions (

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        image_name TEXT,

        prediction TEXT,

        confidence REAL,

        date TEXT,

        time TEXT
    )
    """)

    conn.commit()
    conn.close()


def insert_prediction(
        image_name,
        prediction,
        confidence,
        date,
        time):

    conn = sqlite3.connect(DATABASE_NAME)

    cursor = conn.cursor()

    cursor.execute("""

    INSERT INTO predictions
    (
        image_name,
        prediction,
        confidence,
        date,
        time
    )

    VALUES (?, ?, ?, ?, ?)

    """, (
        image_name,
        prediction,
        confidence,
        date,
        time
    ))

    conn.commit()

    conn.close()


def get_history():

    conn = sqlite3.connect(DATABASE_NAME)

    cursor = conn.cursor()

    cursor.execute("""

    SELECT *

    FROM predictions

    ORDER BY id DESC

    """)

    rows = cursor.fetchall()

    conn.close()

    return rows