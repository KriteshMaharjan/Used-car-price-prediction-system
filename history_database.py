import sqlite3


conn = sqlite3.connect("users.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS prediction_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    brand TEXT,
    model TEXT,
    year INTEGER,
    km_driven INTEGER,
    condition INTEGER,
    mileage REAL,
    fuel_type TEXT,
    engine_cc INTEGER,
    owner_history INTEGER,
    accident_history TEXT,
    transmission TEXT,
    ev_range INTEGER,
    predicted_price REAL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
)
""")

conn.commit()
conn.close()

print("prediction_history table created successfully!")
