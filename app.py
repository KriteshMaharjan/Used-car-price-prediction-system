import os
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
import numpy as np
import joblib  

app = Flask(__name__)
app.secret_key = "secret123"

# ---------------- DATABASE PATH ----------------
DB_PATH = os.path.join(os.path.dirname(__file__), "users.db")

def format_npr(value):
    """Format number in Nepali style: 0,00,000"""
    try:
        num_str = str(int(float(value)))
        if len(num_str) <= 3:
            return num_str
        
        # Split into last 3 digits and the rest
        last_three = num_str[-3:]
        remaining = num_str[:-3]
        
        parts = []
        while remaining:
            parts.append(remaining[-2:])
            remaining = remaining[:-2]
        
        parts.reverse()
        formatted = ','.join(parts) + ',' + last_three
        return formatted
    except (ValueError, TypeError):
        return str(value)

app.jinja_env.filters['npr'] = format_npr

def get_db_connection():
    conn = sqlite3.connect("users.db")
    conn.row_factory = sqlite3.Row
    return conn

# LOAD ML FILES
model = joblib.load("car_price_model_final.pkl")
features = joblib.load("model_features.pkl")
brand_price_map = joblib.load("brand_price_map.pkl")
model_price_map = joblib.load("model_price_map.pkl")


# ---------------- HOME ----------------
@app.route("/")
def home():
    return render_template("home.html", username=session.get("user"))


# ---------------- LOGIN ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]

        conn = get_db_connection()
        user = conn.execute(
            "SELECT * FROM users WHERE username = ? OR email = ?",
            (username, username)
        ).fetchone()
        conn.close()

        if user and check_password_hash(user["password"], password):
            session["user"] = user["username"]
            session["user_id"] = user["id"]
            return redirect(url_for("home"))
        else:
            flash("Invalid username or password")
            return redirect(url_for("login"))

    return render_template("login.html")


# ---------------- REGISTER ----------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"].strip()
        email = request.form["email"].strip()
        password = request.form["password"]
        confirm_password = request.form["confirm_password"]

        # Backend validation 
        if not username or not email or not password:
            flash("All fields are required")
            return redirect(url_for("register"))

        if password != confirm_password:
            flash("Passwords do not match")
            return redirect(url_for("register"))

        hashed_password = generate_password_hash(password)

        try:
            conn = get_db_connection()
            conn.execute(
                "INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
                (username, email, hashed_password)
            )
            conn.commit()
            conn.close()

            flash("Registration successful! Please login.")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:
            flash("Email already registered")
            return redirect(url_for("register"))

    return render_template("register.html")

# ---------------- Helper functions ----------------
def prepare_model_input(form, features, brand_price_map, model_price_map):
    # Raw text
    brand = form.get("Brand", "").lower().strip()
    model_name = form.get("Model", "").lower().strip()

    # Raw numbers
    year = int(form.get("Year", 0) or 0)
    km_driven = int(form.get("KM_Driven", 0) or 0)
    mileage = float(form.get("Mileage_kmpl", 0) or 0)
    engine_cc = int(form.get("Engine_CC", 0) or 0)
    owner_history = int(form.get("Owner_History", 0) or 0)
    ev_range = int(form.get("EV_Range_km", 0) or 0)

    # Encoded categorical
    condition_map = {"poor": 0, "fair": 1, "good": 2, "excellent": 3}
    fuel_map = {"petrol": 0, "diesel": 1, "electric": 2, "hybrid": 3}
    accident_map = {"none": 0, "minor": 1, "major": 2}
    transmission_map = {"manual": 0, "automatic": 1}

    condition_raw = form.get("Condition", "")
    if condition_raw.isdigit():
        
        condition = {"0": 3, "1": 2, "2": 1, "3": 0}.get(condition_raw, 1)
    else:
        condition = condition_map.get(condition_raw.lower(), 1)

    fuel_type_raw = form.get("Fuel_Type", "")
    if fuel_type_raw.isdigit():
        fuel_type = int(fuel_type_raw)
    else:
        fuel_type = fuel_map.get(fuel_type_raw.lower(), 0)

    accident_raw = form.get("Accident_History", "")
    if accident_raw.isdigit():
        accident = int(accident_raw)
    else:
        accident = accident_map.get(accident_raw.lower(), 0)

    transmission_raw = form.get("Transmission", "")
    if transmission_raw.isdigit():
        transmission = int(transmission_raw)
    else:
        transmission = transmission_map.get(transmission_raw.lower(), 0)

    # ---- TARGET ENCODING ----
    brand_te = brand_price_map.get(brand, np.mean(list(brand_price_map.values())))
    model_te = model_price_map.get(model_name, np.mean(list(model_price_map.values())))

    # ---- FEATURE ENGINEERING ----
    owner_score = 1 / max(owner_history, 1)
    km_log = np.log1p(km_driven)
    ev_boost = ev_range * (fuel_type == 2)

    # ---- FINAL FEATURE DICTIONARY ----
    feature_dict = {
        "Year": year,
        "Mileage_kmpl": mileage,
        "Engine_CC": engine_cc,
        "Owner_History": owner_history,
        "Condition": condition,
        "Fuel_Type": fuel_type,
        "Accident_History": accident,
        "Transmission": transmission,
        "EV_Range_km": ev_range,
        "Owner_Score": owner_score,
        "KM_Log": km_log,
        "EV_Boost": ev_boost,
        "Brand_TE": brand_te,
        "Model_TE": model_te
    }

    return np.array([[feature_dict[f] for f in features]])

# ---------------- PREDICT ----------------
@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "user_id" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":

        # Raw values for database storage
        brand_raw = request.form.get("Brand")
        model_raw = request.form.get("Model")
        year = int(request.form.get("Year"))
        km_driven = int(request.form.get("KM_Driven"))
        condition = int(request.form.get("Condition"))
        mileage = float(request.form.get("Mileage_kmpl", 0))
        fuel_type = request.form.get("Fuel_Type")
        engine_cc = int(request.form.get("Engine_CC", 0))
        owner_history = int(request.form.get("Owner_History"))
        accident_history = request.form.get("Accident_History")
        transmission = request.form.get("Transmission")
        ev_range = int(request.form.get("EV_Range_km", 0))

        # ML input preparation
        final_input = prepare_model_input(request.form, features, brand_price_map, model_price_map)
        predicted_price = int(model.predict(final_input)[0])

        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO prediction_history (
                user_id, brand, model, year, km_driven, condition, mileage,
                fuel_type, engine_cc, owner_history, accident_history,
                transmission, ev_range, predicted_price
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session["user_id"], brand_raw, model_raw, year, km_driven,
            condition, mileage, fuel_type, engine_cc, owner_history,
            accident_history, transmission, ev_range, predicted_price
        ))

        conn.commit()
        conn.close()

        return jsonify({"price": predicted_price})

    return render_template(
        "predict.html",
        price=None,
        username=session.get("user")
    )


# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/")


# ---------------- HISTORY ----------------
@app.route("/history")
def history():
    if "user" not in session:
        return redirect(url_for("login"))
    
    page = request.args.get('page', 1, type=int)
    per_page = 12
    offset = (page - 1) * per_page
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("SELECT COUNT(*) FROM prediction_history WHERE user_id = ?", (session["user_id"],))
    total_count = cursor.fetchone()[0]
    
    # Calculate total pages
    total_pages = (total_count + per_page - 1) // per_page
    
    cursor.execute("""
        SELECT brand, model, year, km_driven, condition, mileage, 
               fuel_type, engine_cc, owner_history, accident_history,
               transmission, ev_range, predicted_price, created_at
        FROM prediction_history 
        WHERE user_id = ? 
        ORDER BY created_at DESC
        LIMIT ? OFFSET ?
    """, (session["user_id"], per_page, offset))
    
    history_data = cursor.fetchall()
    conn.close()
    
    # Ensure page is valid
    if page > total_pages and total_pages > 0:
        page = total_pages
    
    return render_template("history.html", username=session.get("user"), history=history_data, 
                         current_page=page, total_pages=total_pages)

if __name__ == "__main__":
    app.run(debug=True)
