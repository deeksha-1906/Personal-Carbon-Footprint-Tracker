from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify, make_response
import io
import csv
from werkzeug.security import generate_password_hash, check_password_hash
import re
import os
import pickle
import numpy as np
import requests
from database import db, User, Activity, RecommendationStatus

# Initialize Flask
app = Flask(__name__)
app.secret_key = "supersecretkey"



ORS_API_KEY = os.environ.get("ORS_API_KEY") or "YOUR_OPENROUTESERVICE_API_KEY"

# Validation / limits (configurable)
MAX_TRIP_DISTANCE_KM = 15000       # hard cap per trip (km)
MAX_TRAVEL_24H_KM = 3000          # reasonable max total travel in 24 hours (km)

# Food limits (kg)
FOOD_ITEM_MAX_KG = 10.0           # per-item sensible cap
FOOD_TOTAL_MAX_KG = 20.0          # aggregate cap per submission

# Appliance limits
APPLIANCE_POWER_MAX_W = 5000.0    # max allowed power rating (W)
APPLIANCE_HOURS_MAX = 24.0        # max hours per day

# Per-mode conservative travel caps (km) — single-person conservative defaults
MAX_TRAVEL_24H_KM_WALK = 60
MAX_TRAVEL_24H_KM_BIKE = 300
MAX_TRAVEL_24H_KM_CAR_SOLO = 1200
MAX_TRAVEL_24H_KM_CAR_TEAM = 2400
MAX_TRAVEL_24H_KM_TRAIN = 2500
MAX_TRAVEL_24H_KM_PLANE = 10000
MAX_TRAVEL_24H_KM_ABSOLUTE = 15000

# ---------- Routes ---------- #

@app.route('/get_distance', methods=['POST'])
def get_distance():
    data = request.get_json()
    start = data.get('start')
    end = data.get('end')
    if not (start and end):
        return jsonify({'error': 'Missing addresses'}), 400
    # Use OpenRouteService for geocoding and routing
    def geocode(address):
        url = f'https://api.openrouteservice.org/geocode/search'
        params = {'api_key': ORS_API_KEY, 'text': address}
        resp = requests.get(url, params=params)
        data = resp.json()
        if 'features' in data and len(data['features']) > 0:
            coords = data['features'][0]['geometry']['coordinates']
            return coords[0], coords[1]  # lon, lat
        return None

    start_coords = geocode(start)
    end_coords = geocode(end)
    if not start_coords or not end_coords:
        return jsonify({'error': 'Could not geocode addresses'}), 400
    # Get route distance
    url = 'https://api.openrouteservice.org/v2/directions/driving-car'
    headers = {'Authorization': ORS_API_KEY, 'Content-Type': 'application/json'}
    body = {
        'coordinates': [list(start_coords), list(end_coords)]
    }
    try:
        resp = requests.post(url, json=body, headers=headers)
        data = resp.json()
        if 'routes' in data and len(data['routes']) > 0:
            distance_m = data['routes'][0]['summary']['distance']
            distance_km = round(distance_m / 1000, 2)
            return jsonify({'distance_km': distance_km})
        else:
            return jsonify({'error': 'No route found', 'details': data}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Database config
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///carbon_app.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db.init_app(app)

# Quick schema migration: ensure RecommendationStatus has submission_ts column (safe for SQLite)
from sqlalchemy import text as _sql_text

with app.app_context():
    try:
        # PRAGMA table_info returns rows where the 2nd column is the column name
        res = db.session.execute(_sql_text("PRAGMA table_info('recommendation_status')")).fetchall()
        existing_cols = [r[1] for r in res]
        if 'submission_ts' not in existing_cols:
            print('Adding submission_ts column to recommendation_status table...')
            db.session.execute(_sql_text("ALTER TABLE recommendation_status ADD COLUMN submission_ts TEXT"))
            db.session.commit()
            print('Migration complete: submission_ts added.')
    except Exception as _e:
        # If anything goes wrong, print and continue; in many dev setups the table may not yet exist
        print('Schema check/migration skipped or failed:', _e)

# Load trained ML model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "carbon_footprint_model.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)


# ---------- Routes ---------- #

@app.route("/")
def index():
    if "username" in session:
        return redirect(url_for("dashboard"))
    return render_template("index.html")


@app.route("/features")
def features():
    return render_template("features.html")


@app.route("/contact")
@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        name = request.form.get("name")
        email = request.form.get("email")
        subject = request.form.get("subject")
        message = request.form.get("message")
        if not (name and email and message):
            flash("Please fill out all required fields.", "danger")
            return redirect(url_for("contact"))
            # Mail sending removed — log/store the message instead
            print(f"Contact message received from {name} <{email}>. Subject: {subject if subject else 'General'}")
            print(f"Message:\n{message}")
            flash("Your message has been received. We'll get back to you soon.", "success")
        return redirect(url_for("contact"))
    return render_template("contact.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if "username" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        # Use .get and strip whitespace for safety
        username = (request.form.get("username") or "").strip()
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""

        # Basic presence checks
        if not username:
            flash("Please enter a username.", "danger")
            return redirect(url_for("register"))
        if not email:
            flash("Please enter an email address.", "danger")
            return redirect(url_for("register"))
        if not password:
            flash("Please enter a password.", "danger")
            return redirect(url_for("register"))

        # Email format validation: username@domain.tld (no spaces)
        # Allow common characters in local-part and require a valid TLD-like suffix
        email_regex = r'^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$'
        if ' ' in email or not re.match(email_regex, email):
            flash("Please enter a valid email address (e.g. example@gmail.com).", "danger")
            return redirect(url_for("register"))

        # Uniqueness checks
        if User.query.filter_by(username=username).first():
            flash("Username already exists!", "danger")
            return redirect(url_for("register"))
        if User.query.filter_by(email=email).first():
            flash("Email already registered!", "danger")
            return redirect(url_for("register"))

        # Create user with hashed password
        hashed_pw = generate_password_hash(password)
        new_user = User(
            username=username,
            email=email,
            password=hashed_pw,
            is_admin=False
        )
        try:
            db.session.add(new_user)
            db.session.commit()
        except Exception as e:
            db.session.rollback()
            print(f"[ERROR] Registration DB error: {e}")
            flash("Registration failed due to a server error. Please try again later.", "danger")
            return redirect(url_for("register"))

        # Calculate initial rewards (kept for parity)
        reward_points = 100000
        print(f"Assigned {reward_points} reward points to {username}")

        flash("Registration successful. Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if "username" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            session["username"] = username
            # Mail sending removed — log the login event instead
            print(f"User {username} logged in at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

            # Check if user is admin and redirect accordingly
            if username == "admin":
                return redirect(url_for("admin_panel"))
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid credentials!", "danger")
            return redirect(url_for("login"))
    return render_template("login.html")

@app.route("/dashboard")
def dashboard():
    if "username" not in session:
        return redirect(url_for("login"))

    user = User.query.filter_by(username=session["username"]).first()
    if not user:
        flash("User not found. Please log in again.", "danger")
        session.clear()
        return redirect(url_for("login"))
    activities = Activity.query.filter_by(user_id=user.id).order_by(Activity.timestamp.desc()).all()
    # Group activities by timestamp (rounded to minute)
    from collections import defaultdict
    grouped = defaultdict(list)
    for act in activities:
        ts = act.timestamp.replace(second=0, microsecond=0) if act.timestamp else None
        grouped[ts].append(act)
    # Build rows for dashboard
    dashboard_rows = []
    for ts, acts in grouped.items():
        # Aggregate appliance hours to a max of 24 per submission
        raw_appliance_inputs = [
            {
                'type': f"{a.appliance_type}",
                'hours': float(a.appliance_hours),
                'footprint': float(a.footprint)
            }
            for a in acts if a.appliance_type
        ]
        total_hours = sum(app['hours'] for app in raw_appliance_inputs)
        if total_hours > 0:
            scale = min(1, 24 / total_hours)
            for app in raw_appliance_inputs:
                app['hours'] = round(app['hours'] * scale, 2)
        appliance_inputs = [
            {
                'type': app['type'],
                'hours': str(app['hours']),
                'footprint': f"{app['footprint']:.2f}"
            }
            for app in raw_appliance_inputs
        ]
        food_inputs = [
            {
                'type': f"{a.food_type}",
                'quantity': str(a.food_quantity),
                'footprint': f"{a.footprint:.2f}"
            }
            for a in acts if a.food_type
        ]
        transport_inputs = [
            {
                'mode': f"{a.transport_mode}",
                'subtype': str(a.transport_subtype) if a.transport_subtype else '',
                'distance': str(a.transport_distance),
                'footprint': f"{a.footprint:.2f}"
            }
            for a in acts if a.transport_mode
        ]
        total_footprint = sum(a.footprint for a in acts)
        row = {
            'timestamp': ts.strftime('%Y-%m-%d %H:%M') if ts else '',
            'appliance_inputs': appliance_inputs,
            'food_inputs': food_inputs,
            'transport_inputs': transport_inputs,
            'footprints': [f"{a.footprint:.2f}" for a in acts],
            'total_footprint': f"{total_footprint:.2f}"
        }
        dashboard_rows.append(row)
    # For Chart.js pie chart: show total food, transport, and electricity usage
    total_food = sum(a.footprint for a in activities if a.food_type)
    total_transport = sum(a.footprint for a in activities if a.transport_mode)
    total_electricity = sum(a.footprint for a in activities if a.appliance_type)
    pie_chart_data = {
        'labels': ['Food', 'Transport', 'Electricity Usage'],
        'data': [total_food, total_transport, total_electricity]
    }
    
    # Get user's recommendation statuses
    # Build a submission-scoped recommendation status map: { submission_ts: { rec_text: bool } }
    recommendation_statuses = {}
    for status in RecommendationStatus.query.filter_by(user_id=user.id).all():
        sub = status.submission_ts if getattr(status, 'submission_ts', None) else 'global'
        recommendation_statuses.setdefault(sub, {})[status.recommendation_text] = status.is_done

    # Count incomplete recommendation rows for user (rows persisted with is_done=False)
    incomplete_count = RecommendationStatus.query.filter_by(user_id=user.id, is_done=False).count()
    if incomplete_count > 0:
        flash(f"You have {incomplete_count} incomplete recommendations. Complete them to improve your impact!", "warning")
    # Food breakdown pie chart data
    food_types = ['meat', 'dairy', 'plant', 'fruits', 'vegetables', 'nuts', 'sweets', 'beverages']
    food_type_totals = {ft: 0.0 for ft in food_types}
    for a in activities:
        if a.food_type in food_type_totals:
            food_type_totals[a.food_type] += a.footprint
    foodPieChartData = {
        'labels': [ft.capitalize() for ft in food_types],
        'data': [food_type_totals[ft] for ft in food_types]
    }

    # Transport breakdown pie chart data
    transport_modes = ['car', 'bus', 'train', 'metro', 'bike', 'bicycle', 'others']
    transport_mode_totals = {tm: 0.0 for tm in transport_modes}
    for a in activities:
        if a.transport_mode in transport_mode_totals:
            transport_mode_totals[a.transport_mode] += a.footprint
        elif a.transport_mode:
            transport_mode_totals['others'] += a.footprint
    transportPieChartData = {
        'labels': [tm.capitalize() for tm in transport_modes],
        'data': [transport_mode_totals[tm] for tm in transport_modes]
    }

    # Appliance breakdown pie chart data
    appliance_types = ['fridge', 'ac', 'tv', 'washing_machine', 'dishwasher', 'microwave', 'laptop', 'fan', 'others']
    appliance_type_totals = {at: 0.0 for at in appliance_types}
    for a in activities:
        if a.appliance_type in appliance_type_totals:
            appliance_type_totals[a.appliance_type] += a.footprint
        elif a.appliance_type:
            appliance_type_totals['others'] += a.footprint
    appliancePieChartData = {
        'labels': [at.replace('_',' ').capitalize() for at in appliance_types],
        'data': [appliance_type_totals[at] for at in appliance_types]
    }
    activities_serialized = []
    for act in activities:
        activities_serialized.append({
            'id': act.id,
            'timestamp': act.timestamp.strftime('%Y-%m-%d %H:%M') if act.timestamp else '',
            'footprint': act.footprint,
            'transport_mode': act.transport_mode,
            'transport_subtype': act.transport_subtype,
            'transport_distance': act.transport_distance,
            'appliance_type': act.appliance_type,
            'appliance_hours': act.appliance_hours,
            'food_type': act.food_type,
            'food_quantity': act.food_quantity,
            'transport_details': f"{act.transport_mode} ({act.transport_subtype})" if act.transport_subtype else act.transport_mode
        })

    # Generate recommendations for each submission (grouped by timestamp)
    def get_submission_recommendations(row):
        # Calculate aggregate CO2 for each category
        appliance_total = sum(float(app['footprint']) for app in row['appliance_inputs']) if row['appliance_inputs'] else 0
        food_total = sum(float(food['footprint']) for food in row['food_inputs']) if row['food_inputs'] else 0
        transport_total = sum(float(t['footprint']) for t in row['transport_inputs']) if row['transport_inputs'] else 0
        total_footprint = appliance_total + food_total + transport_total

        # Helper to deduplicate while preserving order
        def dedupe(seq):
            seen = set()
            out = []
            for s in seq:
                if s not in seen:
                    seen.add(s)
                    out.append(s)
            return out

        recs = []

        # Helper to add structured recommendation items
        def add_rec(category, text, score=0):
            recs.append({'category': category, 'text': text, 'score': score})

        # Create percentage contributions to make the suggestions specific per submission
        def pct(value):
            try:
                return (value / total_footprint * 100) if total_footprint > 0 else 0
            except Exception:
                return 0

        transport_pct = pct(transport_total)
        food_pct = pct(food_total)
        appliance_pct = pct(appliance_total)

        # Tailored, structured recommendations that reference the submission's numbers
        if transport_total > 0:
            add_rec('Transport', f"Transport contributed {transport_pct:.0f}% ({transport_total:.1f} kg CO₂). Prioritise public transport, carpooling, or combine trips.", score=transport_total)
            if transport_pct >= 50:
                add_rec('Transport', "High transport share — consider replacing short car trips with walking/biking and reduce flights where possible.", score=transport_total)
            else:
                add_rec('Transport', "Even small changes in daily commuting (e.g. 1-2 days/week car-free) can cut transport emissions noticeably.", score=transport_total)

        if food_total > 0:
            add_rec('Food', f"Food contributed {food_pct:.0f}% ({food_total:.1f} kg CO₂). Try 1–2 meat-free days and reduce food waste.", score=food_total)
            if food_pct >= 40:
                add_rec('Food', "Large food footprint — favour legumes, whole grains and seasonal/local produce to reduce impact.", score=food_total)
            else:
                add_rec('Food', "Small diet tweaks (swap red meat for plant proteins) add up over time.", score=food_total)

        if appliance_total > 0:
            add_rec('Appliance', f"Electricity use contributed {appliance_pct:.0f}% ({appliance_total:.1f} kg CO₂). Unplug idle devices and switch to LED bulbs.", score=appliance_total)
            add_rec('Appliance', "Run full loads, use eco cycles, and consider energy-efficient replacements when devices age.", score=appliance_total)

        # Cross-cutting tips and community/finance suggestions
        add_rec('General', "Track monthly changes and set 2–3 achievable reduction goals.")
        add_rec('General', "Join local sustainability groups or workplace challenges to share tips and stay motivated.")
        if total_footprint >= 300:
            add_rec('General', "Explore green energy tariffs, community solar, or available grants for efficiency upgrades.")

        # Convert structured recs to deduplicated list (by text) preserving order
        seen_text = set()
        out = []
        for r in recs:
            if r['text'] not in seen_text:
                seen_text.add(r['text'])
                out.append(r)
        return out

    all_recommendations = [get_submission_recommendations(row) for row in dashboard_rows]
    # Calculate rewards based on total emissions (less emission = more rewards)
    # We use a smooth, tunable compression so differences between users are
    # less extreme and vary continuously with total CO2.
    # Parameters you can tune:
    #   min_points: minimum points awarded
    #   max_points: top points (for very low footprint)
    #   sat: saturation footprint (kg CO2) where points are ~half of max
    #   power: curve exponent (<1 compresses differences more)
    import math

    total_footprint = sum(act.footprint for act in activities) if activities else 0
    min_points = 100
    max_points = 100000

    if total_footprint == 0:
        rewards_label = "No activities yet. Start logging to earn rewards!"
        reward_points = 0
    else:
        # Tunable parameters
        sat = 1000.0   # footprint (kg CO2) at which score is about half of max
        power = 0.7    # exponent: <1 compresses more, >1 makes differences more pronounced

        # Normalized score in (0,1], higher when footprint is smaller
        # We use an inverse soft-saturation: norm = 1 / (1 + (fp / sat)**power)
        norm = 1.0 / (1.0 + (total_footprint / sat) ** power)

        # Map to points range
        reward_points = int(round(min_points + (max_points - min_points) * norm))

        # Friendly label
        if total_footprint < 300:
            rewards_label = "Top Reward: Sustainability Champion!"
        elif total_footprint < sat:
            rewards_label = "Great progress — you earn high rewards for low emissions."
        else:
            rewards_label = "Keep going! Reduce your emissions to earn more rewards."
    return render_template("dashboard.html", 
        user=user, 
        dashboard_rows=dashboard_rows, 
        activities=activities, 
        activities_json=activities_serialized, 
        pie_chart_data=pie_chart_data, 
        food_pie_chart_data=foodPieChartData, 
        transport_pie_chart_data=transportPieChartData, 
        appliance_pie_chart_data=appliancePieChartData, 
        recommendations=all_recommendations, 
        rewards=rewards_label, 
        reward_points=reward_points,
        recommendation_statuses=recommendation_statuses  # Pass recommendation status to template
    )


@app.route("/calculate", methods=["GET", "POST"])
def calculate():

    if "username" not in session:
        return redirect(url_for("login"))

    user = User.query.filter_by(username=session["username"]).first()
    result = None
    recommendations = []


    if request.method == "POST":
        try:
            print("[DEBUG] Raw form data:", dict(request.form))
            # Multiple appliances logic (robust for all indexed fields)
            appliance_rows = []
            appliance_indices = set()
            for key in request.form.keys():
                if key.startswith('appliance_category_'):
                    try:
                        appliance_indices.add(int(key.split('_')[-1]))
                    except Exception:
                        pass
            for idx in sorted(appliance_indices):
                cat = request.form.get(f"appliance_category_{idx}")
                typ = request.form.get(f"appliance_type_{idx}") or request.form.get(f"handheld_type_{idx}")
                power = request.form.get(f"appliance_power_override_{idx}") or request.form.get(f"appliance_power_{idx}")
                emission = request.form.get(f"grid_emission_factor_{idx}")
                hours = request.form.get(f"appliance_hours_{idx}")
                if not (cat and typ and hours):
                    print(f"[DEBUG] Appliance row {idx} missing: cat={cat}, typ={typ}, power={power}, emission={emission}, hours={hours}")
                    continue
                try:
                    appliance_rows.append({
                        'category': cat,
                        'type': typ,
                        'power': float(power) if power else 0.0,
                        'emission': float(emission) if emission else 0.82,
                        'hours': float(hours)
                    })
                except Exception as e:
                    print(f"[ERROR] Appliance row {idx} conversion error: {e}")
                    # Skip this row and continue

            # Multiple food logic
            food_rows = []
            idx = 0
            while True:
                food_type = request.form.get(f"food_type_{idx}")
                food_quantity = request.form.get(f"food_quantity_{idx}")
                if not food_type:
                    print(f"[DEBUG] Food row {idx} missing: food_type={food_type}, food_quantity={food_quantity}")
                    idx += 1
                    if food_type is None and food_quantity is None:
                        break
                    continue
                try:
                    food_rows.append({
                        'type': food_type,
                        'quantity': float(food_quantity) if food_quantity else 0.0
                    })
                except Exception as e:
                    print(f"[ERROR] Food row {idx} conversion error: {e}")
                    # Skip this row and continue
                idx += 1
            # Calculate total food quantity
            total_food_qty = sum(row['quantity'] for row in food_rows)

            # Multiple transport logic (robust for all indexed fields)
            transport_rows = []
            transport_indices = set()
            for key in request.form.keys():
                if key.startswith('transport_mode_'):
                    try:
                        transport_indices.add(int(key.split('_')[-1]))
                    except Exception:
                        pass
            for idx in sorted(transport_indices):
                transport_mode = request.form.get(f"transport_mode_{idx}")
                transport_input_type = request.form.get(f"transport_input_type_{idx}")
                if not transport_mode:
                    print(f"[DEBUG] Transport row {idx} missing: transport_mode={transport_mode}")
                    continue
                try:
                    # Location-based calculation: use calculated_distance_X if present
                    if transport_input_type == "location":
                        transport_distance = float(request.form.get(f"calculated_distance_{idx}") or request.form.get(f"transport_distance_{idx}") or 0)
                    else:
                        transport_distance = float(request.form.get(f"transport_distance_{idx}") or 0)
                except Exception as e:
                    print(f"[ERROR] Transport row {idx} distance conversion error: {e}")
                    transport_distance = 0.0
                transport_subtype = None
                if transport_mode == "car":
                    transport_subtype = request.form.get(f"transport_fuel_{idx}")
                elif transport_mode == "bus":
                    transport_subtype = request.form.get(f"bus_subtype_{idx}")
                elif transport_mode == "bike":
                    transport_subtype = request.form.get(f"bike_subtype_{idx}")
                elif transport_mode == "train":
                    transport_subtype = request.form.get(f"train_subtype_{idx}")
                transport_rows.append({
                    'mode': transport_mode,
                    'subtype': transport_subtype,
                    'distance': transport_distance,
                    'input_type': transport_input_type
                })

            print(f"[DEBUG] appliance_rows: {appliance_rows}")
            print(f"[DEBUG] food_rows: {food_rows}")
            print(f"[DEBUG] transport_rows: {transport_rows}")
            print(f"[DEBUG] Raw form keys: {list(request.form.keys())}")
            # Print parsed values for each input
            for i, app in enumerate(appliance_rows):
                print(f"[DEBUG] Appliance {i+1}: {app}")
            for i, food in enumerate(food_rows):
                print(f"[DEBUG] Food {i+1}: {food}")
            for i, trans in enumerate(transport_rows):
                print(f"[DEBUG] Transport {i+1}: {trans}")

            # Server-side validation (hard-block): collect errors and cancel calculation if any limit is exceeded
            errors = []

            # Transport checks
            loc_rows = [r for r in transport_rows if r.get('input_type') == 'location']
            total_loc_distance = sum(r.get('distance', 0) for r in loc_rows)
            if total_loc_distance > MAX_TRAVEL_24H_KM and total_loc_distance > 0:
                errors.append(f"Total location-to-location distance ({total_loc_distance:.2f} km) exceeds the allowed {MAX_TRAVEL_24H_KM} km for 24 hours.")

            # Build per-mode totals for location-to-location rows and overall total
            from collections import defaultdict
            mode_totals = defaultdict(float)
            total_loc_distance = 0.0
            for r in loc_rows:
                mode = (r.get('mode') or 'others').lower()
                d = float(r.get('distance', 0) or 0)
                mode_totals[mode] += d
                total_loc_distance += d

            # Absolute sanity cap
            if total_loc_distance > MAX_TRAVEL_24H_KM_ABSOLUTE:
                errors.append(f"Total location-to-location distance ({total_loc_distance:.2f} km) exceeds the absolute sanity cap of {MAX_TRAVEL_24H_KM_ABSOLUTE} km.")

            # Per-mode checks
            # walking
            if mode_totals.get('walking', 0) > MAX_TRAVEL_24H_KM_WALK:
                errors.append(f"Total walking distance ({mode_totals.get('walking'):.2f} km) exceeds the allowed {MAX_TRAVEL_24H_KM_WALK} km for 24 hours.")
            # bike / bicycle
            if mode_totals.get('bike', 0) + mode_totals.get('bicycle', 0) > MAX_TRAVEL_24H_KM_BIKE:
                errors.append(f"Total biking distance ({(mode_totals.get('bike',0)+mode_totals.get('bicycle',0)):.2f} km) exceeds the allowed {MAX_TRAVEL_24H_KM_BIKE} km for 24 hours.")
            # car (assume solo by default)
            if mode_totals.get('car', 0) > MAX_TRAVEL_24H_KM_CAR_SOLO:
                errors.append(f"Total car distance ({mode_totals.get('car'):.2f} km) exceeds the allowed {MAX_TRAVEL_24H_KM_CAR_SOLO} km for 24 hours (solo).")
            # bus -> treat as team/public transport
            if mode_totals.get('bus', 0) > MAX_TRAVEL_24H_KM_CAR_TEAM:
                errors.append(f"Total bus distance ({mode_totals.get('bus'):.2f} km) exceeds the allowed {MAX_TRAVEL_24H_KM_CAR_TEAM} km for 24 hours.")
            # train
            if mode_totals.get('train', 0) > MAX_TRAVEL_24H_KM_TRAIN:
                errors.append(f"Total train distance ({mode_totals.get('train'):.2f} km) exceeds the allowed {MAX_TRAVEL_24H_KM_TRAIN} km for 24 hours.")
            # plane
            if mode_totals.get('plane', 0) > MAX_TRAVEL_24H_KM_PLANE:
                errors.append(f"Total plane distance ({mode_totals.get('plane'):.2f} km) exceeds the allowed {MAX_TRAVEL_24H_KM_PLANE} km for 24 hours.")

            # Per-trip and generic transport checks
            for r in transport_rows:
                d = r.get('distance', 0) or 0
                if d < 0:
                    errors.append("Transport distance cannot be negative.")
                if d > MAX_TRIP_DISTANCE_KM:
                    errors.append(f"A transport trip distance ({d:.2f} km) exceeds the per-trip limit of {MAX_TRIP_DISTANCE_KM} km.")

            # Food checks
            for fr in food_rows:
                q = fr.get('quantity', 0) or 0
                if q < 0:
                    errors.append("Food quantity cannot be negative.")
                if q > FOOD_ITEM_MAX_KG:
                    errors.append(f"A food item quantity ({q:.2f} kg) exceeds the per-item limit of {FOOD_ITEM_MAX_KG} kg.")
            total_food_qty = sum(row['quantity'] for row in food_rows)
            if total_food_qty > FOOD_TOTAL_MAX_KG:
                errors.append(f"Total food quantity ({total_food_qty:.2f} kg) exceeds the allowed maximum of {FOOD_TOTAL_MAX_KG} kg.")

            # Appliance checks
            for ap in appliance_rows:
                p = ap.get('power')
                h = ap.get('hours')
                if p is not None:
                    if p < 0:
                        errors.append("Appliance power cannot be negative.")
                    if p > APPLIANCE_POWER_MAX_W:
                        errors.append(f"An appliance power value ({p:.2f} W) exceeds the per-device limit of {APPLIANCE_POWER_MAX_W} W.")
                if h is not None:
                    if h < 0:
                        errors.append("Appliance hours cannot be negative.")
                    if h > APPLIANCE_HOURS_MAX:
                        errors.append(f"Appliance hours ({h:.2f}) exceed the allowed maximum of {APPLIANCE_HOURS_MAX} hours/day.")

            if errors:
                for e in errors:
                    flash(e, 'danger')
                return render_template("calculate.html", user=user, result=None, recommendations=[])
            # ...existing code...
            # (Leave the rest of the calculation logic unchanged)

        except Exception as e:
            import traceback
            print(f"[ERROR] Exception in calculate: {e}")
            traceback.print_exc()
            flash("An error occurred during calculation. Please check your inputs and try again.", "danger")
            return render_template("calculate.html", user=user, result=None, recommendations=[])

        # Store each appliance input as a separate Activity record (IEEE formulas)
        # Power in kW, Usage Time in hours, Emission Factor in kg CO2/kWh
        ieee_power_kw = {
            'fridge': 0.3, # IEEE/sustainability typical value
            'ac': 2.0, # IEEE/sustainability typical value
            'tv': 0.08, # IEEE/sustainability typical value
            'washing_machine': 1.0, # IEEE/sustainability typical value
            'dishwasher': 2.0, # IEEE/sustainability typical value
            'microwave': 1.2, # IEEE/sustainability typical value
            'laptop': 0.06, # IEEE/sustainability typical value
            'fan': 0.05, # IEEE/sustainability typical value
            'others': 0.15 # IEEE/sustainability typical value
        }
        grid_emission_factor = 0.82 # kg CO2/kWh (typical value)
        for idx, app in enumerate(appliance_rows):
            power_kw = ieee_power_kw.get(app['type'], 0.2)
            hours = app['hours']
            emission = power_kw * hours * grid_emission_factor
            new_activity = Activity(
                user_id=user.id,
                electricity=power_kw * hours,
                food_waste=0.0,
                transport_mode=None,
                transport_subtype=None,
                transport_distance=None,
                appliance_type=app['type'],
                appliance_hours=hours,
                food_type=None,
                food_quantity=None,
                footprint=emission,
                timestamp=datetime.now(),
                water=0.0,
                details=app['type'] if app['type'] else ''
            )
            db.session.add(new_activity)

        # Store each food input as a separate Activity record (IEEE formulas)
        ieee_food_factors = {
            'meat': 27.0,
            'dairy': 6.0,
            'poultry': 6.0,
            'plant': 0.5,
            'fruits': 0.5,
            'vegetables': 0.5,
            'nuts': 0.5,
            'sweets': 0.5,
            'beverages': 0.5,
            'others': 2.5
        }
        for idx, row in enumerate(food_rows):
            qty = row['quantity']
            typ = row['type']
            factor = ieee_food_factors.get(typ, 2.5)
            emission = qty * factor
            new_activity = Activity(
                user_id=user.id,
                electricity=0.0,
                food_waste=qty,
                transport_mode=None,
                transport_subtype=None,
                transport_distance=None,
                appliance_type=None,
                appliance_hours=None,
                food_type=typ,
                food_quantity=qty,
                footprint=emission,
                timestamp=datetime.now(),
                water=0.0,
                details=typ if typ else ''
            )
            db.session.add(new_activity)

        # Store each transport input as a separate Activity record (IEEE formulas)
        ieee_transport_factors = {
            'car_gasoline': 0.23,
            'car_diesel': 0.29,
            'car_electric': 0.05,
            'car_hybrid': 0.15,
            'bus': 0.08,
            'train': 0.06,
            'metro': 0.04,
            'bike': 0.05,
            'bicycle': 0.02,
            'walking': 0.0,
            'others': 0.1
        }
        for idx, row in enumerate(transport_rows):
            dist = row['distance']
            mode = row['mode']
            subtype = row['subtype']
            # Map subtypes to IEEE factors
            if mode == 'car' and subtype:
                key = f"car_{subtype}"
            elif mode == 'bus' and subtype:
                if subtype == 'city':
                    key = 'bus_city'
                elif subtype == 'intercity':
                    key = 'bus_intercity'
                elif subtype == 'electric':
                    key = 'bus_electric'
                else:
                    key = 'bus'
            elif mode == 'train' and subtype:
                if subtype == 'electric':
                    key = 'train_electric'
                elif subtype == 'diesel':
                    key = 'train_diesel'
                elif subtype == 'metro':
                    key = 'metro'
                else:
                    key = 'train'
            elif mode == 'bike' and subtype:
                if subtype == 'manual':
                    key = 'bicycle'
                elif subtype == 'electric':
                    key = 'bike_electric'
                elif subtype == 'motorbike':
                    key = 'motorbike'
                else:
                    key = 'bike'
            elif mode == 'walking':
                key = 'walking'
            else:
                key = mode
            # IEEE factors for subtypes
            ieee_transport_factors.update({
                'bus_city': 0.08,
                'bus_intercity': 0.12,
                'bus_electric': 0.03,
                'train_electric': 0.04,
                'train_diesel': 0.09,
                'metro': 0.03,
                'bike_electric': 0.02,
                'motorbike': 0.12,
                'bicycle': 0.01
            })
            factor = ieee_transport_factors.get(key, 0.1)
            emission = dist * factor
            new_activity = Activity(
                user_id=user.id,
                electricity=0.0,
                food_waste=0.0,
                transport_mode=mode,
                transport_subtype=subtype,
                transport_distance=dist,
                appliance_type=None,
                appliance_hours=None,
                food_type=None,
                food_quantity=None,
                footprint=emission,
                timestamp=datetime.now(),
                water=0.0,
                details=mode if mode else ''
            )
            db.session.add(new_activity)
        db.session.commit()

        # Predict carbon footprint using trained model and show recommendations
        # Prepare input for model (aggregate values)
        # You may want to aggregate appliance, food, transport, water usage, etc. for prediction
        total_electricity = sum(app['power'] * app['hours'] for app in appliance_rows)
        total_water = 0.0 # Add water usage if available from form
        total_food_waste = sum(row['quantity'] for row in food_rows)
        # For location, use one-hot encoding for the user's location (if available)
        location = request.form.get('location') or 'Location'
        # Build input vector for model
        # Get feature order from training
        feature_order = ['Electricity Usage (kWh)', 'Water Usage (Liters)', 'Food Waste (kg)',
                        'Location_Bangalore', 'Location_Chennai', 'Location_Delhi', 'Location_Kolkata', 'Location_Location', 'Location_Mumbai']
        location_onehot = [0]*6
        location_map = {'Bangalore':3, 'Chennai':4, 'Delhi':5, 'Kolkata':6, 'Location':7, 'Mumbai':8}
        if location in location_map:
            location_onehot[location_map[location]-3] = 1
        # Compose input
        sample_input = [total_electricity, total_water, total_food_waste] + location_onehot
        scaler, ml_model = model
        sample_input_scaled = scaler.transform([sample_input])
        predicted_cf = ml_model.predict(sample_input_scaled)[0]
        # Recommendations logic (same as train_model.py)
        def get_recommendations(predicted_cf):
            # Build a prioritized, non-repeating recommendation list based on ranges
            recs = []

            # Base suggestions bucketed by predicted footprint bands
            if predicted_cf < 100:
                recs += [
                    "Excellent — your predicted footprint is very low. Keep those habits going!",
                    "Share your progress to inspire others and keep your momentum.",
                    "Maintain active transport (walk/cycle) and a plant-forward diet."
                ]
            elif predicted_cf < 300:
                recs += [
                    "You're doing well — focus on small consistent gains (switch off idle appliances).",
                    "Introduce weekly meat-free meals and reduce food waste with meal planning.",
                    "Consider optimizing commutes: public transit, carpooling, or cycling where safe."
                ]
            elif predicted_cf < 600:
                recs += [
                    "Moderate footprint — target the biggest contributors: transport, diet, or home energy.",
                    "Switch to LED lighting and energy-efficient appliances where possible.",
                    "Reduce driving alone: carpool, use public transport, or combine errands.",
                    "Adopt water- and energy-saving habits (shorter showers, full laundry loads)."
                ]
            else:
                recs += [
                    "High predicted footprint — prioritise high-impact actions first (limit flights, reduce car use).",
                    "Move to renewable or greener energy providers if available.",
                    "Adopt plant-forward meals, reduce red meat, and avoid processed high-emission foods.",
                    "Use programmable thermostats and reduce HVAC run-time where comfortable."
                ]

            # Add general practical tips for mid/high ranges
            if predicted_cf >= 300:
                recs += [
                    "Unplug devices and use smart power strips to avoid phantom loads.",
                    "Consider energy audits or simple improvements like LED bulbs and efficient appliances.",
                    "Combine trips, maintain vehicles, and check tyre pressure to improve fuel efficiency.",
                    "Compost food scraps and reduce single-use packaging where possible.",
                    "Explore community solar or bulk-buying schemes for energy-efficient upgrades.",
                    "Consider switching to a green energy tariff and check available grants for home efficiency upgrades."
                ]

            # Ensure we don't repeat similar tips — return deduplicated list preserving order
            def dedupe(seq):
                seen = set()
                out = []
                for s in seq:
                    if s not in seen:
                        seen.add(s)
                        out.append(s)
                return out

            return dedupe(recs)
        recommendations = get_recommendations(predicted_cf)
        flash(f"Predicted Carbon Footprint: {predicted_cf:.2f} kg CO₂", "info")
        for rec in recommendations:
            flash(rec, "success")
        return redirect(url_for("dashboard"))

    return render_template("calculate.html", user=user, result=None, recommendations=[])


# Leaderboard route
@app.route("/leaderboard")
def leaderboard():
    users = User.query.all()
    leaderboard_data = []
    for user in users:
        activities = Activity.query.filter_by(user_id=user.id).all()
        total_footprint = sum(act.footprint for act in activities) if activities else 0
        # Use same smooth reward mapping as the dashboard so leaderboard matches
        if total_footprint == 0:
            # Show zero for users who haven't logged activity yet
            reward_points = 0
        else:
            # Tunable parameters (keep in sync with dashboard):
            min_points = 100
            max_points = 100000
            sat = 1000.0
            power = 0.7

            norm = 1.0 / (1.0 + (total_footprint / sat) ** power)
            reward_points = int(round(min_points + (max_points - min_points) * norm))
        leaderboard_data.append({
            'username': user.username,
            'total_footprint': total_footprint,
            'reward_points': reward_points
        })
    leaderboard_data.sort(key=lambda x: (-x['reward_points'], x['total_footprint']))
    return render_template("leaderboard.html", leaderboard=leaderboard_data)

@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully.", "info")
    return redirect(url_for("index"))

# Route to handle recommendation status updates
@app.route("/update_recommendation", methods=["POST"])
def update_recommendation():
    if "username" not in session:
        return jsonify({"error": "Not logged in"}), 401
    
    data = request.get_json()
    user = User.query.filter_by(username=session["username"]).first()
    
    if not user:
        return jsonify({"error": "User not found"}), 404
    
    rec_text = data.get("recommendation")
    is_done = data.get("isDone", False)
    # Optional submission timestamp to scope this recommendation to a specific submission
    submission_ts = data.get("submissionTimestamp") or data.get("submission_ts") or None
    
    if not rec_text:
        return jsonify({"error": "No recommendation text provided"}), 400
    
    # Find or create recommendation status
    # Try to find a status record that matches both text and submission timestamp (if provided).
    query_kwargs = {'user_id': user.id, 'recommendation_text': rec_text}
    if submission_ts:
        query_kwargs['submission_ts'] = submission_ts
    rec_status = RecommendationStatus.query.filter_by(**query_kwargs).first()
    
    if not rec_status:
        rec_status = RecommendationStatus(
            user_id=user.id,
            recommendation_text=rec_text,
            submission_ts=submission_ts,
            is_done=is_done,
            marked_date=datetime.now() if is_done else None
        )
        db.session.add(rec_status)
    else:
        rec_status.is_done = is_done
        rec_status.marked_date = datetime.now() if is_done else None
    
    db.session.commit()
    return jsonify({"success": True, "isDone": is_done})


@app.route('/download_report')
def download_report():
    """Generate a CSV report for a specific submission (by rounded timestamp).

    Expects query parameter: submission_ts (formatted as '%Y-%m-%d %H:%M')
    """
    if "username" not in session:
        return redirect(url_for('login'))

    submission_ts = request.args.get('submission_ts') or request.args.get('submissionTimestamp')
    if not submission_ts:
        return "Missing submission_ts parameter", 400

    user = User.query.filter_by(username=session['username']).first()
    if not user:
        return "User not found", 404

    # Collect activities and group by rounded timestamp (same logic as dashboard)
    from collections import defaultdict
    activities = Activity.query.filter_by(user_id=user.id).order_by(Activity.timestamp.desc()).all()
    grouped = defaultdict(list)
    for act in activities:
        ts = act.timestamp.replace(second=0, microsecond=0) if act.timestamp else None
        grouped[ts].append(act)

    # Find the group matching requested submission_ts
    target_group = None
    target_ts = None
    for ts, acts in grouped.items():
        formatted = ts.strftime('%Y-%m-%d %H:%M') if ts else ''
        if formatted == submission_ts:
            target_group = acts
            target_ts = ts
            break

    if target_group is None:
        return "Submission not found", 404

    # Build CSV in-memory
    si = io.StringIO()
    writer = csv.writer(si)

    # Header summary
    writer.writerow([f"User:", user.username])
    writer.writerow([f"Submission Timestamp:", submission_ts])
    total_footprint = sum(a.footprint for a in target_group)
    writer.writerow([f"Total CO2 (kg):", f"{total_footprint:.2f}"])
    writer.writerow([])

    # Appliances
    writer.writerow(["Appliances"])
    writer.writerow(["Type", "Hours", "CO2 (kg)"])
    for a in target_group:
        if a.appliance_type:
            writer.writerow([a.appliance_type or '', a.appliance_hours or '', f"{(a.footprint or 0):.2f}"])
    writer.writerow([])

    # Food
    writer.writerow(["Food"])
    writer.writerow(["Type", "Quantity", "CO2 (kg)"])
    for a in target_group:
        if a.food_type:
            writer.writerow([a.food_type or '', a.food_quantity or '', f"{(a.footprint or 0):.2f}"])
    writer.writerow([])

    # Transport
    writer.writerow(["Transport"])
    writer.writerow(["Mode", "Subtype", "Distance", "CO2 (kg)"])
    for a in target_group:
        if a.transport_mode:
            writer.writerow([a.transport_mode or '', a.transport_subtype or '', a.transport_distance or '', f"{(a.footprint or 0):.2f}"])
    writer.writerow([])

    # Recommendations for this submission (regenerate to keep consistent with UI)
    def get_submission_recommendations_for_report(acts):
        # Reuse existing per-row logic but simplified for report
        appliance_inputs = [{'type': a.appliance_type, 'hours': a.appliance_hours, 'footprint': a.footprint} for a in acts if a.appliance_type]
        food_inputs = [{'type': a.food_type, 'quantity': a.food_quantity, 'footprint': a.footprint} for a in acts if a.food_type]
        transport_inputs = [{'mode': a.transport_mode, 'subtype': a.transport_subtype, 'distance': a.transport_distance, 'footprint': a.footprint} for a in acts if a.transport_mode]
        appliance_total = sum(float(x['footprint'] or 0) for x in appliance_inputs) if appliance_inputs else 0
        food_total = sum(float(x['footprint'] or 0) for x in food_inputs) if food_inputs else 0
        transport_total = sum(float(x['footprint'] or 0) for x in transport_inputs) if transport_inputs else 0
        total = appliance_total + food_total + transport_total

        recs = []
        def add_rec(text):
            if text not in recs:
                recs.append(text)

        def pct(v):
            return (v / total * 100) if total > 0 else 0

        tp = pct(transport_total)
        fp = pct(food_total)
        ap = pct(appliance_total)

        if transport_total > 0:
            add_rec(f"Transport contributed {tp:.0f}% ({transport_total:.1f} kg CO2). Consider public transport or combining trips.")
        if food_total > 0:
            add_rec(f"Food contributed {fp:.0f}% ({food_total:.1f} kg CO2). Try 1-2 meat free days.")
        if appliance_total > 0:
            add_rec(f"Electricity use contributed {ap:.0f}% ({appliance_total:.1f} kg CO2). Unplug idle devices and use eco cycles.")
        add_rec("Track monthly changes and set 2–3 achievable reduction goals.")
        return recs

    recs = get_submission_recommendations_for_report(target_group)
    writer.writerow(["Recommendations"])
    for r in recs:
        writer.writerow([r])

    csv_content = si.getvalue()
    si.close()

    # Build response
    filename = f"report_{user.username}_{submission_ts.replace(' ', '_').replace(':','-')}.csv"
    response = make_response(csv_content)
    response.headers['Content-Type'] = 'text/csv; charset=utf-8'
    response.headers['Content-Disposition'] = f'attachment; filename="{filename}"'
    return response



# Admin access decorator
def admin_required(f):
    def wrapper(*args, **kwargs):
        if "username" not in session:
            return redirect(url_for("login"))
        user = User.query.filter_by(username=session["username"]).first()
        if not user or user.username != "admin":
            flash("Admin access required.", "danger")
            return redirect(url_for("dashboard"))
        return f(*args, **kwargs)
    wrapper.__name__ = f.__name__
    return wrapper

@app.route("/admin")
@admin_required
def admin_panel():
    users = User.query.all()
    user_data = []
    
    for user in users:
        # Get all activities for the user
        activities = Activity.query.filter_by(user_id=user.id).all()
        recommendations = RecommendationStatus.query.filter_by(user_id=user.id).all()
        
        # Calculate user statistics
        total_co2 = sum(act.footprint for act in activities) if activities else 0
        avg_co2 = total_co2 / len(activities) if activities else 0
        completed_recs = len([r for r in recommendations if r.is_done])
        total_recs = len(recommendations)
        
        # Get last activity date
        last_activity = Activity.query.filter_by(user_id=user.id).order_by(Activity.timestamp.desc()).first()
        last_active = last_activity.timestamp if last_activity else None

        # Re-generate recommendations based on stored activities (like on the dashboard)
        # so admin can see how many recommendations were suggested in total
        from collections import defaultdict
        # Group activities by timestamp (rounded to minute)
        grouped = defaultdict(list)
        for act in activities:
            ts = act.timestamp.replace(second=0, microsecond=0) if act.timestamp else None
            grouped[ts].append(act)

        dashboard_rows = []
        for ts, acts in grouped.items():
            # Aggregate appliance hours to a max of 24 per submission
            raw_appliance_inputs = [
                {
                    'type': f"{a.appliance_type}",
                    'hours': float(a.appliance_hours) if a.appliance_hours is not None else 0.0,
                    'footprint': float(a.footprint) if a.footprint is not None else 0.0
                }
                for a in acts if a.appliance_type
            ]
            total_hours = sum(app['hours'] for app in raw_appliance_inputs)
            if total_hours > 0:
                scale = min(1, 24 / total_hours)
                for app in raw_appliance_inputs:
                    app['hours'] = round(app['hours'] * scale, 2)
            appliance_inputs = [
                {
                    'type': app['type'],
                    'hours': str(app['hours']),
                    'footprint': f"{app['footprint']:.2f}"
                }
                for app in raw_appliance_inputs
            ]
            food_inputs = [
                {
                    'type': f"{a.food_type}",
                    'quantity': str(a.food_quantity),
                    'footprint': f"{a.footprint:.2f}"
                }
                for a in acts if a.food_type
            ]
            transport_inputs = [
                {
                    'mode': f"{a.transport_mode}",
                    'subtype': str(a.transport_subtype) if a.transport_subtype else '',
                    'distance': str(a.transport_distance),
                    'footprint': f"{a.footprint:.2f}"
                }
                for a in acts if a.transport_mode
            ]
            total_footprint = sum(a.footprint for a in acts)
            row = {
                'timestamp': ts.strftime('%Y-%m-%d %H:%M') if ts else '',
                'appliance_inputs': appliance_inputs,
                'food_inputs': food_inputs,
                'transport_inputs': transport_inputs,
                'footprints': [f"{a.footprint:.2f}" for a in acts],
                'total_footprint': f"{total_footprint:.2f}"
            }
            dashboard_rows.append(row)

        # Recreate recommendation generation used on dashboard
        def get_submission_recommendations(row):
            appliance_total = sum(float(app['footprint']) for app in row['appliance_inputs']) if row['appliance_inputs'] else 0
            food_total = sum(float(food['footprint']) for food in row['food_inputs']) if row['food_inputs'] else 0
            transport_total = sum(float(t['footprint']) for t in row['transport_inputs']) if row['transport_inputs'] else 0
            total_footprint = appliance_total + food_total + transport_total

            recs = []

            def add_rec(category, text, score=0):
                recs.append({'category': category, 'text': text, 'score': score})

            def pct(value):
                try:
                    return (value / total_footprint * 100) if total_footprint > 0 else 0
                except Exception:
                    return 0

            transport_pct = pct(transport_total)
            food_pct = pct(food_total)
            appliance_pct = pct(appliance_total)

            if transport_total > 0:
                add_rec('Transport', f"Transport contributed {transport_pct:.0f}% ({transport_total:.1f} kg CO₂). Prioritise public transport, carpooling, or combine trips.", score=transport_total)
                if transport_pct >= 50:
                    add_rec('Transport', "High transport share — consider replacing short car trips with walking/biking and reduce flights where possible.", score=transport_total)
                else:
                    add_rec('Transport', "Even small changes in daily commuting (e.g. 1-2 days/week car-free) can cut transport emissions noticeably.", score=transport_total)

            if food_total > 0:
                add_rec('Food', f"Food contributed {food_pct:.0f}% ({food_total:.1f} kg CO₂). Try 1–2 meat-free days and reduce food waste.", score=food_total)
                if food_pct >= 40:
                    add_rec('Food', "Large food footprint — favour legumes, whole grains and seasonal/local produce to reduce impact.", score=food_total)
                else:
                    add_rec('Food', "Small diet tweaks (swap red meat for plant proteins) add up over time.", score=food_total)

            if appliance_total > 0:
                add_rec('Appliance', f"Electricity use contributed {appliance_pct:.0f}% ({appliance_total:.1f} kg CO₂). Unplug idle devices and switch to LED bulbs.", score=appliance_total)
                add_rec('Appliance', "Run full loads, use eco cycles, and consider energy-efficient replacements when devices age.", score=appliance_total)

            add_rec('General', "Track monthly changes and set 2–3 achievable reduction goals.")
            add_rec('General', "Join local sustainability groups or workplace challenges to share tips and stay motivated.")
            if total_footprint >= 300:
                add_rec('General', "Explore green energy tariffs, community solar, or available grants for efficiency upgrades.")

            # Deduplicate by text preserving order
            seen_text = set()
            out = []
            for r in recs:
                if r['text'] not in seen_text:
                    seen_text.add(r['text'])
                    out.append(r)
            return out

        all_recommendations = [get_submission_recommendations(row) for row in dashboard_rows]
        generated_total_recs = sum(len(rlist) for rlist in all_recommendations)

        # Map persisted recommendation statuses by submission_ts only
        persisted_map = {}
        for r in recommendations:
            sub = r.submission_ts if getattr(r, 'submission_ts', None) else 'global'
            persisted_map.setdefault(sub, {})[r.recommendation_text] = r.is_done
        # Count how many generated recommendation instances are considered completed (match by submission_ts only)
        generated_completed = 0
        for i, rlist in enumerate(all_recommendations):
            # Determine timestamp for this recommendation list (dashboard_rows aligns by index)
            ts = dashboard_rows[i]['timestamp'] if i < len(dashboard_rows) else 'global'
            for r in rlist:
                text = r.get('text') if isinstance(r, dict) else str(r)
                if persisted_map.get(ts) and persisted_map.get(ts).get(text):
                    generated_completed += 1

        # Build lists of generated recommendation texts (deduplicated) and compute which are pending
        gen_texts = []
        seen = set()
        for rlist in all_recommendations:
            for r in rlist:
                t = r['text']
                if t not in seen:
                    seen.add(t)
                    gen_texts.append(t)

    # Pending recommendation computation removed for admin UI — admin will no longer display per-user pending lists

        user_data.append({
            'id': user.id,
            'username': user.username,
            'email': user.email,
            'created_at': user.created_at,
            'total_co2': total_co2,
            'avg_co2': avg_co2,
            'activity_count': len(activities),
            'calculation_count': len(dashboard_rows),
            'completed_recommendations': completed_recs,
            'total_recommendations': total_recs,
            'generated_total_recommendations': generated_total_recs,
            'generated_completed_recommendations': generated_completed,
            'last_active': last_active
        })
    
    return render_template("admin_dashboard.html", users=user_data)

# Keep backward compatibility: register the old endpoint name 'admin_dashboard'
# pointing to the same view function so templates and url_for calls using
# 'admin_dashboard' do not break after the function rename.
app.add_url_rule("/admin", endpoint="admin_dashboard", view_func=admin_panel)

@app.route("/admin/user/<int:user_id>")
@admin_required
def user_details(user_id):
    user = User.query.get_or_404(user_id)
    activities = Activity.query.filter_by(user_id=user.id).order_by(Activity.timestamp.desc()).all()
    persisted_recs = RecommendationStatus.query.filter_by(user_id=user.id).all()

    # Map persisted statuses by submission timestamp and recommendation text
    persisted_map = {}
    for r in persisted_recs:
        sub = r.submission_ts if getattr(r, 'submission_ts', None) else 'global'
        persisted_map.setdefault(sub, {})[r.recommendation_text] = r.is_done

    # Calculate total and average footprint
    total_footprint = sum(act.footprint for act in activities) if activities else 0
    avg_footprint = total_footprint / len(activities) if activities else 0

    # Group activities into submissions (rounded timestamp) and recreate recommendations per submission
    from collections import defaultdict
    grouped = defaultdict(list)
    for act in activities:
        ts = act.timestamp.replace(second=0, microsecond=0) if act.timestamp else None
        grouped[ts].append(act)

    dashboard_rows = []
    for ts, acts in grouped.items():
        # Aggregate appliance hours to a max of 24 per submission
        raw_appliance_inputs = [
            {
                'type': f"{a.appliance_type}",
                'hours': float(a.appliance_hours) if a.appliance_hours is not None else 0.0,
                'footprint': float(a.footprint) if a.footprint is not None else 0.0
            }
            for a in acts if a.appliance_type
        ]
        total_hours = sum(app['hours'] for app in raw_appliance_inputs)
        if total_hours > 0:
            scale = min(1, 24 / total_hours)
            for app in raw_appliance_inputs:
                app['hours'] = round(app['hours'] * scale, 2)
        appliance_inputs = [
            {
                'type': app['type'],
                'hours': str(app['hours']),
                'footprint': f"{app['footprint']:.2f}"
            }
            for app in raw_appliance_inputs
        ]
        food_inputs = [
            {
                'type': f"{a.food_type}",
                'quantity': str(a.food_quantity),
                'footprint': f"{a.footprint:.2f}"
            }
            for a in acts if a.food_type
        ]
        transport_inputs = [
            {
                'mode': f"{a.transport_mode}",
                'subtype': str(a.transport_subtype) if a.transport_subtype else '',
                'distance': str(a.transport_distance),
                'footprint': f"{a.footprint:.2f}"
            }
            for a in acts if a.transport_mode
        ]
        total_footprint_row = sum(a.footprint for a in acts)
        row = {
            'timestamp': ts.strftime('%Y-%m-%d %H:%M') if ts else '',
            'appliance_inputs': appliance_inputs,
            'food_inputs': food_inputs,
            'transport_inputs': transport_inputs,
            'footprints': [f"{a.footprint:.2f}" for a in acts],
            'total_footprint': f"{total_footprint_row:.2f}"
        }
        dashboard_rows.append(row)

    # Recreate recommendation generation (same logic as dashboard)
    def get_submission_recommendations(row):
        appliance_total = sum(float(app['footprint']) for app in row['appliance_inputs']) if row['appliance_inputs'] else 0
        food_total = sum(float(food['footprint']) for food in row['food_inputs']) if row['food_inputs'] else 0
        transport_total = sum(float(t['footprint']) for t in row['transport_inputs']) if row['transport_inputs'] else 0
        total_footprint = appliance_total + food_total + transport_total

        recs = []

        def add_rec(category, text, score=0):
            recs.append({'category': category, 'text': text, 'score': score})

        def pct(value):
            try:
                return (value / total_footprint * 100) if total_footprint > 0 else 0
            except Exception:
                return 0

        transport_pct = pct(transport_total)
        food_pct = pct(food_total)
        appliance_pct = pct(appliance_total)

        if transport_total > 0:
            add_rec('Transport', f"Transport contributed {transport_pct:.0f}% ({transport_total:.1f} kg CO₂). Prioritise public transport, carpooling, or combine trips.", score=transport_total)
            if transport_pct >= 50:
                add_rec('Transport', "High transport share — consider replacing short car trips with walking/biking and reduce flights where possible.", score=transport_total)
            else:
                add_rec('Transport', "Even small changes in daily commuting (e.g. 1-2 days/week car-free) can cut transport emissions noticeably.", score=transport_total)

        if food_total > 0:
            add_rec('Food', f"Food contributed {food_pct:.0f}% ({food_total:.1f} kg CO₂). Try 1–2 meat-free days and reduce food waste.", score=food_total)
            if food_pct >= 40:
                add_rec('Food', "Large food footprint — favour legumes, whole grains and seasonal/local produce to reduce impact.", score=food_total)
            else:
                add_rec('Food', "Small diet tweaks (swap red meat for plant proteins) add up over time.", score=food_total)

        if appliance_total > 0:
            add_rec('Appliance', f"Electricity use contributed {appliance_pct:.0f}% ({appliance_total:.1f} kg CO₂). Unplug idle devices and switch to LED bulbs.", score=appliance_total)
            add_rec('Appliance', "Run full loads, use eco cycles, and consider energy-efficient replacements when devices age.", score=appliance_total)

        add_rec('General', "Track monthly changes and set 2–3 achievable reduction goals.")
        add_rec('General', "Join local sustainability groups or workplace challenges to share tips and stay motivated.")
        if total_footprint >= 300:
            add_rec('General', "Explore green energy tariffs, community solar, or available grants for efficiency upgrades.")

        # Deduplicate by text preserving order
        seen_text = set()
        out = []
        for r in recs:
            if r['text'] not in seen_text:
                seen_text.add(r['text'])
                out.append(r)
        return out

    all_recommendations = [get_submission_recommendations(row) for row in dashboard_rows]

    # Flatten recommendation entries and compute is_done using submission-scoped persisted_map, with flat fallback
    flattened_recs = []
    for i, rlist in enumerate(all_recommendations):
        ts = dashboard_rows[i]['timestamp'] if i < len(dashboard_rows) else 'global'
        for r in rlist:
            text = r['text']
            # Only consider submission-scoped persisted statuses; do not fall back to legacy flat flags
            is_done = bool(persisted_map.get(ts, {}).get(text, False))
            flattened_recs.append({'recommendation_text': text, 'is_done': is_done})

    # Group activities by type
    transport_activities = [a for a in activities if a.transport_mode]
    food_activities = [a for a in activities if a.food_type]
    appliance_activities = [a for a in activities if a.appliance_type]

    return render_template(
        "user_details.html",
        user=user,
        activities=activities,
        recommendations=flattened_recs,
        total_footprint=round(total_footprint, 2),
        avg_footprint=round(avg_footprint, 2),
        transport_activities=transport_activities,
        food_activities=food_activities,
        appliance_activities=appliance_activities
    )

# ---------- Run App ---------- #
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        

            
    app.run(debug=True)

