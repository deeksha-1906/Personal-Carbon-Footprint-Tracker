from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)

    created_at = db.Column(db.DateTime, nullable=False, default=db.func.current_timestamp())
    is_admin = db.Column(db.Boolean, default=False)

    activities = db.relationship('Activity', backref='user', lazy=True)


class RecommendationStatus(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    recommendation_text = db.Column(db.String(500), nullable=False)
    # Optional submission identifier (ISO timestamp string) to scope a recommendation to a specific user submission
    submission_ts = db.Column(db.String(64), nullable=True)
    is_done = db.Column(db.Boolean, default=False)
    marked_date = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, default=db.func.current_timestamp())

class Activity(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    electricity = db.Column(db.Float)
    water = db.Column(db.Float, nullable=False)
    food_waste = db.Column(db.Float)
    footprint = db.Column(db.Float)
    timestamp = db.Column(db.DateTime)
    transport_mode = db.Column(db.String(256))
    transport_subtype = db.Column(db.String(256))
    transport_distance = db.Column(db.Float)
    appliance_type = db.Column(db.String(256))
    appliance_hours = db.Column(db.Float)
    food_type = db.Column(db.String(256))
    food_quantity = db.Column(db.Float)
    details = db.Column(db.String(128))