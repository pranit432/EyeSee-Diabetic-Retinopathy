import logging
import os
import re
import secrets
import uuid
from datetime import datetime
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session, abort, send_from_directory
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.xception import preprocess_input
from werkzeug.security import generate_password_hash, check_password_hash
from cloudant.client import Cloudant

# ---------------------------------------------------------------------------
# 1. Initialize Flask App & Secret Key
# ---------------------------------------------------------------------------
app = Flask(__name__)
# Required for managing user sessions. Set FLASK_SECRET_KEY in your environment
# for a stable key across restarts; otherwise a random one is generated each run
# (existing sessions will be invalidated on restart, which is fine for dev use).
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)

# Session cookie hardening. SECURE requires HTTPS, so it's opt-in via env var -
# leave it unset for local http:// dev, set FORCE_SECURE_COOKIES=1 once this
# is actually deployed behind HTTPS.
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['SESSION_COOKIE_SECURE'] = os.environ.get("FORCE_SECURE_COOKIES") == "1"

# Basic brute-force protection on auth endpoints.
limiter = Limiter(get_remote_address, app=app, default_limits=[])

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# Security event logging - failed logins, rate-limit hits, etc. Goes to
# security.log next to app.py; rotate/ship this externally in production.
security_logger = logging.getLogger("eyesee.security")
security_logger.setLevel(logging.INFO)
_security_handler = logging.FileHandler("security.log")
_security_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
security_logger.addHandler(_security_handler)


@app.errorhandler(429)
def ratelimit_handler(e):
    security_logger.warning("Rate limit exceeded from %s on %s", get_remote_address(), request.path)
    return render_template('login.html', msg="Too many attempts. Please wait a moment and try again."), 429

# Create uploads directory if it doesn't exist
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png'}

# ---------------------------------------------------------------------------
# 2. Load Saved Model
# ---------------------------------------------------------------------------
# Update path if your model file name is different (e.g., 'model.h5' or 'dr_xception.h5')
MODEL_PATH = "diabetic_retinopathy_xception.h5" 
try:
    model = load_model(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Class labels mapping for Diabetic Retinopathy
CLASSES = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative DR']

# ---------------------------------------------------------------------------
# 3. Cloudant Database Connection Setup
# ---------------------------------------------------------------------------
# API_KEY and ACCOUNT_NAME must be supplied via environment variables - see
# README.md "Configure environment variables". Never hardcode credentials here.
API_KEY = os.environ["CLOUDANT_API_KEY"]
ACCOUNT_NAME = os.environ["CLOUDANT_ACCOUNT_NAME"]
DB_NAME = "diabetic-retinopathy-db"

# Establish persistent Cloudant connection
client = Cloudant.iam(ACCOUNT_NAME, API_KEY, connect=True)

if DB_NAME in client.all_dbs():
    my_database = client[DB_NAME]
else:
    my_database = client.create_database(DB_NAME)

# ---------------------------------------------------------------------------
# 4. Web Routes
# ---------------------------------------------------------------------------

# Home / Index Page
@app.route('/')
def home():
    return render_template('index.html')


# User Registration Route
@app.route('/register', methods=['GET', 'POST'])
@limiter.limit("10 per minute")
def register():
    if request.method == 'POST':
        username = request.form['username'].strip()
        email = request.form['email'].strip().lower()
        password = request.form['password']

        if not username:
            return render_template('register.html', msg="Please enter a username.")
        if not EMAIL_RE.match(email):
            return render_template('register.html', msg="Please enter a valid email address.")
        if len(password) < 8:
            return render_template('register.html', msg="Password must be at least 8 characters long.")

        # Construct query to check if user already exists
        query = {'_id': email}
        docs = my_database.get_query_result(query)

        # Check if user document already exists
        if len(docs.all()) == 0:
            user_data = {
                '_id': email,
                'username': username,
                'password': generate_password_hash(password)
            }
            my_database.create_document(user_data)
            return render_template('login.html', msg="Registration successful! Please login.")
        else:
            return render_template('register.html', msg="User already registered. Please login.")
            
    return render_template('register.html')


# User Login Route
@app.route('/login', methods=['GET', 'POST'])
@limiter.limit("5 per minute")
def login():
    if request.method == 'POST':
        user_id = request.form['email'].strip().lower()
        passw = request.form['password']

        if not EMAIL_RE.match(user_id) or not passw:
            return render_template('login.html', msg="Please enter a valid email and password.")

        query = {'_id': user_id}
        docs = my_database.get_query_result(query)
        doc_list = docs.all()

        if len(doc_list) == 0:
            security_logger.info("Login attempt for unknown account %s from %s", user_id, get_remote_address())
            return render_template('login.html', msg="User ID not found. Please register first.")
        else:
            stored_user = doc_list[0]
            if check_password_hash(stored_user['password'], passw):
                security_logger.info("Successful login for %s from %s", user_id, get_remote_address())
                session['user'] = user_id
                return redirect(url_for('predict_page'))
            else:
                security_logger.warning("Failed login attempt for %s from %s", user_id, get_remote_address())
                return render_template('login.html', msg="Incorrect credentials provided.")
                
    return render_template('login.html')


# Prediction Dashboard & Processing Route
@app.route('/prediction', methods=['GET', 'POST'])
def predict_page():
    if 'user' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        if 'image' not in request.files:
            return render_template('prediction.html', msg="No file uploaded.")

        file = request.files['image']
        if file.filename == '':
            return render_template('prediction.html', msg="No image selected.")

        if file:
            extension = os.path.splitext(file.filename)[1].lower()
            if extension not in ALLOWED_EXTENSIONS:
                return render_template('prediction.html', msg="Please upload a JPG or PNG image.")

            # Save under a generated name, never the one sent by the browser
            scan_id = uuid.uuid4().hex
            stored_name = scan_id + extension
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], stored_name)
            file.save(file_path)

            # Image Preprocessing using Keras (Xception architecture expects 299x299)
            try:
                img = image.load_img(file_path, target_size=(299, 299))
            except OSError:
                os.remove(file_path)
                return render_template('prediction.html', msg="That file could not be read as an image.")
            x = image.img_to_array(img)
            x = np.expand_dims(x, axis=0)
            x = preprocess_input(x)

            # Perform prediction
            preds = model.predict(x)
            pred_class_index = np.argmax(preds, axis=1)[0]
            result = CLASSES[pred_class_index]

            my_database.create_document({
                '_id': 'scan:' + scan_id,
                'type': 'scan',
                'user': session['user'],
                'stage': result,
                'image': stored_name,
                'original_name': file.filename,
                'created': datetime.now().astimezone().isoformat()
            })

            return render_template('prediction.html', prediction=result)

    return render_template('prediction.html')


# Scan History - only ever shows the logged-in user's own scans
@app.route('/scans')
def scan_history():
    if 'user' not in session:
        return redirect(url_for('login'))

    docs = my_database.get_query_result({'type': 'scan', 'user': session['user']})
    scans = sorted(docs.all(), key=lambda scan: scan['created'], reverse=True)
    for scan in scans:
        scan['date'] = datetime.fromisoformat(scan['created']).strftime('%d %b %Y, %H:%M')

    return render_template('history.html', scans=scans)


@app.route('/scans/<scan_id>/image')
def scan_image(scan_id):
    if 'user' not in session:
        abort(404)

    # Ownership is checked on the server; other users get the same 404
    docs = my_database.get_query_result({'_id': 'scan:' + scan_id}).all()
    if not docs or docs[0].get('user') != session['user']:
        abort(404)

    response = send_from_directory(os.path.abspath(app.config['UPLOAD_FOLDER']), docs[0]['image'])
    response.headers['Cache-Control'] = 'private, no-store'
    return response


# User Logout Route
@app.route('/logout')
def logout():
    session.pop('user', None)
    return render_template('logout.html')


# ---------------------------------------------------------------------------
# 5. Main Application Entry Point
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    # debug=True leaks stack traces to visitors and exposes Werkzeug's
    # interactive debugger (arbitrary code execution via a PIN) on any
    # unhandled error. Opt into it explicitly for local development only.
    debug_mode = os.environ.get("FLASK_DEBUG") == "1"
    app.run(debug=debug_mode, port=5000)