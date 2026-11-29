import os
import numpy as np
import cv2
import re
import smtplib
import pyotp  # Requires: pip install pyotp
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from werkzeug.utils import secure_filename
from flask import Blueprint, request, jsonify, current_app
from werkzeug.security import generate_password_hash, check_password_hash
from flask_jwt_extended import create_access_token, jwt_required, get_jwt_identity, get_jwt
from backend.models import db, User, SignupRequest, ResetRequest, Room, Report, Course, ArchivedReport
from datetime import datetime, timedelta
import io
from PIL import Image
from backend.extensions import cache
pending_signups = {}
pending_resets = {}  # NEW: In-memory store for unverified reset requests

# --- EMAIL CONFIGURATION ---
MAIL_SERVER = 'smtp.gmail.com'
MAIL_PORT = 587
MAIL_USERNAME = 'facilitydamagereportingsystemm@gmail.com'  
MAIL_PASSWORD = 'cxbx ohca ifrm oyay'   
MAIL_SENDER = MAIL_USERNAME

# 🧠 Load DNN face detection model once (OpenCV SSD)
model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
prototxt_path = os.path.join(model_dir, "deploy.prototxt")
weights_path = os.path.join(model_dir, "res10_300x300_ssd_iter_140000.caffemodel")

face_net = None
try:
    face_net = cv2.dnn.readNetFromCaffe(prototxt_path, weights_path)
    print("✅ Face detection model loaded successfully.")
except Exception as e:
    print(f"⚠️ Failed to load face detection model: {e}")

def is_human_face_dnn(image_bytes):
    """Detect a real human face using OpenCV DNN model."""
    if not face_net:
        return False
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            return False
        (h, w) = image.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0,
                                     (300, 300), (104.0, 177.0, 123.0))
        face_net.setInput(blob)
        detections = face_net.forward()
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > 0.6:
                return True
        return False
    except Exception as e:
        print(f"Face detection error: {e}")
        return False

def send_otp_email(to_email, otp_code, purpose="Verification"):
    """Sends an OTP via SMTP."""
    try:
        msg = MIMEMultipart()
        msg['From'] = MAIL_SENDER
        msg['To'] = to_email
        msg['Subject'] = f"{purpose} OTP - Facility Reporting System"

        body = f"""
        <html>
          <body>
            <h2>{purpose} One-Time Password</h2>
            <p>Your OTP code is: <b style="font-size: 24px; color: #006A6A;">{otp_code}</b></p>
            <p>This code is valid for 5 minutes.</p>
            <p>If you did not request this, please ignore this email.</p>
          </body>
        </html>
        """
        msg.attach(MIMEText(body, 'html'))

        server = smtplib.SMTP(MAIL_SERVER, MAIL_PORT)
        server.starttls()
        server.login(MAIL_USERNAME, MAIL_PASSWORD)
        server.send_message(msg)
        server.quit()
        print(f"✅ OTP sent to {to_email}")
        return True
    except Exception as e:
        print(f"❌ Email Failed: {e}")
        return False

auth_bp = Blueprint('auth_bp', __name__)

# --- NEW: COURSE ROUTES ---

@auth_bp.route('/courses', methods=['GET'])
@cache.cached(timeout=86400, key_prefix='public_courses')
def get_courses_public():
    """Public endpoint for signup dropdown"""
    courses = Course.query.order_by(Course.abbreviation.asc()).all()
    return jsonify([{'id': c.id, 'abbreviation': c.abbreviation, 'full_name': c.full_name} for c in courses])

@auth_bp.route('/admin/courses', methods=['GET'])
@jwt_required()
def get_courses_admin():
    claims = get_jwt()
    if claims.get('role') != 'admin': return jsonify({'error': 'Admins only'}), 403
    courses = Course.query.order_by(Course.abbreviation.asc()).all()
    return jsonify([{'id': c.id, 'abbreviation': c.abbreviation, 'full_name': c.full_name} for c in courses])

@auth_bp.route('/admin/courses', methods=['POST'])
@jwt_required()
def add_course():
    claims = get_jwt()
    if claims.get('role') != 'admin': return jsonify({'error': 'Admins only'}), 403
    data = request.get_json() or {}
    abbr = data.get('abbreviation', '').strip().upper()
    full = data.get('full_name', '').strip()
    
    if not abbr or not full: return jsonify({'error': 'Both abbreviation and full name required'}), 400
    if Course.query.filter_by(abbreviation=abbr).first(): return jsonify({'error': 'Course abbreviation already exists'}), 409
    
    db.session.add(Course(abbreviation=abbr, full_name=full))
    db.session.commit()
    cache.delete('public_courses')
    return jsonify({'message': 'Course added'}), 201

@auth_bp.route('/admin/courses/<int:cid>', methods=['PUT'])
@jwt_required()
def update_course(cid):
    claims = get_jwt()
    if claims.get('role') != 'admin': return jsonify({'error': 'Admins only'}), 403
    course = Course.query.get_or_404(cid)
    data = request.get_json() or {}
    
    if 'abbreviation' in data: course.abbreviation = data['abbreviation'].strip().upper()
    if 'full_name' in data: course.full_name = data['full_name'].strip()
    
    db.session.commit()
    return jsonify({'message': 'Course updated'}), 200

@auth_bp.route('/admin/courses/<int:cid>', methods=['DELETE'])
@jwt_required()
def delete_course(cid):
    claims = get_jwt()
    if claims.get('role') != 'admin': return jsonify({'error': 'Admins only'}), 403
    course = Course.query.get_or_404(cid)
    db.session.delete(course)
    db.session.commit()
    cache.delete('public_courses')
    return jsonify({'message': 'Course deleted'}), 200

# --- EXISTING ROUTES (MODIFIED FOR OTP) ---

@auth_bp.route('/signup', methods=['POST'])
def signup():
    data = request.form
    email = data.get('email')
    idno = data.get('idno')

    if User.query.filter_by(email=email).first() or SignupRequest.query.filter_by(email=email).first():
        return jsonify({'error': 'Email already registered or pending.'}), 409
    if User.query.filter_by(idno=idno).first() or SignupRequest.query.filter_by(idno=idno).first():
        return jsonify({'error': 'ID Number already registered or pending.'}), 409

    photo_file = request.files.get('photo')
    photo_filename = None
    if photo_file:
        photo_bytes = photo_file.read()
        if not is_human_face_dnn(photo_bytes):
            return jsonify({'error': 'A clear human face is required for the profile photo.'}), 400
        
        photo_filename = secure_filename(photo_file.filename)
        img = Image.open(io.BytesIO(photo_bytes)).convert('RGB')
        img.thumbnail((150, 150))
        img.save(os.path.join(current_app.config['UPLOAD_FOLDER'], photo_filename), optimize=True, quality=85)

    otp_code = pyotp.random_base32()[:6]
    
    pending_signups[email] = {
        'first_name': data.get('first_name'),
        'last_name': data.get('last_name'),
        'email': email,
        'idno': idno,
        'course': data.get('course'),
        'password': generate_password_hash(data.get('password')),
        'photo': photo_filename,
        'otp': otp_code,
        'expires': datetime.utcnow() + timedelta(minutes=10)
    }

    try:
        msg = MIMEMultipart()
        msg['From'] = MAIL_SENDER
        msg['To'] = email
        msg['Subject'] = 'Verify your Registration'
        msg.attach(MIMEText(f'Your verification code is: {otp_code}', 'plain'))
        server = smtplib.SMTP(MAIL_SERVER, MAIL_PORT)
        server.starttls()
        server.login(MAIL_USERNAME, MAIL_PASSWORD)
        server.send_message(msg)
        server.quit()
        return jsonify({'message': 'OTP sent to email. Please verify.'}), 200
    except Exception as e:
        pending_signups.pop(email, None)
        return jsonify({'error': 'Failed to send OTP email.'}), 500

@auth_bp.route('/verify-signup', methods=['POST'])
def verify_signup():
    data = request.get_json()
    email = data.get('email')
    otp = data.get('otp')

    pending_user = pending_signups.get(email)
    
    if not pending_user:
        return jsonify({'error': 'No pending registration found or session expired.'}), 400
    if datetime.utcnow() > pending_user['expires']:
        pending_signups.pop(email, None)
        return jsonify({'error': 'OTP expired. Please register again.'}), 400
    if pending_user['otp'] != otp:
        return jsonify({'error': 'Invalid OTP.'}), 401

    new_request = SignupRequest(
        first_name=pending_user['first_name'],
        last_name=pending_user['last_name'],
        email=pending_user['email'],
        idno=pending_user['idno'],
        course=pending_user['course'],
        password=pending_user['password'],
        photo=pending_user['photo']
    )
    db.session.add(new_request)
    db.session.commit()
    
    pending_signups.pop(email, None)
    return jsonify({'message': 'Email verified. Registration submitted for admin approval.'}), 200

@auth_bp.route('/verify_signup_otp', methods=['POST'])
def verify_signup_otp():
    data = request.get_json() or {}
    req_id = data.get('req_id')
    otp_input = data.get('otp')

    sr = SignupRequest.query.get(req_id)
    if not sr:
        return jsonify({'error': 'Request not found'}), 404

    totp = pyotp.TOTP(sr.otp_secret, interval=300)
    if totp.verify(otp_input):
        sr.is_email_verified = True
        db.session.commit()
        return jsonify({'message': 'Email Verified! Request sent to Admin.'}), 200
    else:
        return jsonify({'error': 'Invalid or Expired OTP'}), 400


@auth_bp.route('/login', methods=['POST'])
def login():
    from backend.models import get_pht
    import requests as http_requests
    data = request.get_json() or {}
    idno = data.get('idno')
    password = data.get('password')
    turnstile_token = data.get('turnstile_token')
    
    if not (idno and password):
        return jsonify({'error': 'Missing credentials'}), 400

    turnstile_secret = current_app.config.get('TURNSTILE_SECRET', '0x4AAAAAACm7z_n7MxRD1qMrTODbOJxwIQk')
    if turnstile_secret:
        if not turnstile_token:
            return jsonify({'error': 'Verification required'}), 400
        try:
            verify_resp = http_requests.post(
                'https://challenges.cloudflare.com/turnstile/v0/siteverify',
                data={
                    'secret': turnstile_secret,
                    'response': turnstile_token
                },
                timeout=10
            )
            verify_data = verify_resp.json()
            if not verify_data.get('success'):
                return jsonify({'error': 'Verification failed. Please try again.'}), 403
        except Exception as e:
            return jsonify({'error': 'Verification service unavailable'}), 500

    user = User.query.filter_by(idno=idno).first()

    if not user:
        return jsonify({'error': 'Wrong Credentials'}), 401

    if user.locked_until and get_pht() < user.locked_until:
        remaining = int((user.locked_until - get_pht()).total_seconds() // 60)
        return jsonify({'error': f'Account locked. Try again in {remaining} minute(s).'}), 403

    if not check_password_hash(user.password, password):
        if user.failed_attempts is None: 
            user.failed_attempts = 0
        user.failed_attempts += 1

        if user.failed_attempts >= 5:
            user.locked_until = get_pht() + timedelta(minutes=5)
            user.failed_attempts = 0
            db.session.add(user)
            db.session.commit()
            return jsonify({'error': 'Too many failed attempts. Try again after 5 minutes.'}), 403

        db.session.add(user)
        db.session.commit()
        return jsonify({'error': f'Wrong Password: {5 - user.failed_attempts} attempts left before account is locked'}), 401

    user.failed_attempts = 0
    user.locked_until = None
    db.session.add(user)
    db.session.commit()

    if user.status != 'approved':
        return jsonify({'error': 'Account not approved yet'}), 403

    full_name = f"{user.last_name}, {user.first_name}" if hasattr(user, 'last_name') else getattr(user, 'name', 'Unknown')

    note_msg = None
    if user.last_edited_at and not user.edit_note_dismissed:
        if (get_pht() - user.last_edited_at).days < 3:
            note_msg = f"Your profile was edited by Admin {user.last_edited_by} on {user.last_edited_at.strftime('%b %d, %Y')}."

    token = create_access_token(
        identity=str(user.id),
        additional_claims={'role': user.role, 'name': full_name}
    )

    return jsonify({
        'message': 'Login successful',
        'token': token,
        'role': user.role,
        'name': full_name,
        'photo': user.photo,
        'edit_note': note_msg
    }), 200

@auth_bp.route('/reset_password', methods=['POST'])
def reset_password_request():
    data = request.get_json() or {}
    idno = data.get('idno')
    newPassword = data.get('newPassword')

    if not (idno and newPassword):
        return jsonify({'error': 'Missing fields'}), 400

    # PASSWORD STRENGTH CHECK
    if not re.match(r'^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)[A-Za-z\d]{8,12}$', newPassword or ''):
        return jsonify({'error': 'Password must be 8-12 characters long and include uppercase, lowercase, and numbers only.'}), 400

    user = User.query.filter_by(idno=idno).first()
    if not user:
        return jsonify({'error': 'Account not found. Reset request rejected.'}), 404

    # Generate OTP code (plain 6-digit string for easy comparison)
    otp_code = pyotp.random_base32()[:6]

    # Store in memory instead of database — only saved after OTP verification
    pending_resets[user.email] = {
        'last_name': user.last_name,
        'first_name': user.first_name,
        'email': user.email,
        'idno': idno,
        'new_password': generate_password_hash(newPassword),
        'otp': otp_code,
        'expires': datetime.utcnow() + timedelta(minutes=5)
    }

    send_otp_email(user.email, otp_code, "Password Reset")

    return jsonify({
        'message': 'OTP Sent',
        'require_otp': True,
        'req_id': user.email,  # Use email as the key for lookup
        'email': user.email
    }), 201

@auth_bp.route('/verify_reset_otp', methods=['POST'])
def verify_reset_otp():
    data = request.get_json() or {}
    req_id = data.get('req_id')  # This is now the email key
    otp_input = data.get('otp')

    pending = pending_resets.get(req_id)
    if not pending:
        return jsonify({'error': 'No pending reset request found or session expired.'}), 404

    # Check expiry
    if datetime.utcnow() > pending['expires']:
        pending_resets.pop(req_id, None)
        return jsonify({'error': 'OTP expired. Please submit a new reset request.'}), 400

    # Check OTP match
    if pending['otp'] != otp_input:
        return jsonify({'error': 'Invalid OTP'}), 400

    # OTP verified — NOW save to database for admin approval
    rr = ResetRequest(
        last_name=pending['last_name'],
        first_name=pending['first_name'],
        email=pending['email'],
        idno=pending['idno'],
        new_password=pending['new_password'],
        created_at=datetime.utcnow(),
        is_email_verified=True
    )
    db.session.add(rr)
    db.session.commit()

    # Clean up memory
    pending_resets.pop(req_id, None)

    return jsonify({'message': 'OTP Verified! Reset request sent to Admin for approval.'}), 200


@auth_bp.route('/admin/signup_requests', methods=['GET'])
@jwt_required()
def get_signup_requests():
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403
    
    reqs = SignupRequest.query.order_by(SignupRequest.created_at.desc()).all()
    
    return jsonify([
        {
            'id': r.id,
            'name': f"{r.last_name}, {r.first_name}",
            'first_name': r.first_name,
            'last_name': r.last_name,
            'email': r.email,
            'idno': r.idno,
            'cp': r.cp,
            'course': r.course,
            'photo': f"/uploads/{r.photo}" if r.photo else None,
            'created_at': r.created_at.isoformat()
        } for r in reqs
    ]), 200

@auth_bp.route('/admin/approve_signup/<int:req_id>', methods=['POST'])
@jwt_required()
def approve_signup(req_id):
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403
    req = SignupRequest.query.get_or_404(req_id)
    
    user = User(
        last_name=req.last_name,
        first_name=req.first_name,
        email=req.email,
        idno=req.idno,
        cp=req.cp,
        course=req.course,
        password=req.password,
        role='reporter',
        status='approved',
        photo=req.photo
    )
    db.session.add(user)
    db.session.delete(req)
    db.session.commit()
    return jsonify({'message': 'Signup approved and user created'}), 200
    
@auth_bp.route('/admin/reject_signup/<int:req_id>', methods=['POST'])
@jwt_required()
def reject_signup(req_id):
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403
    req = SignupRequest.query.get(req_id)
    if not req:
        return jsonify({'error': 'Signup request not found'}), 404
    
    if req.photo:
        try:
            os.remove(os.path.join(current_app.config['UPLOAD_FOLDER'], req.photo))
        except: pass

    db.session.delete(req)
    db.session.commit()
    return jsonify({'message': 'Signup request rejected and removed'}), 200

@auth_bp.route('/admin/reset_requests', methods=['GET'])
@jwt_required()
def get_reset_requests():
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403
    
    reqs = ResetRequest.query.order_by(ResetRequest.created_at.desc()).all()
    
    return jsonify([
        {
            'id': r.id,
            'name': f"{r.last_name}, {r.first_name}",
            'email': r.email,
            'idno': r.idno,
            'created_at': r.created_at.isoformat()
        } for r in reqs
    ]), 200

@auth_bp.route('/admin/reject_reset/<int:req_id>', methods=['POST'])
@jwt_required()
def reject_reset(req_id):
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403
    req = ResetRequest.query.get(req_id)
    if not req:
        return jsonify({'error': 'Reset request not found'}), 404
    db.session.delete(req)
    db.session.commit()
    return jsonify({'message': 'Password reset request rejected'}), 200

@auth_bp.route('/admin/approve_reset/<int:req_id>', methods=['POST'])
@jwt_required()
def approve_reset(req_id):
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403
    req = ResetRequest.query.get_or_404(req_id)
    user = User.query.filter_by(idno=req.idno).first()
    if not user:
        return jsonify({'error': 'User not found'}), 404
    user.password = req.new_password
    db.session.delete(req)
    db.session.commit()
    return jsonify({'message': 'Password reset approved'}), 200

@auth_bp.route('/admin/users', methods=['GET'])
@jwt_required()
def list_users():
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403

    users = User.query.order_by(User.last_name.asc()).all()
    return jsonify([
        {
            'id': u.id,
            'last_name': u.last_name,
            'first_name': u.first_name,
            'email': u.email,
            'idno': u.idno,
            'cp': u.cp,
            'course': u.course,
            'role': u.role,
            'status': u.status,
            'photo': f"/uploads/{u.photo}" if u.photo else None
        } for u in users
    ]), 200

@auth_bp.route('/admin/users/<int:user_id>', methods=['GET'])
@jwt_required()
def get_user_detail(user_id):
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403

    u = User.query.get_or_404(user_id)
    return jsonify({
        'id': u.id,
        'last_name': u.last_name,
        'first_name': u.first_name,
        'email': u.email,
        'idno': u.idno,
        'cp': u.cp,
        'course': u.course,
        'role': u.role,
        'status': u.status,
        'photo': f"/uploads/{u.photo}" if u.photo else None
    }), 200

@auth_bp.route('/admin/users/<int:user_id>', methods=['PUT'])
@jwt_required()
def update_user(user_id):
    from backend.models import get_pht
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403

    data = request.get_json() or {}
    user = User.query.get_or_404(user_id)

    for field in ['last_name', 'first_name', 'email', 'idno', 'cp', 'course', 'role', 'status']:
        if field in data:
            setattr(user, field, data[field])

    user.last_edited_by = claims.get('name')
    user.last_edited_at = get_pht()
    user.edit_note_dismissed = False

    db.session.commit()
    return jsonify({'message': 'User updated successfully'}), 200

# Add new dismiss note route
@auth_bp.route('/users/dismiss_note', methods=['POST'])
@jwt_required()
def dismiss_note():
    user_id = get_jwt_identity()
    user = User.query.get(user_id)
    if user:
        user.edit_note_dismissed = True
        db.session.commit()
    return jsonify({'message': 'Dismissed'}), 200

@auth_bp.route('/admin/users/<int:user_id>', methods=['DELETE'])
@jwt_required()
def delete_user(user_id):
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403

    user = User.query.get_or_404(user_id)

    try:
        admin = User.query.filter_by(role='admin').first()
        original_name = f"{user.last_name}, {user.first_name}"

        active_reports = Report.query.filter_by(user_id=user.id).all()
        for r in active_reports:
            r.user_id = admin.id
            r.description = f"[Originally reported by {original_name}] - {r.description}"

        archived_reports = ArchivedReport.query.filter_by(user_id=user.id).all()
        for ar in archived_reports:
            ar.user_id = admin.id
            ar.description = f"[Originally reported by {original_name}] - {ar.description}"

        if user.photo:
            photo_path = os.path.join(current_app.config['UPLOAD_FOLDER'], user.photo)
            if os.path.exists(photo_path):
                os.remove(photo_path)

        db.session.delete(user)
        db.session.commit()
        
        cache.delete('ai_dashboard')
        
        return jsonify({'message': 'User deleted. Reports were preserved and reassigned.'}), 200

    except Exception as e:
        db.session.rollback()
        print(f"❌ Delete user failed: {e}")
        return jsonify({'error': 'Failed to delete user'}), 500

@auth_bp.route('/admin/rooms', methods=['GET'])
@jwt_required()
def get_rooms():
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403
    rooms = Room.query.order_by(Room.name.asc()).all()
    return jsonify([{'id': r.id, 'name': r.name} for r in rooms]), 200

@auth_bp.route('/admin/rooms', methods=['POST'])
@jwt_required()
def add_room():
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403
    data = request.get_json() or {}
    name = data.get('name', '').strip()
    if not name:
        return jsonify({'error': 'Room name is required'}), 400
    if Room.query.filter_by(name=name).first():
        return jsonify({'error': 'Room already exists'}), 409
    room = Room(name=name)
    db.session.add(room)
    db.session.commit()
    cache.delete('public_rooms')
    return jsonify({'message': 'Room added successfully'}), 201

@auth_bp.route('/admin/rooms/<int:room_id>', methods=['PUT'])
@jwt_required()
def update_room(room_id):
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403
    
    room = Room.query.get_or_404(room_id)
    data = request.get_json() or {}
    name = data.get('name', '').strip()
    
    if not name:
        return jsonify({'error': 'Room name cannot be empty'}), 400
        
    existing = Room.query.filter(Room.name == name, Room.id != room_id).first()
    if existing:
        return jsonify({'error': 'Room name already exists'}), 409
        
    room.name = name
    db.session.commit()
    cache.delete('public_rooms')
    return jsonify({'message': 'Room updated successfully'}), 200

@auth_bp.route('/admin/rooms/<int:room_id>', methods=['DELETE'])
@jwt_required()
def delete_room(room_id):
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403
    room = Room.query.get_or_404(room_id)
    db.session.delete(room)
    db.session.commit()
    cache.delete('public_rooms')
    return jsonify({'message': 'Room deleted successfully'}), 200

@auth_bp.route('/rooms', methods=['GET'])
@jwt_required(optional=True)
@cache.cached(timeout=86400, key_prefix='public_rooms')
def get_rooms_public():
    rooms = Room.query.all()
    return jsonify([{'id': r.id, 'name': r.name} for r in rooms])

@auth_bp.route('/admin/notifications', methods=['GET'])
@jwt_required()
def get_notifications():
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403
    pending_count = Report.query.filter_by(status='Pending').count()
    return jsonify({'pending': pending_count}), 200

import threading
import time

_reset_thread_started = False

def reset_failed_attempts_job(app):
    with app.app_context():
        while True:
            time.sleep(300) # Wait 5 minutes
            try:
                User.query.update({"failed_attempts": 0, "locked_until": None})
                db.session.commit()
                print("✅ Auto-reset failed attempts (5 min interval).")
            except Exception as e:
                db.session.rollback()
                print(f"Error in auto-reset: {e}")

@auth_bp.record_once
def on_load(state):
    global _reset_thread_started
    if not _reset_thread_started:
        app = state.app
        # 1. Reset instantly on restart
        def init_reset():
            with app.app_context():
                try:
                    User.query.update({"failed_attempts": 0, "locked_until": None})
                    db.session.commit()
                    print("✅ Reset failed attempts on startup.")
                except Exception as e:
                    db.session.rollback()
                    print(f"Startup reset error: {e}")
        init_reset()
        
        # 2. Start background thread for the 5-minute interval
        t = threading.Thread(target=reset_failed_attempts_job, args=(app,), daemon=True)
        t.start()
        _reset_thread_started = True