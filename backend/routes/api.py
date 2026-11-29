import numpy as np
import json
import zipfile
import google.generativeai as genai
import io
import re
from backend.extensions import cache
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.cluster import KMeans
from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity, get_jwt
from backend.models import db, Report, User, Room, Course, SignupRequest, ResetRequest, ArchivedReport
from datetime import datetime, timedelta
import os
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm, inch
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import letter, landscape, portrait
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image as RLImage
from flask import send_file 
from flask_jwt_extended import decode_token
from io import BytesIO 
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from dotenv import load_dotenv

load_dotenv()  

api_key = os.environ.get("GOOGLE_AI_API_KEY")
if not api_key:
    raise RuntimeError("GOOGLE_AI_API_KEY environment variable is not set")

genai.configure(api_key=api_key)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
api_bp = Blueprint('api_bp', __name__)

@api_bp.route('/reports', methods=['GET'])
@jwt_required()
def list_reports():
    from backend.models import get_pht
    claims = get_jwt()
    user_id = get_jwt_identity()

    five_days_ago = get_pht() - timedelta(days=5)
    old_repaired = Report.query.filter(
        Report.status == 'Repaired',
        Report.repaired_at.isnot(None),
        Report.repaired_at <= five_days_ago
    ).all()

    for r in old_repaired:
        archived = ArchivedReport(
            location=r.location,
            description=r.description,
            user_id=r.user_id,
            created_at=r.created_at,
            repaired_at=r.repaired_at
        )
        db.session.add(archived)
        db.session.delete(r)

    if old_repaired:
        db.session.commit()

    if claims.get('role') == 'admin':
        reports = Report.query.all()
    else:
        reports = Report.query.filter_by(user_id=user_id).all()

    return jsonify([{
        'id': r.id,
        'location': r.location,
        'description': r.description,
        'status': r.status,
        'created_at': r.created_at.isoformat(),
        'transaction_no': r.transaction_no,
        'repaired_at': r.repaired_at.isoformat() if r.repaired_at else None,
        'repaired_by': r.repaired_by,
        'reporter': f"{r.user.first_name} {r.user.last_name}" if r.user else "Unknown",
        'category': classify_report(r.description)
    } for r in reports]), 200

@api_bp.route('/admin/archived_reports', methods=['GET'])
@jwt_required()
def get_archived_reports():
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403
    archived = ArchivedReport.query.all()
    
    res = []
    for a in archived:
        u = User.query.get(a.user_id) if a.user_id else None
        reporter_name = f"{u.first_name} {u.last_name}" if u else "Unknown"
        res.append({
            'id': a.id,
            'location': a.location,
            'description': a.description,
            'reporter': reporter_name,
            'created_at': a.created_at.isoformat(),
            'repaired_at': a.repaired_at.isoformat() if a.repaired_at else None
        })
    return jsonify(res), 200

@api_bp.route('/reports', methods=['POST'])
@jwt_required()
def create_report():
    data = request.get_json() or {}
    if not (data.get('location') and data.get('desc')):
        return jsonify({'error': 'Missing fields'}), 400

    user_id = get_jwt_identity()

    new_report = Report(
        location=data['location'],
        description=data['desc'],
        user_id=user_id,
        status='Pending'
    )
    db.session.add(new_report)
    db.session.commit()

    date = datetime.now().strftime("%Y%m%d")
    new_report.transaction_no = f"TR-{date}-{str(new_report.id).zfill(4)}"
    db.session.commit()
    cache.delete('ai_dashboard')
    return jsonify({'message': 'Report created', 'id': new_report.id}), 201

@api_bp.route('/reports/<int:rid>', methods=['PUT'])
@jwt_required()
def update_report(rid):
    from backend.models import get_pht
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error':'Admins only'}), 403
    data = request.get_json() or {}
    r = Report.query.get_or_404(rid)
    if 'status' in data:
        r.status = data['status']
        if data['status'] in ['Repaired', 'In Progress']:
            r.repaired_at = get_pht()
            r.repaired_by = claims.get('name')
        else:
            r.repaired_at = None
            r.repaired_by = None
    db.session.commit()
    cache.delete('ai_dashboard')
    return jsonify({'message':'Updated'}), 200

@api_bp.route('/reports/<int:rid>/edit', methods=['PUT'])
@jwt_required()
def edit_report_by_owner(rid):
    user_id = int(get_jwt_identity())
    r = Report.query.get_or_404(rid)

    if r.user_id != user_id:
        return jsonify({'error': 'Unauthorized'}), 403
    if r.status != 'Pending':
        return jsonify({'error': 'Cannot edit processed reports'}), 403

    data = request.get_json() or {}
    if 'location' in data:
        r.location = data['location']
    if 'description' in data:
        r.description = data['description']

    db.session.commit()
    cache.delete('ai_dashboard')
    return jsonify({'message': 'Report updated successfully'}), 200

@api_bp.route('/reports/analyze_image', methods=['POST'])
@jwt_required()
def analyze_report_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
        
    file = request.files['image']

    try:
        img = Image.open(file.stream).convert('RGB')
        
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        prompt = """
        You are a inspector reporting a report. 
        Analyze this image and provide a concise, technical description of the damage or issue shown. 
        Focus on the object, the type of damage (broken, leaking, burnt, etc.), and potential cause if visible.
        Do not say "The image shows...". Just describe the issue directly like a person on the scene of the problem.
        Be very straight forward and get straight to the point like someone quickly telling something
        Example: "Cracked monitor screen." or "Leaking water pipe under the sink." or "The laptop displays blue death" or "The Monitor turned all white"
        """
        
        response = model.generate_content([prompt, img])
        description = response.text.strip()
        
        return jsonify({'description': description}), 200

    except Exception as e:
        print(f"Image Analysis Error: {e}")
        return jsonify({'error': f"AI Error: {str(e)}"}), 500

@api_bp.route('/reports/<int:rid>', methods=['DELETE'])
@jwt_required()
def delete_report(rid):
    claims = get_jwt()
    user_id = int(get_jwt_identity())
    r = Report.query.get_or_404(rid)

    is_admin = claims.get('role') == 'admin'
    is_owner = r.user_id == user_id

    if is_admin:
        pass
    elif is_owner:
        if r.status != 'Pending':
             return jsonify({'error': 'Cannot delete processed reports'}), 403
    else:
        return jsonify({'error':'Unauthorized'}), 403

    db.session.delete(r)
    db.session.commit()
    cache.delete('ai_dashboard')
    return jsonify({'message':'Deleted'}), 200

@api_bp.route('/reports/mine', methods=['GET'])
@jwt_required()
def list_my_reports():
    user_id = get_jwt_identity()
    reports = Report.query.filter_by(user_id=user_id).order_by(Report.created_at.desc()).all()
    return jsonify([
        {
            'id': r.id,
            'transaction_no': r.transaction_no,
            'location': r.location,
            'description': r.description,
            'status': r.status,
            'created_at': r.created_at.isoformat(),
            'repaired_at': r.repaired_at.isoformat() if r.repaired_at else None,
            'repaired_by': r.repaired_by,
            'category': classify_report(r.description)
        }
        for r in reports
    ]), 200

# --- PDF Export ---

@api_bp.route('/reports/export_pdf', methods=['POST'])
@jwt_required()
def export_reports_pdf():
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({"error": "Admins only"}), 403

    printer_name = claims.get('name', 'Authorized Admin')

    data = request.get_json() or {}
    report_ids = data.get('ids', [])
    if not report_ids:
        return jsonify({"error": "No reports selected"}), 400

    reports_db = Report.query.filter(Report.id.in_(report_ids)).all()
    reports_map = {r.id: r for r in reports_db}
    ordered_reports = []
    for rid in report_ids:
        if rid in reports_map:
            ordered_reports.append(reports_map[rid])

    buffer = BytesIO()
    
    def add_header_footer(canvas, doc):
        canvas.saveState()
        
        canvas.setFillColor(colors.HexColor('#006A6A'))
        canvas.rect(0, 10.5*inch, 8.5*inch, 0.5*inch, fill=1, stroke=0)
        
        logo_path = os.path.join(current_app.config['UPLOAD_FOLDER'], "isulogo.png")
        if os.path.exists(logo_path):
            canvas.drawImage(logo_path, 40, 10.3*inch, width=40, height=40, mask='auto')

        canvas.setFont("Helvetica-Bold", 16)
        canvas.setFillColor(colors.white)
        canvas.drawString(90, 10.65*inch, "Computer Laboratory Facility Report")
        
        canvas.setStrokeColor(colors.lightgrey)
        canvas.line(40, 50, 570, 50)
        
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.gray)
        
        canvas.drawString(40, 38, "Generated by Facility Reporting System")
        canvas.drawString(40, 26, f"Printed by: {printer_name}")
        
        page_num = canvas.getPageNumber()
        canvas.drawRightString(570, 35, f"Page {page_num}")
        
        canvas.restoreState()

    doc = SimpleDocTemplate(
        buffer, 
        pagesize=portrait(letter),
        rightMargin=40, leftMargin=40, 
        topMargin=80, bottomMargin=60
    )
    
    elements = []
    styles = getSampleStyleSheet()

    date_str = datetime.now().strftime("%B %d, %Y")
    time_str = datetime.now().strftime("%I:%M %p")
    
    meta_style = ParagraphStyle('Meta', parent=styles['Normal'], fontSize=9, textColor=colors.gray)
    
    meta_data = [
        [Paragraph(f"<b>Date:</b> {date_str}", meta_style), 
         Paragraph(f"<b>Time:</b> {time_str}", meta_style),
         Paragraph(f"<b>Total Records:</b> {len(ordered_reports)}", meta_style)]
    ]
    
    meta_table = Table(meta_data, colWidths=[200, 150, 150])
    meta_table.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 15),
    ]))
    elements.append(meta_table)

    headers = ["ID", "Reporter", "Location", "Description", "Status"]
    h_style = ParagraphStyle('H', parent=styles['Normal'], fontSize=9, textColor=colors.white, alignment=1)
    
    data = [[Paragraph(f"<b>{h}</b>", h_style) for h in headers]]
    b_style = ParagraphStyle('B', parent=styles['Normal'], fontSize=9, leading=11)
    
    for r in ordered_reports:
        u = User.query.get(r.user_id)
        reporter = f"{u.last_name}, {u.first_name}" if u else "Unknown"
        
        if r.status == 'Pending': status_col = "#EA9C10"
        elif r.status == 'Repaired': status_col = "#006D31"
        else: status_col = "#006A6A"
        
        status_cell = Paragraph(f"<b><font color='{status_col}'>{r.status}</font></b>", b_style)
        
        data.append([
            Paragraph(r.transaction_no.split('-')[-1], b_style),
            Paragraph(reporter, b_style),
            Paragraph(r.location, b_style),
            Paragraph(r.description, b_style),
            status_cell
        ])

    t = Table(data, colWidths=[40, 110, 80, 240, 70])
    
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#2c3e50')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('ALIGN', (0,0), (-1,0), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('PADDING', (0,0), (-1,-1), 8),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F8F9F9')]),
        ('LINEBELOW', (0,0), (-1,0), 2, colors.HexColor('#006A6A')),
        ('LINEBELOW', (0,1), (-1,-1), 0.5, colors.HexColor('#e5e7e9')),
    ]))
    
    elements.append(t)

    doc.build(elements, onFirstPage=add_header_footer, onLaterPages=add_header_footer)
    buffer.seek(0)
    
    return send_file(
        buffer, 
        as_attachment=True, 
        download_name=f"Report_{datetime.now().strftime('%Y-%m-%d')}.pdf", 
        mimetype='application/pdf'
    )

@api_bp.route('/reports/download_pdf', methods=['GET'])
def download_reports_pdf():
    token = request.args.get("token", None)
    if not token:
        return jsonify({"error": "Authorization token required"}), 401

    try:
        decode_token(token)
    except Exception:
        return jsonify({"error": "Invalid token"}), 401

    file_path = os.path.join(BASE_DIR, "..", "generated_reports.pdf")
    if not os.path.exists(file_path):
        return jsonify({"error": "File not found"}), 404

    return send_file(file_path, as_attachment=True)

# ==========================================
#  BACKUP & RECOVERY SYSTEM
# ==========================================

@api_bp.route('/admin/backup', methods=['GET'])
@jwt_required()
def backup_system():
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403

    try:
        data = {
            'rooms': [{'id': r.id, 'name': r.name} for r in Room.query.all()],
            'courses': [{'id': c.id, 'abbreviation': c.abbreviation, 'full_name': c.full_name} for c in Course.query.all()],
            'users': [{
                'id': u.id, 'last_name': u.last_name, 'first_name': u.first_name, 
                'email': u.email, 'idno': u.idno, 'cp': u.cp, 'course': u.course, 
                'password': u.password, 'role': u.role, 'status': u.status, 
                'photo': u.photo
            } for u in User.query.all()],
            'reports': [{
                'id': r.id, 'location': r.location, 'description': r.description,
                'status': r.status, 'created_at': r.created_at.isoformat(),
                'user_id': r.user_id, 'transaction_no': r.transaction_no,
                'repaired_at': r.repaired_at.isoformat() if r.repaired_at else None
            } for r in Report.query.all()],
            'signup_requests': [{
                'id': s.id, 'last_name': s.last_name, 'first_name': s.first_name,
                'email': s.email, 'idno': s.idno, 'course': s.course, 'photo': s.photo
            } for s in SignupRequest.query.all()],
            'archived_reports': [{
                'id': a.id, 'location': a.location, 'description': a.description,
                'user_id': a.user_id, 'created_at': a.created_at.isoformat(),
                'repaired_at': a.repaired_at.isoformat() if a.repaired_at else None
            } for a in ArchivedReport.query.all()]
        }

        memory_file = io.BytesIO()
        with zipfile.ZipFile(memory_file, 'w', zipfile.ZIP_DEFLATED) as zf:
            zf.writestr('database.json', json.dumps(data, indent=4))
            
            upload_folder = current_app.config['UPLOAD_FOLDER']
            if os.path.exists(upload_folder):
                for root, dirs, files in os.walk(upload_folder):
                    for file in files:
                        file_path = os.path.join(root, file)
                        arcname = os.path.join('uploads', file)
                        zf.write(file_path, arcname)

        memory_file.seek(0)
        
        filename = f"System_Backup_{datetime.now().strftime('%Y-%m-%d_%H%M')}.zip"
        return send_file(
            memory_file,
            download_name=filename,
            as_attachment=True,
            mimetype='application/zip'
        )

    except Exception as e:
        print(f"Backup Error: {e}")
        return jsonify({'error': str(e)}), 500

@api_bp.route('/admin/recover', methods=['POST'])
@jwt_required()
def recover_system():
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        ArchivedReport.query.delete()
        Report.query.delete()
        SignupRequest.query.delete()
        ResetRequest.query.delete()
        User.query.delete()
        Room.query.delete()
        Course.query.delete()
        db.session.commit()

        with zipfile.ZipFile(file, 'r') as zf:
            upload_folder = current_app.config['UPLOAD_FOLDER']
            for member in zf.infolist():
                if member.filename.startswith('uploads/'):
                    filename = os.path.basename(member.filename)
                    if filename:
                        source = zf.open(member)
                        target = open(os.path.join(upload_folder, filename), "wb")
                        with source, target:
                            target.write(source.read())

            if 'database.json' in zf.namelist():
                data = json.loads(zf.read('database.json'))
                
                for r in data.get('rooms', []):
                    db.session.add(Room(id=r['id'], name=r['name']))
                
                for c in data.get('courses', []):
                    db.session.add(Course(id=c['id'], abbreviation=c['abbreviation'], full_name=c['full_name']))
                
                db.session.commit()

                for u in data.get('users', []):
                    new_user = User(
                        id=u['id'], last_name=u['last_name'], first_name=u['first_name'],
                        email=u['email'], idno=u['idno'], cp=u['cp'], course=u['course'],
                        password=u['password'], role=u['role'], status=u['status'], photo=u['photo']
                    )
                    db.session.add(new_user)
                
                db.session.commit()

                for a in data.get('archived_reports', []):
                    new_archived = ArchivedReport(
                        id=a['id'], location=a['location'], description=a['description'],
                        user_id=a['user_id'],
                        created_at=datetime.fromisoformat(a['created_at']),
                        repaired_at=datetime.fromisoformat(a['repaired_at']) if a.get('repaired_at') else None
                    )
                    db.session.add(new_archived)

                for rep in data.get('reports', []):
                    new_rep = Report(
                        id=rep['id'], location=rep['location'], description=rep['description'],
                        status=rep['status'], user_id=rep['user_id'], transaction_no=rep['transaction_no'],
                        created_at=datetime.fromisoformat(rep['created_at']),
                        repaired_at=datetime.fromisoformat(rep['repaired_at']) if rep.get('repaired_at') else None
                    )
                    db.session.add(new_rep)

                for s in data.get('signup_requests', []):
                    db.session.add(SignupRequest(
                        id=s['id'], last_name=s['last_name'], first_name=s['first_name'],
                        email=s['email'], idno=s['idno'], course=s['course'], photo=s['photo']
                    ))

                db.session.commit()

        return jsonify({'message': 'System recovered successfully!'}), 200

    except Exception as e:
        db.session.rollback()
        print(f"Recovery Error: {e}")
        return jsonify({'error': f"Recovery failed: {str(e)}"}), 500

# ==========================================
#  AI & ANALYTICS EXTENSION
#  IMPROVED: Hybrid Keyword + ML Classifier
# ==========================================

# ==========================================================
#  STEP 1: KEYWORD DICTIONARIES
#  These are "anchor words" — nouns/objects that ONLY belong
#  to one category. Generic verbs like "broken" are excluded.
# ==========================================================

CATEGORY_KEYWORDS = {
    'IT/Computer': {
        # Hardware nouns
        'monitor', 'cpu', 'keyboard', 'mouse', 'laptop', 'pc', 'computer',
        'printer', 'scanner', 'webcam', 'projector', 'hdmi', 'vga', 'usb',
        'headset', 'speaker', 'microphone', 'ram', 'hard drive', 'ssd',
        'motherboard', 'gpu', 'graphics card', 'ethernet', 'router', 'hub',
        'server', 'desktop', 'screen', 'display', 'touchpad', 'trackpad',
        # Software / network
        'wifi', 'internet', 'network', 'software', 'windows', 'linux',
        'virus', 'malware', 'bsod', 'blue screen', 'boot', 'bios',
        'driver', 'browser', 'login', 'password', 'os', 'operating system',
        'lan', 'ip address', 'lag', 'ping', 'bandwidth', 'firewall',
    },
    'Electrical': {
        # Fixtures and components
        'light', 'bulb', 'lamp', 'fluorescent', 'led', 'tube light',
        'outlet', 'socket', 'switch', 'breaker', 'circuit', 'fuse',
        'wire', 'wiring', 'cable', 'extension', 'extension cord',
        'generator', 'voltage', 'transformer', 'panel', 'electrical panel',
        'aircon', 'air conditioner', 'ac', 'air conditioning',
        'fan', 'ceiling fan', 'exhaust', 'exhaust fan', 'ventilation',
        'electric', 'electricity', 'power supply', 'ups',
        'flicker', 'flickering', 'dim', 'brownout', 'blackout',
    },
    'Furniture': {
        # Objects
        'chair', 'table', 'desk', 'bench', 'stool', 'cabinet',
        'drawer', 'cupboard', 'shelf', 'shelving', 'rack', 'locker',
        'whiteboard', 'chalkboard', 'corkboard', 'bulletin board',
        'curtain', 'blind', 'cushion', 'armrest', 'backrest',
        'podium', 'lectern', 'partition', 'divider',
        'upholstery', 'foam', 'seat', 'swivel',
        'hinge', 'knob', 'handle', 'caster', 'wheel',
    },
    'Plumbing': {
        # Fixtures
        'faucet', 'pipe', 'sink', 'basin', 'toilet', 'urinal', 'bidet',
        'shower', 'drain', 'drainage', 'sewer', 'sewage', 'septic',
        'water', 'valve', 'pump', 'sprinkler', 'hose', 'plumbing',
        'lavatory', 'restroom', 'bathroom', 'cr', 'comfort room',
        'leak', 'leaking', 'drip', 'dripping', 'clog', 'clogged',
        'flood', 'flooding', 'overflow', 'overflowing', 'puddle',
        'moisture', 'damp', 'wet floor',
    },
    'Infrastructure': {
        # Structure
        'floor', 'tile', 'flooring', 'ceiling', 'roof', 'roofing',
        'wall', 'paint', 'plaster', 'cement', 'concrete', 'pillar',
        'window', 'window pane', 'glass pane', 'windowsill',
        'door', 'doorframe', 'door frame', 'gate', 'entrance',
        'stair', 'staircase', 'handrail', 'railing', 'ramp',
        'hallway', 'corridor', 'pathway', 'parking', 'gutter',
        'crack', 'cracked', 'hole', 'chipped', 'peeling',
        'termite', 'pest', 'mold', 'mould', 'rust', 'rusted',
        'graffiti', 'vandalism', 'debris',
    },
}

# Words that should NOT influence any category decision.
# These appear in reports for ALL types of issues.
NEUTRAL_WORDS = {
    'broken', 'damage', 'damaged', 'not working', 'defective', 'busted',
    'destroyed', 'malfunctioning', 'malfunction', 'issue', 'problem',
    'need', 'needs', 'repair', 'fix', 'replace', 'replacement',
    'please', 'urgent', 'asap', 'help', 'check', 'report',
    'room', 'comlab', 'lab', 'laboratory', 'building', 'campus',
    'old', 'new', 'still', 'already', 'since', 'yesterday', 'today',
    'morning', 'afternoon', 'week', 'month', 'unit', 'item', 'piece',
    'left', 'right', 'side', 'top', 'bottom', 'front', 'back', 'near',
    'fire', 'smoke', 'smell', 'hot', 'burn', 'burning', 'spark', 'sparks',
    'explode', 'exploded', 'explosion', 'overheat', 'overheating',
    'wobble', 'wobbling', 'loose', 'missing', 'gone', 'fell', 'falling',
    'noise', 'noisy', 'loud', 'strange', 'weird',
}


def _keyword_classify(text):
    """
    Phase 1: Rule-based keyword matching.
    Returns (category, confidence_score) or (None, 0) if no strong match.
    
    Strategy:
    1. Tokenize the input text.
    2. Remove neutral words.
    3. Count how many UNIQUE category keywords hit for each category.
    4. If one category has significantly more hits, return it.
    5. Also check for multi-word phrases (e.g. "blue screen", "air conditioner").
    """
    text_lower = text.lower()
    
    # Remove punctuation for cleaner matching
    cleaned = re.sub(r'[^\w\s]', ' ', text_lower)
    words = set(cleaned.split())
    
    # Remove neutral words from consideration
    meaningful_words = words - NEUTRAL_WORDS
    
    scores = {}
    
    for category, keywords in CATEGORY_KEYWORDS.items():
        score = 0
        
        for kw in keywords:
            if ' ' in kw:
                # Multi-word phrase: check in original text
                if kw in text_lower:
                    score += 2  # Phrases are worth more (more specific)
            else:
                # Single word: check in filtered word set
                if kw in meaningful_words:
                    score += 1
        
        if score > 0:
            scores[category] = score
    
    if not scores:
        return None, 0.0
    
    # Sort by score descending
    sorted_cats = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    best_cat, best_score = sorted_cats[0]
    
    # Confidence: how dominant is the top category?
    total_score = sum(scores.values())
    confidence = best_score / total_score if total_score > 0 else 0
    
    # Only trust keyword result if:
    # - At least 2 keyword hits, OR
    # - 1 hit but it's the ONLY category that matched
    if best_score >= 2 or (best_score == 1 and len(scores) == 1):
        return best_cat, confidence
    
    # Ambiguous — let ML decide
    return None, 0.0


# ==========================================================
#  STEP 2: ML MODEL (Fallback)
#  Only used when keywords are ambiguous or absent.
#  Training data uses ONLY category-specific nouns.
#  NO shared verbs like "broken", "exploded", "leaking".
# ==========================================================

_nlp_model_cache = None

def get_nlp_model():
    """
    Creates a TF-IDF + Naive Bayes classifier.
    Training data is designed so each sample contains ONLY
    words unique to that category. No cross-contamination.
    """
    global _nlp_model_cache
    if _nlp_model_cache is not None:
        return _nlp_model_cache
    
    training_data = [
        # IT/Computer — hardware & software nouns only
        ('monitor screen display lcd desktop computer pc', 'IT/Computer'),
        ('keyboard mouse trackpad touchpad usb port', 'IT/Computer'),
        ('cpu processor motherboard ram hard drive ssd gpu graphics card', 'IT/Computer'),
        ('printer scanner webcam projector hdmi vga cable', 'IT/Computer'),
        ('internet wifi network connection ethernet lan router signal', 'IT/Computer'),
        ('software windows operating system boot bios driver update', 'IT/Computer'),
        ('virus malware blue screen crash freeze glitch error', 'IT/Computer'),
        ('laptop battery charger adapter headset speaker microphone', 'IT/Computer'),
        ('server login password account browser website loading slow', 'IT/Computer'),
        ('ip address ping bandwidth firewall proxy dns', 'IT/Computer'),
        
        # Electrical — fixtures & power nouns only
        ('light bulb lamp fluorescent led tube ceiling light', 'Electrical'),
        ('outlet socket switch breaker fuse circuit panel', 'Electrical'),
        ('wire wiring cable extension cord power strip', 'Electrical'),
        ('aircon air conditioner ac cooling unit thermostat', 'Electrical'),
        ('fan ceiling fan exhaust fan ventilation blower', 'Electrical'),
        ('generator transformer voltage regulator ups power supply', 'Electrical'),
        ('electricity power brownout blackout outage no power', 'Electrical'),
        ('electric shock tripped breaker short circuit overload', 'Electrical'),
        ('dimming flickering buzzing humming electrical sound', 'Electrical'),
        ('battery backup inverter solar panel watt ampere', 'Electrical'),
        
        # Furniture — object nouns only
        ('chair table desk bench stool seat', 'Furniture'),
        ('cabinet drawer cupboard shelf shelving rack locker', 'Furniture'),
        ('whiteboard chalkboard corkboard bulletin board marker tray', 'Furniture'),
        ('curtain blind window shade partition divider', 'Furniture'),
        ('cushion foam armrest backrest headrest upholstery', 'Furniture'),
        ('podium lectern stand display case trophy case', 'Furniture'),
        ('hinge knob handle lock latch caster wheel', 'Furniture'),
        ('swivel chair office chair plastic chair arm chair', 'Furniture'),
        ('computer table study table folding table round table', 'Furniture'),
        ('bookshelf magazine rack coat hanger umbrella stand', 'Furniture'),
        
        # Plumbing — water system nouns only
        ('faucet pipe sink basin tap water supply', 'Plumbing'),
        ('toilet urinal bidet flush tank bowl', 'Plumbing'),
        ('drain drainage sewer sewage septic tank', 'Plumbing'),
        ('shower sprinkler hose valve pump pressure', 'Plumbing'),
        ('bathroom restroom comfort room cr lavatory', 'Plumbing'),
        ('water heater boiler geyser hot water cold water', 'Plumbing'),
        ('water tank cistern reservoir overhead tank', 'Plumbing'),
        ('plumber plumbing fitting connector joint elbow', 'Plumbing'),
        ('puddle water damage water stain wet ceiling', 'Plumbing'),
        ('gutter downspout roof drain storm drain catch basin', 'Plumbing'),
        
        # Infrastructure — building structure nouns only
        ('floor tile flooring carpet vinyl laminate', 'Infrastructure'),
        ('ceiling roof roofing attic overhead panel', 'Infrastructure'),
        ('wall paint plaster cement concrete drywall', 'Infrastructure'),
        ('window glass pane windowsill frame glazing', 'Infrastructure'),
        ('door doorframe gate entrance exit lock bolt', 'Infrastructure'),
        ('stair staircase step handrail railing ramp landing', 'Infrastructure'),
        ('hallway corridor pathway walkway lobby foyer', 'Infrastructure'),
        ('pillar column beam joist foundation slab', 'Infrastructure'),
        ('parking lot driveway fence perimeter sidewalk', 'Infrastructure'),
        ('termite pest mold mould rust corrosion decay rot', 'Infrastructure'),
        
        # Other — vague, generic, non-facility
        ('something wrong unknown issue not sure what happened', 'Other'),
        ('general maintenance checkup inspection scheduled', 'Other'),
        ('cleaning required dirty dusty messy cluttered', 'Other'),
        ('lost found missing item personal belongings', 'Other'),
        ('inquiry question concern suggestion feedback', 'Other'),
        ('smell strange noise weird sound unexplained', 'Other'),
        ('safety hazard caution warning sign emergency', 'Other'),
        ('event setup arrangement preparation decoration', 'Other'),
        ('inventory supplies request materials needed', 'Other'),
        ('other miscellaneous various assorted multiple', 'Other'),
    ]

    X = [text for text, label in training_data]
    y = [label for text, label in training_data]

    # Custom stop words: sklearn's english stop words + our neutral words
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    custom_stop_words = list(ENGLISH_STOP_WORDS | NEUTRAL_WORDS)

    model = make_pipeline(
        TfidfVectorizer(
            stop_words=custom_stop_words,
            ngram_range=(1, 2),      # Capture "blue screen", "ceiling fan"
            min_df=1,
            max_df=0.95,
            sublinear_tf=True,       # Dampen high-frequency terms
        ),
        MultinomialNB(alpha=0.5)     # Moderate smoothing (less aggressive)
    )
    model.fit(X, y)
    _nlp_model_cache = model
    return model


def classify_report(description):
    """
    Hybrid classifier: Keyword-first, ML-fallback.
    
    Phase 1: Check keyword dictionaries for strong matches.
    Phase 2: If ambiguous, use ML model with probability threshold.
    Phase 3: If ML is also unsure (< 35% confidence), return 'Other'.
    """
    # Phase 1: Keyword matching
    kw_category, kw_confidence = _keyword_classify(description)
    
    if kw_category and kw_confidence >= 0.5:
        # Strong keyword match — trust it
        return kw_category
    
    # Phase 2: ML prediction
    model = get_nlp_model()
    probabilities = model.predict_proba([description])[0]
    classes = model.classes_
    
    max_idx = np.argmax(probabilities)
    ml_category = classes[max_idx]
    ml_confidence = probabilities[max_idx]
    
    # Phase 3: Combine signals
    if kw_category:
        # Keywords found something but weren't confident enough alone.
        # If ML agrees with keywords, boost confidence and use it.
        if ml_category == kw_category:
            return ml_category
        
        # ML disagrees with keywords. 
        # Trust keywords if ML isn't very confident either.
        if ml_confidence < 0.5:
            return kw_category
        
        # ML is confident and disagrees — trust ML
        return ml_category
    
    # No keyword matches at all — rely purely on ML
    if ml_confidence >= 0.35:
        return ml_category
    
    return 'Other'


@api_bp.route('/analytics/ai-dashboard', methods=['GET'])
@jwt_required()
@cache.cached(timeout=300, key_prefix='ai_dashboard')
def get_ai_dashboard_data():
    try:
        reports = Report.query.all()
        category_counts = {}

        if reports:
            for r in reports:
                cat = classify_report(r.description)
                category_counts[cat] = category_counts.get(cat, 0) + 1

        rooms_with_reports = db.session.query(Report.location).distinct().all()
        raw_room_data = []
        now = datetime.utcnow()

        pending_data = db.session.query(
            Report.location,
            Report.created_at
        ).filter(Report.status == 'Pending').all()

        pending_map = {}
        for loc, created_at in pending_data:
            if loc not in pending_map:
                pending_map[loc] = []
            pending_map[loc].append(created_at)

        for r in rooms_with_reports:
            loc = r.location
            created_times = pending_map.get(loc, [])
            pending_count = len(created_times)
            
            avg_days = 0.0
            if pending_count > 0:
                total_seconds = sum((now - ct).total_seconds() for ct in created_times)
                avg_days = (total_seconds / 86400) / pending_count
            
            raw_room_data.append({
                'name': loc,
                'features': [pending_count, avg_days]
            })

        clusters = []
        if len(raw_room_data) >= 1:
            raw_features = np.array([item['features'] for item in raw_room_data])
            
            scaler = MinMaxScaler()
            scaled_features = scaler.fit_transform(raw_features)

            k = 3 if len(raw_room_data) >= 3 else len(raw_room_data)
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(scaled_features)
            
            centers = kmeans.cluster_centers_
            cluster_magnitudes = [center[0] + center[1] for center in centers]
            sorted_clusters = np.argsort(cluster_magnitudes)
            
            healthy_cluster_id = sorted_clusters[0]
            warning_cluster_id = sorted_clusters[1] if k > 1 else -1
            critical_cluster_id = sorted_clusters[2] if k > 2 else -1

            for i, item in enumerate(raw_room_data):
                cluster_id = kmeans.labels_[i]
                
                if cluster_id == critical_cluster_id:
                    status = 'Critical'
                elif cluster_id == warning_cluster_id:
                    status = 'Warning'
                else:
                    status = 'Healthy'
                    
                clusters.append({
                    'room': item['name'],
                    'x': int(item['features'][0]),
                    'y': round(item['features'][1], 1),
                    'status': status
                })

        return jsonify({
            'categories': category_counts,
            'clusters': clusters
        }), 200

    except Exception as e:
        print(f"AI Error: {e}")
        return jsonify({'categories': {}, 'clusters': []}), 200
    
@api_bp.route('/reports/<int:rid>/analyze', methods=['POST'])
@jwt_required()
def analyze_report_ai(rid):
    claims = get_jwt()
    if claims.get('role') != 'admin':
        return jsonify({'error': 'Admins only'}), 403

    report = Report.query.get_or_404(rid)
    
    try:
        model = genai.GenerativeModel('gemini-2.5-flash') 
        
        prompt = f"""
        Act as a Senior Facility Maintenance Expert Serving a respected Admin in the Philippines. Analyze this report:
        Location: {report.location}
        Issue Description: {report.description}

        Provide a prescriptive analysis in strict JSON format with these keys:
        1. "diagnosis": A technical assessment of what went wrong.
        2. "steps": An array of specific, actionable repair steps.
        3. "cost": Estimated cost range in Philippine Peso (PHP).
        4. "time": Estimated repair duration (hours/days).
        5. "priority": Recommended priority (Low, Medium, High).
        
        Keep the tone professional, concise, and technical, with a mood and way of speaking that is happy to help and very respectful of the admin like a faithful servant.
        Don't Forget to address the Admin always (e.g. "Dear Admin, ...", "As per your request, ...", "I recommend that you ...", "Please consider the following analysis, Admin: ...") with emotions but not too much that it sounds obsessed like "my dearest...) and emojis corresponding to it.

        CRITICAL FORMATTING RULES:
        - Do NOT use any markdown formatting (no *, **, #, -, or bullet points inside string values).
        - Every value must be plain text only.
        - "cost" must be a single short string like "PHP 500 - 1,500"
        - "time" must be a single short string like "2-4 hours"  
        - "priority" must be exactly one word: Low, Medium, or High
        - "steps" must be an array of short plain-text strings
        - Return ONLY the raw JSON object. No markdown code fences. No text before or after.
        """

        response = model.generate_content(prompt)
        
        if not response.text or not response.text.strip():
            raise ValueError("Gemini returned an empty response")

        text_response = response.text.strip()
        
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', text_response, re.DOTALL | re.IGNORECASE)
        if json_match:
            text_response = json_match.group(1).strip()
        
        if not text_response.startswith('{'):
            brace_match = re.search(r'\{.*\}', text_response, re.DOTALL)
            if brace_match:
                text_response = brace_match.group(0)
        
        analysis = json.loads(text_response)
        
        required_keys = ['diagnosis', 'steps', 'cost', 'time', 'priority']
        for key in required_keys:
            if key not in analysis:
                analysis[key] = 'N/A' if key != 'steps' else ['No steps provided']
        
        return jsonify(analysis), 200

    except json.JSONDecodeError as je:
        print(f"AI JSON Parse Error: {je}")
        print(f"Raw response was: {response.text[:500] if response and response.text else 'EMPTY'}")
        return jsonify({
            'diagnosis': 'The AI returned a response that could not be parsed. Please try again.',
            'steps': ['Click the AI button again to retry.', 'If it persists, the Gemini API may be overloaded.'],
            'cost': 'N/A',
            'time': 'N/A',
            'priority': 'Medium'
        }), 200

    except Exception as e:
        print(f"AI Analysis Error: {e}")
        return jsonify({
            'diagnosis': f'AI Service Error: {str(e)}',
            'steps': ['Read the exact error above.', 'Check your Google AI Studio API limit.'],
            'cost': 'N/A',
            'time': 'N/A',
            'priority': 'High'
        }), 200