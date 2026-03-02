from flask import Flask, request, jsonify, send_file
from easyocr import Reader
import cv2
import numpy as np
import os
from dotenv import load_dotenv
import re
import json
import csv
import hashlib
import io
from datetime import datetime
from pathlib import Path

load_dotenv()

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['AUDIT_LOG'] = 'audit_log.json'
app.config['HASH_STORE'] = 'doc_hashes.json'
app.config['CORRECTIONS_LOG'] = 'corrections.json'
app.config['OFFLINE_QUEUE'] = 'offline_queue.json'

for folder in ['uploads', 'exports']:
    os.makedirs(folder, exist_ok=True)

# Initialize EasyOCR with multiple regional languages
reader = Reader(['en', 'hi'])

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'tif'}

# ─────────────────────────────────────────────
# IMAGE PREPROCESSING
# ─────────────────────────────────────────────

def preprocess_image(img):
    """Fix skew, enhance contrast, denoise for better OCR accuracy."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Denoise
    denoised = cv2.fastNlMeansDenoising(gray, h=10)

    # Contrast enhancement using CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # Deskew
    coords = np.column_stack(np.where(enhanced > 0))
    if len(coords) > 0:
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        if abs(angle) > 0.5:
            (h, w) = enhanced.shape
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            enhanced = cv2.warpAffine(enhanced, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Threshold for cleaner text
    _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return thresh

# ─────────────────────────────────────────────
# DOCUMENT CLASSIFICATION
# ─────────────────────────────────────────────

DOCUMENT_TEMPLATES = {
    'aadhaar': {
        'keywords': ['aadhaar', 'aadhar', 'uid', 'unique identification', 'uidai', 'enrolment'],
        'required_fields': ['name', 'dob', 'id'],
        'id_pattern': r'\b\d{4}\s\d{4}\s\d{4}\b'
    },
    'passport': {
        'keywords': ['passport', 'republic of india', 'mrz', 'nationality', 'place of birth'],
        'required_fields': ['name', 'dob', 'id', 'expiry'],
        'id_pattern': r'\b[A-Z]\d{7}\b'
    },
    'driving_license': {
        'keywords': ['driving licence', 'driving license', 'dl no', 'transport department', 'motor vehicles'],
        'required_fields': ['name', 'dob', 'id', 'expiry'],
        'id_pattern': r'\b[A-Z]{2}\d{2}\s?\d{11}\b'
    },
    'pan_card': {
        'keywords': ['permanent account number', 'pan', 'income tax', 'govt. of india'],
        'required_fields': ['name', 'dob', 'id'],
        'id_pattern': r'\b[A-Z]{5}\d{4}[A-Z]\b'
    },
    'birth_certificate': {
        'keywords': ['birth certificate', 'date of birth', 'place of birth', 'municipal', 'registrar'],
        'required_fields': ['name', 'dob'],
        'id_pattern': None
    },
    'voter_id': {
        'keywords': ['election commission', 'voter', 'elector', 'epic'],
        'required_fields': ['name', 'id'],
        'id_pattern': r'\b[A-Z]{3}\d{7}\b'
    },
    'ration_card': {
        'keywords': ['ration card', 'food supply', 'civil supplies', 'fair price'],
        'required_fields': ['name', 'id'],
        'id_pattern': None
    }
}

def classify_document(text):
    text_lower = text.lower()
    scores = {}
    for doc_type, template in DOCUMENT_TEMPLATES.items():
        score = sum(1 for kw in template['keywords'] if kw in text_lower)
        if score > 0:
            scores[doc_type] = score
    if scores:
        best = max(scores, key=scores.get)
        confidence = min(scores[best] / len(DOCUMENT_TEMPLATES[best]['keywords']), 1.0)
        return best, round(confidence, 2)
    return 'unknown', 0.0

# ─────────────────────────────────────────────
# FIELD EXTRACTION WITH CONFIDENCE
# ─────────────────────────────────────────────

def extract_fields(text, ocr_results, doc_type):
    fields = {}

    # Name
    name_match = re.search(r'(?:Name|नाम)[:\s]+([A-Za-z\s]{3,40})', text, re.I)
    fields['name'] = {
        'value': name_match.group(1).strip() if name_match else 'Not found',
        'confidence': 0.9 if name_match else 0.0,
        'reasoning': 'Matched Name label pattern' if name_match else 'No name label found'
    }

    # DOB
    dob_match = re.search(r'(?:DOB|Date of Birth|जन्म तिथि)[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})', text, re.I)
    if not dob_match:
        dob_match = re.search(r'\b(\d{2}[-/]\d{2}[-/]\d{4})\b', text)
    fields['dob'] = {
        'value': dob_match.group(1) if dob_match else 'Not found',
        'confidence': 0.85 if dob_match else 0.0,
        'reasoning': 'Matched date pattern near DOB label' if dob_match else 'No date pattern found'
    }

    # ID based on doc type template
    id_value = 'Not found'
    id_confidence = 0.0
    if doc_type in DOCUMENT_TEMPLATES and DOCUMENT_TEMPLATES[doc_type]['id_pattern']:
        id_match = re.search(DOCUMENT_TEMPLATES[doc_type]['id_pattern'], text)
        if id_match:
            id_value = id_match.group(0)
            id_confidence = 0.95
    fields['id'] = {
        'value': id_value,
        'confidence': id_confidence,
        'reasoning': f'Matched {doc_type} ID pattern' if id_confidence > 0 else 'No matching ID pattern'
    }

    # Address
    addr_match = re.search(r'(?:Address|पता)[:\s]+(.{10,100}?)(?:\n|$)', text, re.I | re.S)
    fields['address'] = {
        'value': addr_match.group(1).strip() if addr_match else 'Not found',
        'confidence': 0.75 if addr_match else 0.0,
        'reasoning': 'Matched Address label' if addr_match else 'No address label found'
    }

    # Expiry date
    exp_match = re.search(r'(?:Expiry|Valid Till|Valid Upto|Expiry Date)[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})', text, re.I)
    fields['expiry'] = {
        'value': exp_match.group(1) if exp_match else 'Not found',
        'confidence': 0.85 if exp_match else 0.0,
        'reasoning': 'Matched expiry label' if exp_match else 'No expiry date found'
    }

    # Reference number
    ref_match = re.search(r'(?:Ref|Reference|Receipt|Reg\.?\s*No)[:\s.]+([A-Z0-9/-]{5,20})', text, re.I)
    fields['reference_number'] = {
        'value': ref_match.group(1).strip() if ref_match else 'Not found',
        'confidence': 0.8 if ref_match else 0.0,
        'reasoning': 'Matched reference number label' if ref_match else 'No reference number found'
    }

    return fields

def validate_fields(fields, doc_type):
    """Rule-based validation of extracted fields."""
    issues = []

    # Validate DOB is a real date
    dob = fields.get('dob', {}).get('value', 'Not found')
    if dob != 'Not found':
        try:
            for fmt in ('%d-%m-%Y', '%d/%m/%Y', '%d-%m-%y', '%d/%m/%y'):
                try:
                    parsed = datetime.strptime(dob, fmt)
                    if parsed > datetime.now():
                        issues.append({'field': 'dob', 'issue': 'DOB is a future date', 'severity': 'HIGH'})
                    if parsed.year < 1900:
                        issues.append({'field': 'dob', 'issue': 'DOB year is unrealistic', 'severity': 'MEDIUM'})
                    break
                except ValueError:
                    continue
        except Exception:
            issues.append({'field': 'dob', 'issue': 'Could not parse DOB format', 'severity': 'LOW'})

    # Validate expiry
    expiry = fields.get('expiry', {}).get('value', 'Not found')
    if expiry != 'Not found':
        for fmt in ('%d-%m-%Y', '%d/%m/%Y'):
            try:
                parsed = datetime.strptime(expiry, fmt)
                if parsed < datetime.now():
                    issues.append({'field': 'expiry', 'issue': 'Document has expired', 'severity': 'HIGH'})
                break
            except ValueError:
                continue

    # Check required fields for doc type
    if doc_type in DOCUMENT_TEMPLATES:
        for req in DOCUMENT_TEMPLATES[doc_type]['required_fields']:
            if fields.get(req, {}).get('value', 'Not found') == 'Not found':
                issues.append({'field': req, 'issue': f'Required field "{req}" not found', 'severity': 'MEDIUM'})

    return issues

# ─────────────────────────────────────────────
# STAMP & SIGNATURE DETECTION
# ─────────────────────────────────────────────

def detect_stamps_and_signatures(img):
    results = {'stamps': [], 'signatures': []}
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Stamp detection — look for circular/oval colored regions
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Blue/red ink ranges common in official stamps
    blue_mask = cv2.inRange(hsv, (100, 50, 50), (130, 255, 255))
    red_mask1 = cv2.inRange(hsv, (0, 50, 50), (10, 255, 255))
    red_mask2 = cv2.inRange(hsv, (170, 50, 50), (180, 255, 255))
    stamp_mask = cv2.bitwise_or(blue_mask, cv2.bitwise_or(red_mask1, red_mask2))

    contours, _ = cv2.findContours(stamp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 2000:
            x, y, cw, ch = cv2.boundingRect(cnt)
            aspect = cw / ch if ch > 0 else 0
            if 0.5 < aspect < 2.0:
                results['stamps'].append({
                    'position': {'x': int(x), 'y': int(y), 'w': int(cw), 'h': int(ch)},
                    'area': int(area),
                    'confidence': 0.75
                })

    # Signature detection — dark ink strokes in lower portion
    lower_half = gray[int(h * 0.6):, :]
    _, bin_img = cv2.threshold(lower_half, 127, 255, cv2.THRESH_BINARY_INV)
    sig_contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sig_regions = [c for c in sig_contours if 500 < cv2.contourArea(c) < 15000]
    if sig_regions:
        results['signatures'].append({
            'detected': True,
            'region': 'lower_section',
            'count': len(sig_regions),
            'confidence': 0.70
        })

    return results

# ─────────────────────────────────────────────
# FRAUD & TAMPER DETECTION
# ─────────────────────────────────────────────

def compute_hash(filepath):
    sha256 = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            sha256.update(chunk)
    return sha256.hexdigest()

def check_duplicate(file_hash):
    if not os.path.exists(app.config['HASH_STORE']):
        return False, None
    with open(app.config['HASH_STORE'], 'r') as f:
        hashes = json.load(f)
    if file_hash in hashes:
        return True, hashes[file_hash]
    return False, None

def store_hash(file_hash, filename):
    hashes = {}
    if os.path.exists(app.config['HASH_STORE']):
        with open(app.config['HASH_STORE'], 'r') as f:
            hashes = json.load(f)
    hashes[file_hash] = {'filename': filename, 'timestamp': datetime.now().isoformat()}
    with open(app.config['HASH_STORE'], 'w') as f:
        json.dump(hashes, f, indent=2)

def detect_fraud(img, text, filepath):
    flags = []

    # Poor quality
    if len(text.strip()) < 20:
        flags.append({'flag': 'Poor scan quality', 'severity': 'MEDIUM', 'detail': 'Extracted text is too short'})

    # Suspicious characters
    if '***' in text:
        flags.append({'flag': 'Possible tampering', 'severity': 'HIGH', 'detail': 'Asterisk masking detected in text'})

    # Repeated characters
    if re.search(r'(.)\1{8,}', text):
        flags.append({'flag': 'Suspicious repeated characters', 'severity': 'MEDIUM', 'detail': 'Unusual character repetition found'})

    # Duplicate document check
    file_hash = compute_hash(filepath)
    is_dup, dup_info = check_duplicate(file_hash)
    if is_dup:
        flags.append({
            'flag': 'Duplicate document',
            'severity': 'HIGH',
            'detail': f'Identical file previously submitted as {dup_info["filename"]} on {dup_info["timestamp"]}'
        })

    # Layout inconsistency — check if image has unusually patchy regions (copy-paste artifacts)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 10:
        flags.append({'flag': 'Layout inconsistency', 'severity': 'LOW', 'detail': 'Unusually low image sharpness variance, possible digital manipulation'})

    # Metadata check — file creation vs modification anomaly (basic)
    stat = os.stat(filepath)
    if stat.st_mtime - stat.st_ctime > 86400:
        flags.append({'flag': 'File metadata anomaly', 'severity': 'LOW', 'detail': 'File was modified significantly after creation'})

    return flags, file_hash

# ─────────────────────────────────────────────
# AUDIT LOGGING
# ─────────────────────────────────────────────

def log_audit(filename, doc_type, status, flags, fields):
    entry = {
        'timestamp': datetime.now().isoformat(),
        'filename': filename,
        'doc_type': doc_type,
        'status': status,
        'fraud_flags': [f['flag'] for f in flags],
        'fields_found': [k for k, v in fields.items() if v['value'] != 'Not found']
    }
    logs = []
    if os.path.exists(app.config['AUDIT_LOG']):
        with open(app.config['AUDIT_LOG'], 'r') as f:
            logs = json.load(f)
    logs.append(entry)
    with open(app.config['AUDIT_LOG'], 'w') as f:
        json.dump(logs, f, indent=2)

# ─────────────────────────────────────────────
# OFFLINE QUEUE
# ─────────────────────────────────────────────

def queue_offline(result):
    queue = []
    if os.path.exists(app.config['OFFLINE_QUEUE']):
        with open(app.config['OFFLINE_QUEUE'], 'r') as f:
            queue = json.load(f)
    queue.append(result)
    with open(app.config['OFFLINE_QUEUE'], 'w') as f:
        json.dump(queue, f, indent=2)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def build_explanation(fields, fraud_flags, validation_issues, stamps_sigs):
    lines = []
    for field, data in fields.items():
        conf = data['confidence']
        status = '✓' if conf > 0.7 else ('~' if conf > 0 else '✗')
        lines.append(f"{status} {field}: {data['value']} (confidence: {conf}) — {data['reasoning']}")
    if validation_issues:
        lines.append('\nValidation Issues:')
        for issue in validation_issues:
            lines.append(f"  [{issue['severity']}] {issue['field']}: {issue['issue']}")
    if fraud_flags:
        lines.append('\nFraud Flags:')
        for flag in fraud_flags:
            lines.append(f"  [{flag['severity']}] {flag['flag']}: {flag['detail']}")
    if stamps_sigs['stamps']:
        lines.append(f"\nStamps detected: {len(stamps_sigs['stamps'])}")
    if stamps_sigs['signatures']:
        lines.append(f"Signatures detected in lower section")
    return '\n'.join(lines)

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route('/')
def home():
    return '''
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Document Verification Platform</title>
        <style>
            * { box-sizing: border-box; margin: 0; padding: 0; }
            body { font-family: 'Segoe UI', sans-serif; background: #f0f2f5; color: #333; }
            header { background: #1a3c5e; color: white; padding: 20px 40px; }
            header h1 { font-size: 22px; }
            header p { font-size: 13px; opacity: 0.8; margin-top: 4px; }
            .container { max-width: 900px; margin: 40px auto; padding: 0 20px; }
            .card { background: white; border-radius: 12px; padding: 30px; box-shadow: 0 2px 12px rgba(0,0,0,0.08); margin-bottom: 20px; }
            h2 { font-size: 18px; margin-bottom: 16px; color: #1a3c5e; }
            label { font-size: 14px; font-weight: 600; display: block; margin-bottom: 6px; }
            input[type=file] { width: 100%; padding: 10px; border: 2px dashed #ccc; border-radius: 8px; background: #fafafa; }
            .row { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 16px; }
            select, input[type=text] { flex: 1; padding: 10px; border: 1px solid #ddd; border-radius: 6px; font-size: 14px; }
            button { background: #1a3c5e; color: white; padding: 12px 30px; border: none; border-radius: 8px; cursor: pointer; font-size: 15px; margin-top: 20px; width: 100%; }
            button:hover { background: #14304d; }
            #result { display: none; }
            .badge { display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: bold; }
            .VALID { background: #d4edda; color: #155724; }
            .REVIEW { background: #fff3cd; color: #856404; }
            .REJECTED { background: #f8d7da; color: #721c24; }
            table { width: 100%; border-collapse: collapse; font-size: 14px; }
            th { background: #f0f2f5; text-align: left; padding: 10px; }
            td { padding: 10px; border-bottom: 1px solid #eee; }
            .conf-bar { height: 8px; border-radius: 4px; background: #e0e0e0; }
            .conf-fill { height: 8px; border-radius: 4px; background: #27ae60; }
            pre { background: #f8f9fa; padding: 16px; border-radius: 8px; font-size: 12px; overflow-x: auto; white-space: pre-wrap; }
            .flag-HIGH { color: #c0392b; font-weight: bold; }
            .flag-MEDIUM { color: #e67e22; }
            .flag-LOW { color: #7f8c8d; }
            .links { display: flex; gap: 12px; margin-top: 12px; }
            .links a { color: #1a3c5e; font-size: 13px; text-decoration: none; border: 1px solid #1a3c5e; padding: 6px 14px; border-radius: 6px; }
            .links a:hover { background: #1a3c5e; color: white; }
            #loading { display: none; text-align: center; padding: 20px; color: #555; }
        </style>
    </head>
    <body>
        <header>
            <h1>AI-Powered Document Verification Platform</h1>
            <p>Government Document Intelligence — Classification · Extraction · Fraud Detection · Audit</p>
        </header>
        <div class="container">
            <div class="card">
                <h2>Upload Document</h2>
                <label>Select Document Image</label>
                <input type="file" id="docFile" accept=".png,.jpg,.jpeg,.bmp,.tiff" required>
                <div class="row">
                    <div style="flex:1">
                        <label>Mode</label>
                        <select id="mode">
                            <option value="online">Online</option>
                            <option value="offline">Offline (Queue for sync)</option>
                        </select>
                    </div>
                    <div style="flex:1">
                        <label>Operator ID (optional)</label>
                        <input type="text" id="operatorId" placeholder="e.g. OP-001">
                    </div>
                </div>
                <button onclick="verifyDoc()">Verify Document</button>
            </div>
            <div id="loading"><p>⏳ Processing document... please wait</p></div>
            <div class="card" id="result">
                <h2>Verification Result <span id="statusBadge" class="badge"></span></h2>
                <p style="margin-bottom:16px; font-size:13px; color:#555" id="docTypeLabel"></p>
                <table>
                    <thead><tr><th>Field</th><th>Value</th><th>Confidence</th><th>Reasoning</th></tr></thead>
                    <tbody id="fieldsTable"></tbody>
                </table>
                <div id="fraudSection" style="margin-top:20px"></div>
                <div id="stampsSection" style="margin-top:16px"></div>
                <div id="validationSection" style="margin-top:16px"></div>
                <h2 style="margin-top:24px">Operator Explanation</h2>
                <pre id="explanation"></pre>
                <div class="links">
                    <a href="/export/json" target="_blank">⬇ Export JSON</a>
                    <a href="/export/csv" target="_blank">⬇ Export CSV</a>
                    <a href="/audit" target="_blank">📋 Audit Log</a>
                    <a href="/offline/queue" target="_blank">📦 Offline Queue</a>
                </div>
            </div>
        </div>
        <script>
            let lastResult = null;
            async function verifyDoc() {
                const file = document.getElementById('docFile').files[0];
                if (!file) { alert('Please select a file'); return; }
                const mode = document.getElementById('mode').value;
                const operator = document.getElementById('operatorId').value;
                const formData = new FormData();
                formData.append('document', file);
                formData.append('mode', mode);
                formData.append('operator_id', operator);
                document.getElementById('loading').style.display = 'block';
                document.getElementById('result').style.display = 'none';
                try {
                    const res = await fetch('/verify', { method: 'POST', body: formData });
                    const data = await res.json();
                    lastResult = data;
                    renderResult(data);
                } catch(e) {
                    alert('Error: ' + e.message);
                } finally {
                    document.getElementById('loading').style.display = 'none';
                }
            }
            function renderResult(data) {
                const badge = document.getElementById('statusBadge');
                badge.textContent = data.status;
                badge.className = 'badge ' + data.status;
                document.getElementById('docTypeLabel').textContent =
                    `Document Type: ${data.doc_type} (Classification confidence: ${data.classification_confidence})`;
                const tbody = document.getElementById('fieldsTable');
                tbody.innerHTML = '';
                for (const [field, info] of Object.entries(data.fields)) {
                    const pct = Math.round(info.confidence * 100);
                    tbody.innerHTML += `<tr>
                        <td><strong>${field}</strong></td>
                        <td>${info.value}</td>
                        <td>
                            <div class="conf-bar"><div class="conf-fill" style="width:${pct}%"></div></div>
                            <small>${pct}%</small>
                        </td>
                        <td style="color:#666;font-size:12px">${info.reasoning}</td>
                    </tr>`;
                }
                const fraudSec = document.getElementById('fraudSection');
                if (data.fraud_flags.length > 0) {
                    fraudSec.innerHTML = '<h2>⚠ Fraud / Tamper Flags</h2>' +
                        data.fraud_flags.map(f =>
                            `<p class="flag-${f.severity}">▲ [${f.severity}] ${f.flag}: ${f.detail}</p>`
                        ).join('');
                } else {
                    fraudSec.innerHTML = '<p style="color:#27ae60">✓ No fraud flags detected</p>';
                }
                const stampSec = document.getElementById('stampsSection');
                const s = data.stamps_signatures;
                stampSec.innerHTML = `<p>🔏 Stamps: ${s.stamps.length > 0 ? s.stamps.length + ' detected' : 'None detected'} &nbsp;|&nbsp; 
                    ✍ Signatures: ${s.signatures.length > 0 ? 'Detected in lower section' : 'None detected'}</p>`;
                const valSec = document.getElementById('validationSection');
                if (data.validation_issues.length > 0) {
                    valSec.innerHTML = '<h2>Field Validation Issues</h2>' +
                        data.validation_issues.map(v =>
                            `<p class="flag-${v.severity}">[${v.severity}] ${v.field}: ${v.issue}</p>`
                        ).join('');
                } else {
                    valSec.innerHTML = '<p style="color:#27ae60">✓ All field validations passed</p>';
                }
                document.getElementById('explanation').textContent = data.explanation;
                document.getElementById('result').style.display = 'block';
            }
        </script>
    </body>
    </html>
    '''

@app.route('/verify', methods=['POST'])
def verify():
    if 'document' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['document']
    mode = request.form.get('mode', 'online')
    operator_id = request.form.get('operator_id', 'anonymous')

    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    img = cv2.imread(filepath)
    if img is None:
        return jsonify({'error': 'Cannot read image'}), 400

    # Preprocess
    processed = preprocess_image(img)
    processed_bgr = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)

    # OCR
    ocr_results = reader.readtext(processed_bgr)
    text = '\n'.join([r[1] for r in ocr_results])

    # Pipeline
    doc_type, class_confidence = classify_document(text)
    fields = extract_fields(text, ocr_results, doc_type)
    validation_issues = validate_fields(fields, doc_type)
    stamps_sigs = detect_stamps_and_signatures(img)
    fraud_flags, file_hash = detect_fraud(img, text, filepath)

    # Determine status
    high_flags = [f for f in fraud_flags if f['severity'] == 'HIGH']
    high_issues = [v for v in validation_issues if v['severity'] == 'HIGH']
    if high_flags:
        status = 'REJECTED'
    elif fraud_flags or validation_issues:
        status = 'REVIEW'
    else:
        status = 'VALID'

    explanation = build_explanation(fields, fraud_flags, validation_issues, stamps_sigs)

    result = {
        'timestamp': datetime.now().isoformat(),
        'operator_id': operator_id,
        'filename': file.filename,
        'file_hash': file_hash,
        'doc_type': doc_type,
        'classification_confidence': class_confidence,
        'fields': fields,
        'validation_issues': validation_issues,
        'stamps_signatures': stamps_sigs,
        'fraud_flags': fraud_flags,
        'status': status,
        'explanation': explanation,
        'raw_text': text
    }

    # Store hash after check
    store_hash(file_hash, file.filename)
    log_audit(file.filename, doc_type, status, fraud_flags, fields)

    # Offline queue
    if mode == 'offline':
        queue_offline(result)
        result['queued'] = True

    # Save last result for export
    with open('last_result.json', 'w') as f:
        json.dump(result, f, indent=2, default=str)

    return jsonify(result)


@app.route('/audit', methods=['GET'])
def audit():
    if not os.path.exists(app.config['AUDIT_LOG']):
        return jsonify([])
    with open(app.config['AUDIT_LOG'], 'r') as f:
        logs = json.load(f)
    return jsonify(logs)


@app.route('/export/json', methods=['GET'])
def export_json():
    if not os.path.exists('last_result.json'):
        return jsonify({'error': 'No result to export'}), 404
    return send_file('last_result.json', as_attachment=True, download_name='verification_result.json')


@app.route('/export/csv', methods=['GET'])
def export_csv():
    if not os.path.exists('last_result.json'):
        return jsonify({'error': 'No result to export'}), 404
    with open('last_result.json', 'r') as f:
        data = json.load(f)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['Field', 'Value', 'Confidence', 'Reasoning'])
    for field, info in data.get('fields', {}).items():
        writer.writerow([field, info['value'], info['confidence'], info['reasoning']])
    writer.writerow([])
    writer.writerow(['Fraud Flags'])
    for flag in data.get('fraud_flags', []):
        writer.writerow([flag['flag'], flag['severity'], flag['detail']])
    writer.writerow([])
    writer.writerow(['Status', data.get('status', '')])
    writer.writerow(['Doc Type', data.get('doc_type', '')])
    writer.writerow(['Timestamp', data.get('timestamp', '')])
    output.seek(0)
    return send_file(io.BytesIO(output.getvalue().encode()), mimetype='text/csv',
                     as_attachment=True, download_name='verification_result.csv')


@app.route('/offline/queue', methods=['GET'])
def offline_queue():
    if not os.path.exists(app.config['OFFLINE_QUEUE']):
        return jsonify([])
    with open(app.config['OFFLINE_QUEUE'], 'r') as f:
        queue = json.load(f)
    return jsonify(queue)


@app.route('/offline/sync', methods=['POST'])
def offline_sync():
    """Clear offline queue after sync."""
    if os.path.exists(app.config['OFFLINE_QUEUE']):
        with open(app.config['OFFLINE_QUEUE'], 'r') as f:
            queue = json.load(f)
        # Append all queued entries to audit log
        logs = []
        if os.path.exists(app.config['AUDIT_LOG']):
            with open(app.config['AUDIT_LOG'], 'r') as f:
                logs = json.load(f)
        for item in queue:
            logs.append({
                'timestamp': item.get('timestamp'),
                'filename': item.get('filename'),
                'doc_type': item.get('doc_type'),
                'status': item.get('status'),
                'synced': True
            })
        with open(app.config['AUDIT_LOG'], 'w') as f:
            json.dump(logs, f, indent=2)
        os.remove(app.config['OFFLINE_QUEUE'])
        return jsonify({'synced': len(queue), 'message': 'Queue synced successfully'})
    return jsonify({'synced': 0, 'message': 'No items in queue'})


@app.route('/corrections', methods=['POST'])
def submit_correction():
    """Operator can submit corrections for continuous learning."""
    data = request.json
    corrections = []
    if os.path.exists(app.config['CORRECTIONS_LOG']):
        with open(app.config['CORRECTIONS_LOG'], 'r') as f:
            corrections = json.load(f)
    corrections.append({
        'timestamp': datetime.now().isoformat(),
        'filename': data.get('filename'),
        'field': data.get('field'),
        'incorrect_value': data.get('incorrect_value'),
        'correct_value': data.get('correct_value'),
        'operator_id': data.get('operator_id', 'anonymous')
    })
    with open(app.config['CORRECTIONS_LOG'], 'w') as f:
        json.dump(corrections, f, indent=2)
    return jsonify({'message': 'Correction logged for retraining', 'total_corrections': len(corrections)})


if __name__ == '__main__':
    app.run(debug=True)
