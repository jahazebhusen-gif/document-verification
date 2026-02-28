from flask import Flask, request, jsonify
from easyocr import Reader
import cv2
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

reader = Reader(['en'])

@app.route('/')
def home():
    return """
<html>
<body>
<h1>Document Verification</h1>
<form action="/verify" method="post" enctype="multipart/form-data">
<input type="file" name="document"><br><br>
<button type="submit">Verify Document</button>
</form>
</body>
</html>
"""

@app.route('/verify', methods=['POST'])
def verify_document():
    if 'document' not in request.files:
        return jsonify({'error': 'No file'}), 400
    file = request.files['document']
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)
    img = cv2.imread(filepath)
    result = reader.readtext(img)
    text = '\n'.join([r[1] for r in result])
    return jsonify({'status': 'success', 'extracted_text': text})

if __name__ == '__main__':
    app.run(debug=True)