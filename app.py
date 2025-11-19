import os
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from predict import predict_tumor as predict_from_path

app = Flask(__name__)

# ---------------------
# Config
# ---------------------
UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)  # ensure folder exists


# ---------------------
# Helper: check file extension
# ---------------------
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ---------------------
# Routes
# ---------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "❌ No file part in request", 400

    file = request.files["file"]

    if file.filename == "":
        return "❌ No selected file", 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            cls, conf, probs = predict_from_path(filepath)
            return render_template("result.html",
                                   prediction=cls,
                                   confidence=conf,
                                   img_path=filepath)
        except Exception as e:
            return f"❌ Error processing file: {str(e)}", 500
    else:
        return "❌ Invalid file type. Please upload a PNG/JPG image.", 400


# ---------------------
# Run App
# ---------------------
if __name__ == "__main__":
    app.run(debug=True)
