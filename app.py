from flask import Flask, request, render_template
import os
from utils import *

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/', methods=['GET','POST'])
def index():
    results = []
    names = []
    scores = []

    if request.method == 'POST':
        jd_text = request.form['jd']
        files = request.files.getlist('resumes')

        # clear uploads
        for f in os.listdir(UPLOAD_FOLDER):
            os.remove(os.path.join(UPLOAD_FOLDER, f))

        jd_weights = analyze_jd(jd_text)
        seen = set()
        resume_scores = []

        for file in files:
            if file.filename.endswith(".pdf"):

                if file.filename in seen:
                    continue
                seen.add(file.filename)

                path = os.path.join(UPLOAD_FOLDER, file.filename)
                file.save(path)

                text = extract_text_from_pdf(path)

                if not text.strip():
                    continue

                words = preprocess(text)
                features = reduce_features(Counter(words))

                score = compute_score(features, jd_weights, jd_text, text)

                resume_scores.append((file.filename, score))

        results = rank_resumes(resume_scores)
        names = [r[0] for r in results]
        scores = [r[1] for r in results]

    return render_template("index.html", results=results, names=names, scores=scores)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)