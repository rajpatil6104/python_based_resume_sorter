import PyPDF2
import re
from collections import Counter
import heapq
import vectorizer
import model
import pickle

STOPWORDS = {"and", "or", "the", "is", "in", "at", "of", "a", "to", "for", "with"}
TOP_K = 20  # Data Reduction
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ---------------- PDF Extraction ----------------
def extract_text_from_pdf(file_path):
    text = ""
    with open(file_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text += content
    return text.lower()

def ml_predict(jd_text, resume_text):
    text = jd_text + " " + resume_text
    vec = vectorizer.transform([text])
    prob = model.predict_proba(vec)[0][1] * 100
    return prob

# ---------------- Cleaning ----------------
def preprocess(text):
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    words = text.lower().split()
    return [word for word in words if word not in STOPWORDS]

# ---------------- Reduction ----------------
def reduce_features(counter):
    return dict(counter.most_common(TOP_K))

# ---------------- JD Analysis ----------------
def analyze_jd(jd_text):
    words = preprocess(jd_text)
    freq = Counter(words)

    weights = {}
    for word, count in freq.items():
        if word in ["python", "java", "sql", "c++", "javascript"]:
            weights[word] = count * 3
        elif word in ["btech", "degree", "bachelor", "master"]:
            weights[word] = count * 2
        else:
            weights[word] = count

    return weights

# ---------------- Feature Extraction ----------------
def extract_features(words):
    return Counter(words)

# ---------------- Data Integration ----------------
def integrate_data(resume_features, jd_weights):
    combined = {}
    for word in jd_weights:
        combined[word] = {
            "jd_weight": jd_weights[word],
            "resume_freq": resume_features.get(word, 0)
        }
    return combined

# ---------------- Transformation (Scoring + Normalization) ----------------
def compute_score(features, jd_weights, jd_text, resume_text):
    # Rule-based score
    rule_score = 0
    max_score = sum(jd_weights.values())

    for word, weight in jd_weights.items():
        if word in features:
            rule_score += features[word] * weight

    if max_score > 0:
        rule_score = (rule_score / max_score) * 100

    # ML score
    ml_score = ml_predict(jd_text, resume_text)

    # Hybrid score
    final = (0.4 * rule_score) + (0.6 * ml_score)

    return round(final, 2)

# ---------------- Ranking ----------------
def rank_resumes(resume_scores):
    return heapq.nlargest(len(resume_scores), resume_scores, key=lambda x: x[1])