import os
import csv
from utils import extract_text_from_pdf, preprocess, analyze_jd

def generate_dataset(jd_text):
    rows = []
    jd_weights = analyze_jd(jd_text)

    for file in os.listdir("uploads"):
        if file.endswith(".pdf"):
            text = extract_text_from_pdf("uploads/" + file)

            if not text.strip():
                continue

            words = preprocess(text)

            # simple rule-based score
            score = sum([jd_weights.get(w, 0) for w in words])
            max_score = sum(jd_weights.values())

            if max_score > 0:
                score = (score / max_score) * 100

            # label generation
            label = 1 if score > 50 else 0

            rows.append([text[:200], jd_text, label])

    # save dataset
    with open("dataset.csv", "w", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["resume", "jd", "label"])
        writer.writerows(rows)

    print("Dataset Generated Successfully")