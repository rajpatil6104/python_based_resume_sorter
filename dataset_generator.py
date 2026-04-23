import os
import csv
from utils import extract_text_from_pdf, preprocess, extract_features, analyze_jd, compute_score

UPLOAD_FOLDER = "uploads"
OUTPUT_FILE = "dataset.csv"

def generate_dataset(jd_text):
    jd_weights = analyze_jd(jd_text)

    data_rows = []

    for file in os.listdir(UPLOAD_FOLDER):
        if file.endswith(".pdf"):
            path = os.path.join(UPLOAD_FOLDER, file)

            resume_text = extract_text_from_pdf(path)

            if not resume_text.strip():
                continue

            words = preprocess(resume_text)
            features = extract_features(words)

            # Only rule-based score for labeling
            score = 0
            for word, weight in jd_weights.items():
                if word in features:
                    score += features[word] * weight

            max_score = sum(jd_weights.values())
            if max_score > 0:
                score = (score / max_score) * 100

            # Label generation
            label = 1 if score > 50 else 0

            data_rows.append([resume_text[:200], jd_text, label])

    # Save dataset
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["resume", "jd", "label"])
        writer.writerows(data_rows)

    print("Dataset generated:", OUTPUT_FILE)


# Example usage
if __name__ == "__main__":
    jd = input("Enter Job Description: ")
    generate_dataset(jd)
