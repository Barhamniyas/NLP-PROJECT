#============================================================
# NLP FINAL PROJECT — INTELLIGENT LANGUAGE SYSTEMS
# PROJECT: AI WRITING COACH
# Classical NLP + OpenAI GPT + PDF Submission Generator
# ============================================================

import os
import nltk
import numpy as np
import pandas as pd
from openai import OpenAI

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import LETTER

# ------------------------------------------------------------
# 1. SETUP
# ------------------------------------------------------------

nltk.download('punkt')
nltk.download('stopwords')

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ------------------------------------------------------------
# 2. DATASET (DEMO DATA — ACCEPTABLE FOR COURSE PROJECT)
# ------------------------------------------------------------

data = pd.DataFrame({
    "text": [
        "This essay presents a well-structured and persuasive argument.",
        "I really enjoyed reading this article, it was insightful.",
        "The methodology is flawed and the argument is weak.",
        "This paper is terrible and makes no sense.",
        "The author clearly articulates their thesis and supports it with evidence.",
        "Bro this essay is kinda bad and rushed",
        "This assignment demonstrates critical thinking and clarity.",
        "I hate writing essays, this sucks"
    ],
    "sentiment": [
        "positive", "positive", "negative", "negative",
        "positive", "negative", "positive", "negative"
    ],
    "formality": [
        "formal", "informal", "formal", "informal",
        "formal", "informal", "formal", "informal"
    ]
})

# ------------------------------------------------------------
# 3. CLASSICAL NLP PIPELINE
# ------------------------------------------------------------

X = data["text"]
y_sentiment = data["sentiment"]
y_formality = data["formality"]

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    max_features=5000
)

X_tfidf = vectorizer.fit_transform(X)

# ------------------------------------------------------------
# 4. TRAIN MODELS
# ------------------------------------------------------------

X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_tfidf, y_sentiment, test_size=0.25, random_state=42
)

sentiment_model = LogisticRegression(max_iter=1000)
sentiment_model.fit(X_train_s, y_train_s)

X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(
    X_tfidf, y_formality, test_size=0.25, random_state=42
)

formality_model = LogisticRegression(max_iter=1000)
formality_model.fit(X_train_f, y_train_f)

# ------------------------------------------------------------
# 5. EVALUATION (PRINTED FOR COURSE REQUIREMENT)
# ------------------------------------------------------------

print("\n===== SENTIMENT CLASSIFIER REPORT =====")
print(classification_report(y_test_s, sentiment_model.predict(X_test_s)))
print(confusion_matrix(y_test_s, sentiment_model.predict(X_test_s)))

print("\n===== FORMALITY CLASSIFIER REPORT =====")
print(classification_report(y_test_f, formality_model.predict(X_test_f)))
print(confusion_matrix(y_test_f, formality_model.predict(X_test_f)))

# ------------------------------------------------------------
# 6. ANALYSIS FUNCTION
# ------------------------------------------------------------

def analyze_text(text):
    vec = vectorizer.transform([text])

    sent_probs = sentiment_model.predict_proba(vec)[0]
    form_probs = formality_model.predict_proba(vec)[0]

    return {
        "sentiment": sentiment_model.classes_[np.argmax(sent_probs)],
        "sentiment_confidence": float(np.max(sent_probs)),
        "formality": formality_model.classes_[np.argmax(form_probs)],
        "formality_confidence": float(np.max(form_probs))
    }

# ------------------------------------------------------------
# 7. GPT WRITING COACH
# ------------------------------------------------------------

def writing_coach_gpt(text, analysis):
    prompt = f"""
You are an AI Writing Coach.

Student Text:
{text}

Analysis:
- Sentiment: {analysis['sentiment']} ({analysis['sentiment_confidence']:.2f})
- Formality: {analysis['formality']} ({analysis['formality_confidence']:.2f})

Instructions:
1. Explain strengths and weaknesses.
2. Reference sentiment and formality explicitly.
3. Adapt tone to sentiment.
4. Provide 3 improvement suggestions.
5. Rewrite the paragraph.
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.6
    )

    return response.choices[0].message.content

# ------------------------------------------------------------
# 8. PDF GENERATION (COVER PAGE + README)
# ------------------------------------------------------------

def generate_submission_pdf(filename="NLP_Final_Project_Writing_Coach.pdf"):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Title", fontSize=20, alignment=1, spaceAfter=20))
    styles.add(ParagraphStyle(name="Header", fontSize=14, spaceBefore=16))
    styles.add(ParagraphStyle(name="Body", fontSize=11, spaceAfter=10))

    doc = SimpleDocTemplate(filename, pagesize=LETTER)
    story = []

    # Cover Page
    story.append(Spacer(1, 100))
    story.append(Paragraph("NLP Final Project", styles["Title"]))
    story.append(Paragraph("Intelligent Language Systems", styles["Title"]))
    story.append(Spacer(1, 30))
    story.append(Paragraph("<b>Project Title:</b> AI Writing Coach", styles["Body"]))
    story.append(Paragraph("<b>Author:</b> Abdel Akim Alli Ligali", styles["Body"]))
    story.append(Paragraph("<b>Duration:</b> 4 Weeks", styles["Body"]))
    story.append(Paragraph("<b>Project Type:</b> Final Project", styles["Body"]))
    story.append(PageBreak())

    # README Content
    sections = [
        ("Project Description",
         "This project implements an AI Writing Coach that combines classical NLP techniques "
         "with a GPT-based language model to provide grounded, explainable writing feedback."),
        ("System Overview",
         "User text is analyzed using TF-IDF-based classifiers for sentiment and formality, "
         "then passed to GPT to generate feedback and a rewritten version."),
        ("Models Used",
         "Logistic Regression classifiers are used for sentiment and formality due to their "
         "interpretability and efficiency."),
        ("Evaluation",
         "Models are evaluated using precision, recall, F1-score, and confusion matrices."),
        ("Ethical Considerations",
         "The system provides probabilistic guidance and is intended for educational use."),
        ("Limitations & Future Work",
         "Future work includes a web UI, richer datasets, and transformer-based classifiers.")
    ]

    for title, text in sections:
        story.append(Paragraph(title, styles["Header"]))
        story.append(Paragraph(text, styles["Body"]))

    doc.build(story)
    print(f"\nPDF generated: {filename}")

# ------------------------------------------------------------
# 9. INTERACTION LOOP
# ------------------------------------------------------------

def run_writing_coach():
    print("\nAI WRITING COACH — NLP SYSTEM\n")
    print("Type 'pdf' to generate submission PDF.")
    print("Press Ctrl+C to exit.\n")

    while True:
        user_text = input("Enter your paragraph:\n\n")

        if user_text.lower() == "pdf":
            generate_submission_pdf()
            continue

        analysis = analyze_text(user_text)

        print("\n--- NLP Analysis ---")
        for k, v in analysis.items():
            print(f"{k}: {v}")

        if os.getenv("OPENAI_API_KEY"):
            print("\n--- Writing Coach Feedback ---")
            print(writing_coach_gpt(user_text, analysis))
        else:
            print("\n(OpenAI API key not set — GPT feedback skipped)")

# ------------------------------------------------------------
# 10. RUN
# ------------------------------------------------------------

if __name__ == "__main__":
    run_writing_coach()
