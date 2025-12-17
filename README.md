## Build Your Own AI Critic / Coach / Companion tool

## Project Structure
ai-writing-coach-nlp/
│
├── src/
│   └── ai_writing_coach.py
│
├── requirements.txt
├── README.md
└── .gitignore

# AI Writing Coach: An Intelligent Language System

**NLP Final Project — Intelligent Language Systems**  
**Option 1: Build Your Own AI Critic / Coach / Companion**  
**Author:** Abdel Akim Alli Ligali

---

## 📌 Project Goal

The goal of this project is to build an **AI Writing Coach** that combines
**classical NLP techniques** with a **GPT-based language model** to provide
explainable, adaptive, and educational writing feedback.

Rather than relying solely on a generative model, the system first analyzes
user text using interpretable machine learning classifiers, then conditions
GPT’s feedback on those analytical results.

---

## 📊 Dataset(s)

A small, curated **demonstration dataset** was created for this course project.

Each text sample is labeled for:
- **Sentiment:** Positive / Negative
- **Formality:** Formal / Informal

The dataset includes:
- Academic-style writing (formal, structured)
- Informal or conversational language

Although small, the dataset is sufficient to demonstrate:
- Training
- Evaluation
- Integration of classical NLP models

---

## 🧠 Classical NLP Pipeline

### 1. Preprocessing & Vectorization
- TF-IDF (Term Frequency–Inverse Document Frequency)
- English stopword removal
- Unigrams and bigrams
- Maximum of 5,000 features

### 2. Models
Two **Logistic Regression** classifiers:
- **Sentiment Classifier** (positive vs. negative)
- **Formality Classifier** (formal vs. informal)

Logistic Regression was chosen for:
- Interpretability
- Efficiency on sparse text features
- Strong baseline performance

### 3. Evaluation
Each classifier is evaluated using:
- Precision
- Recall
- F1-score
- Confusion matrix

Evaluation results are printed directly to the console.

---

## 🤖 LLM Integration (OpenAI GPT)

GPT is used as a **writing coach**, not as a classifier.

### GPT Responsibilities:
- Explain strengths and weaknesses
- Reference sentiment and formality explicitly
- Adapt tone based on detected sentiment
- Provide 3 actionable improvement suggestions
- Rewrite the paragraph in an improved form

### Prompt Engineering:
The prompt:
- Assigns GPT the role of an *AI Writing Coach*
- Injects classifier outputs and confidence scores
- Enforces structured, grounded feedback

This ensures GPT outputs are **conditioned on NLP analysis**, not hallucinated.

---

## ▶️ How to Run the App

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/ai-writing-coach-nlp.git
cd ai-writing-coach-nlp
