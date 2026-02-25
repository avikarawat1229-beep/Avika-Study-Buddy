# 🧠 AI Study Buddy — Setup Guide

## What This Project Does

- **Summarizes** your notes using TF-IDF + Cosine Similarity (ML)
- **Extracts keywords** using TF-IDF vectorization (ML/NLP)
- **Generates MCQ quizzes** using Google Gemini AI (Generative AI)
- **Creates flashcards** for active recall (Generative AI)
- **Explains any concept** in simple terms (Generative AI)

## AI/ML Algorithms Used

| Algorithm | Where Used |
| --- | --- |
| TF-IDF (Term Frequency-Inverse Document Frequency) | Keyword extraction |
| Cosine Similarity | Extractive summarization |
| POS Tagging (NLTK) | NLP preprocessing |
| Google Gemini 1.5 Flash | Quiz & flashcard generation |

---

## Step 1 — Install VS Code Extensions

Install these from the Extensions panel (Ctrl+Shift+X):

- **Python** (by Microsoft) ← required
- **Pylance** (by Microsoft) ← recommended

---

## Step 2 — Install Python Packages

Open a terminal in VS Code (Ctrl+`) and run:

```bash
pip install streamlit google-generativeai nltk scikit-learn numpy
```

---

## Step 3 — Get a Free Gemini API Key

1. Go to [https://aistudio.google.com](https://aistudio.google.com)
2. Sign in with Google
3. Click "Get API Key" → "Create API key"
4. Copy your key (starts with `AIza...`)

---

## Step 4 — Run the App

In VS Code terminal:

```bash
streamlit run app.py
```

Your browser will open automatically at [http://localhost:8501](http://localhost:8501)

---

## Step 5 — Use the App

1. Paste your API key in the left sidebar
2. Go to any tab:
   - **Summarize & Keywords** → paste notes → click Analyze
   - **Quiz Generator** → paste notes → click Generate Quiz
   - **Flashcards** → paste notes → click Generate Flashcards
   - **Explain a Topic** → type any concept → click Explain It!

---

## Project Structure

```text
my_project/
├── app.py            ← main application (run this)
├── requirements.txt  ← dependencies list
└── README.md         ← this file
```
