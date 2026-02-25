"""
AI Study Buddy - Quiz Generator & Summarizer
=============================================
Uses: NLP (TF-IDF, NLTK), ML (cosine similarity), Generative AI (Google Gemini)
UI: Streamlit (browser-based)

Run with:  streamlit run app.py
"""

import streamlit as st
import google.generativeai as genai
import nltk
import re
import json
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ─── Download NLTK data on first run ───────────────────────────────────────────
@st.cache_resource
def download_nltk():
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("averaged_perceptron_tagger", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    return True

download_nltk()

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.tag import pos_tag

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Study Buddy",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stApp { background: linear-gradient(135deg, #0f1117 0%, #1a1f35 100%); }
    
    .hero-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(102,126,234,0.3);
    }
    .hero-box h1 { color: white; font-size: 2.5rem; margin: 0; }
    .hero-box p  { color: rgba(255,255,255,0.85); font-size: 1.1rem; margin: 0.5rem 0 0; }

    .card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1.2rem;
        backdrop-filter: blur(10px);
    }
    .card h3 { color: #a78bfa; margin-top: 0; }

    .summary-box {
        background: rgba(16, 185, 129, 0.1);
        border-left: 4px solid #10b981;
        border-radius: 8px;
        padding: 1rem 1.5rem;
        margin: 0.8rem 0;
        color: #e2e8f0;
        font-size: 0.97rem;
        line-height: 1.7;
    }
    .keyword-chip {
        display: inline-block;
        background: rgba(167,139,250,0.2);
        border: 1px solid rgba(167,139,250,0.4);
        color: #c4b5fd;
        border-radius: 20px;
        padding: 3px 12px;
        margin: 3px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .quiz-question {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
    }
    .quiz-question p { color: #f1f5f9; font-weight: 600; font-size: 1.05rem; }

    .score-box {
        background: linear-gradient(135deg, #f59e0b, #ef4444);
        border-radius: 12px;
        padding: 1rem 2rem;
        text-align: center;
        color: white;
        font-size: 1.4rem;
        font-weight: 700;
    }
    .correct { color: #4ade80 !important; }
    .wrong   { color: #f87171 !important; }

    div[data-testid="stSidebar"] {
        background: rgba(15,17,23,0.95);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        font-size: 1rem;
        padding: 0.6rem 1.6rem;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102,126,234,0.4);
    }
    .stTextArea textarea {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(255,255,255,0.15) !important;
        color: #e2e8f0 !important;
        border-radius: 10px !important;
    }
    label { color: #94a3b8 !important; }
    .stSelectbox > div { background: rgba(255,255,255,0.05); }
</style>
""", unsafe_allow_html=True)


# ─── NLP FUNCTIONS (ML / AI Logic) ─────────────────────────────────────────────

def extract_keywords_tfidf(text: str, top_n: int = 12) -> list[str]:
    """
    ML Algorithm: TF-IDF (Term Frequency - Inverse Document Frequency)
    Splits text into sentences and scores each word by importance.
    Returns top N meaningful keywords.
    """
    sentences = sent_tokenize(text)
    if len(sentences) < 2:
        sentences = [text]

    stop_words = set(stopwords.words("english"))

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=200,
        ngram_range=(1, 2),          # unigrams + bigrams
        sublinear_tf=True,           # log normalization
    )
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
    except Exception:
        return []

    # Sum TF-IDF scores across all sentences for each term
    scores = np.asarray(tfidf_matrix.sum(axis=0)).flatten()
    feature_names = vectorizer.get_feature_names_out()
    ranked = sorted(zip(feature_names, scores), key=lambda x: x[1], reverse=True)

    # Filter: keep only noun-ish tokens (using POS tagging)
    keywords = []
    for term, _ in ranked:
        words = term.split()
        tagged = pos_tag(words)
        if any(tag.startswith(("NN", "JJ", "VB")) for _, tag in tagged):
            keywords.append(term)
        if len(keywords) >= top_n:
            break
    return keywords


def extractive_summary(text: str, num_sentences: int = 5) -> str:
    """
    NLP Algorithm: Extractive Summarization via Cosine Similarity
    1. Tokenize text into sentences
    2. Vectorize sentences using TF-IDF
    3. Rank sentences by similarity to the whole document
    4. Return top-ranked sentences in original order
    """
    sentences = sent_tokenize(text)
    if len(sentences) <= num_sentences:
        return text

    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
    except Exception:
        return text[:1500]

    # Represent full document as mean of all sentence vectors
    doc_vector = np.asarray(tfidf_matrix.mean(axis=0))

    # Cosine similarity of each sentence to the document
    scores = cosine_similarity(doc_vector, tfidf_matrix).flatten()

    # Pick top sentences, preserve original order
    top_indices = sorted(
        np.argsort(scores)[-num_sentences:].tolist()
    )
    summary = " ".join(sentences[i] for i in top_indices)
    return summary


def configure_gemini(api_key: str):
    """Configure Google Gemini API."""
    genai.configure(api_key=api_key)
    return genai.GenerativeModel("gemini-2.5-flash-lite")


def generate_quiz_gemini(model, text: str, num_questions: int, difficulty: str) -> list[dict]:
    """
    Generative AI: Uses Google Gemini to generate MCQ quiz questions.
    Returns list of dicts: {question, options, answer, explanation}
    """
    prompt = f"""
You are an expert educator. Based on the study text below, generate {num_questions} multiple-choice questions at {difficulty} difficulty level.

STUDY TEXT:
\"\"\"
{text[:4000]}
\"\"\"

Rules:
- Each question must have exactly 4 options labeled A, B, C, D
- Only one option is correct
- Include a brief explanation for the correct answer
- Questions should test genuine understanding, not just memorization
- Vary question types: definition, application, comparison, cause-effect

Return ONLY valid JSON in this exact format, nothing else:
[
  {{
    "question": "Question text here?",
    "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
    "answer": "A",
    "explanation": "Brief explanation why A is correct."
  }}
]
"""
    response = model.generate_content(prompt)
    raw = response.text.strip()
    # Strip markdown code blocks if present
    raw = re.sub(r"^```(?:json)?", "", raw, flags=re.MULTILINE).strip()
    raw = re.sub(r"```$", "", raw, flags=re.MULTILINE).strip()
    return json.loads(raw)


def generate_flashcards_gemini(model, text: str, num_cards: int) -> list[dict]:
    """Generate flashcards using Gemini."""
    prompt = f"""
Based on this study text, create {num_cards} flashcards for active recall studying.

STUDY TEXT:
\"\"\"
{text[:3000]}
\"\"\"

Return ONLY valid JSON:
[
  {{
    "front": "Question or concept on front of card",
    "back": "Answer or definition on back of card"
  }}
]
"""
    response = model.generate_content(prompt)
    raw = response.text.strip()
    raw = re.sub(r"^```(?:json)?", "", raw, flags=re.MULTILINE).strip()
    raw = re.sub(r"```$", "", raw, flags=re.MULTILINE).strip()
    return json.loads(raw)


def generate_explanation_gemini(model, topic: str, level: str) -> str:
    """Generate a simple explanation of a topic."""
    prompt = f"""
Explain the concept of "{topic}" to a {level} student.
- Use simple, clear language
- Give a real-life analogy or example
- Keep it under 200 words
- Structure: 1 paragraph explanation + 1 example
"""
    response = model.generate_content(prompt)
    return response.text.strip()


# ─── SESSION STATE ──────────────────────────────────────────────────────────────
if "quiz_data"       not in st.session_state: st.session_state.quiz_data       = []
if "user_answers"    not in st.session_state: st.session_state.user_answers    = {}
if "quiz_submitted"  not in st.session_state: st.session_state.quiz_submitted  = False
if "flashcards"      not in st.session_state: st.session_state.flashcards      = []
if "card_index"      not in st.session_state: st.session_state.card_index      = 0
if "card_flipped"    not in st.session_state: st.session_state.card_flipped    = False
if "gemini_model"    not in st.session_state: st.session_state.gemini_model    = None


# ─── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    api_key = st.text_input("🔑 Gemini API Key", type="password",
                             placeholder="Paste your API key here")
    if api_key:
        if st.session_state.gemini_model is None:
            try:
                st.session_state.gemini_model = configure_gemini(api_key)
                st.success("✅ Gemini connected!")
            except Exception as e:
                st.error(f"❌ {e}")
    else:
        st.info("Get a free key at [aistudio.google.com](https://aistudio.google.com)")

    st.markdown("---")
    st.markdown("### 📊 Tech Stack")
    st.markdown("""
- 🤖 **Gemini 1.5 Flash** — Generative AI
- 📐 **TF-IDF** — Keyword Extraction
- 📏 **Cosine Similarity** — Summarization
- 🔤 **NLTK** — NLP Pipeline
- 🌐 **Streamlit** — UI
    """)


# ─── HERO HEADER ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-box">
    <h1>🧠 AI Study Buddy</h1>
    <p>Paste your notes → Get summaries, keywords, quizzes & flashcards instantly</p>
</div>
""", unsafe_allow_html=True)


# ─── TABS ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📝 Summarize & Keywords", "❓ Quiz Generator", "🃏 Flashcards", "💡 Explain a Topic"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — SUMMARIZE & KEYWORDS
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Paste Your Study Notes")
    input_text = st.text_area(
        "Study notes / textbook excerpt",
        height=250,
        placeholder="Paste any chapter, paragraph, or topic notes here...",
        label_visibility="collapsed",
    )

    col1, col2 = st.columns(2)
    with col1:
        num_summary_sentences = st.slider("Summary length (sentences)", 2, 10, 5)
    with col2:
        num_keywords = st.slider("Number of keywords", 5, 20, 10)

    if st.button("🔍 Analyze My Notes", use_container_width=True):
        if not input_text.strip():
            st.warning("Please paste some text first.")
        else:
            with st.spinner("Running NLP analysis..."):
                summary  = extractive_summary(input_text, num_summary_sentences)
                keywords = extract_keywords_tfidf(input_text, num_keywords)

            st.markdown("---")
            st.markdown("#### 📌 Extractive Summary")
            st.markdown(f'<div class="summary-box">{summary}</div>', unsafe_allow_html=True)
            st.caption("Algorithm: TF-IDF vectorization + Cosine Similarity sentence ranking")

            st.markdown("#### 🏷️ Key Concepts (TF-IDF Keywords)")
            chips = "".join(f'<span class="keyword-chip">{k}</span>' for k in keywords)
            st.markdown(chips, unsafe_allow_html=True)

            # Word count stats
            words = len(input_text.split())
            sentences = len(sent_tokenize(input_text))
            st.markdown("---")
            m1, m2, m3 = st.columns(3)
            m1.metric("📄 Words", words)
            m2.metric("📋 Sentences", sentences)
            m3.metric("🗜️ Compression", f"{round((1 - num_summary_sentences/max(sentences,1))*100)}%")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — QUIZ GENERATOR
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Generate a Quiz from Your Notes")

    quiz_text = st.text_area(
        "Study material for quiz",
        height=200,
        placeholder="Paste the topic or notes you want to be quizzed on...",
        label_visibility="collapsed",
    )

    col1, col2 = st.columns(2)
    with col1:
        num_questions = st.selectbox("Number of questions", [3, 5, 7, 10], index=1)
    with col2:
        difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])

    if st.button("🎯 Generate Quiz", use_container_width=True):
        if not quiz_text.strip():
            st.warning("Please paste some notes first.")
        elif not st.session_state.gemini_model:
            st.error("Please enter your Gemini API key in the sidebar.")
        else:
            with st.spinner("Gemini is crafting your quiz..."):
                try:
                    quiz = generate_quiz_gemini(
                        st.session_state.gemini_model, quiz_text, num_questions, difficulty
                    )
                    st.session_state.quiz_data      = quiz
                    st.session_state.user_answers   = {}
                    st.session_state.quiz_submitted  = False
                except Exception as e:
                    st.error(f"Quiz generation failed: {e}")

    # Render quiz
    if st.session_state.quiz_data:
        st.markdown("---")
        st.markdown(f"### 📋 Your {difficulty} Quiz")

        for i, q in enumerate(st.session_state.quiz_data):
            with st.container():
                st.markdown(f'<div class="quiz-question"><p>Q{i+1}. {q["question"]}</p></div>',
                            unsafe_allow_html=True)
                options = [f"{k}: {v}" for k, v in q["options"].items()]
                choice = st.radio(
                    f"q{i}",
                    options,
                    key=f"q_{i}",
                    label_visibility="collapsed",
                    disabled=st.session_state.quiz_submitted,
                )
                if choice:
                    st.session_state.user_answers[i] = choice[0]  # "A", "B", "C", or "D"

        if not st.session_state.quiz_submitted:
            if st.button("📊 Submit Quiz", use_container_width=True):
                st.session_state.quiz_submitted = True

        if st.session_state.quiz_submitted:
            correct = sum(
                1 for i, q in enumerate(st.session_state.quiz_data)
                if st.session_state.user_answers.get(i) == q["answer"]
            )
            total = len(st.session_state.quiz_data)
            pct   = round(correct / total * 100)

            st.markdown("---")
            emoji = "🏆" if pct >= 80 else "📚" if pct >= 50 else "💪"
            st.markdown(
                f'<div class="score-box">{emoji} Score: {correct}/{total} ({pct}%)</div>',
                unsafe_allow_html=True,
            )
            st.markdown("")

            for i, q in enumerate(st.session_state.quiz_data):
                user_ans = st.session_state.user_answers.get(i, "—")
                correct_ans = q["answer"]
                is_correct  = user_ans == correct_ans
                icon = "✅" if is_correct else "❌"
                cls  = "correct" if is_correct else "wrong"
                with st.expander(f"{icon} Q{i+1}: {q['question'][:60]}..."):
                    st.markdown(f'<p class="{cls}">Your answer: {user_ans} | Correct: {correct_ans}</p>',
                                unsafe_allow_html=True)
                    st.info(f"💡 {q['explanation']}")

            if st.button("🔄 Retake Quiz"):
                st.session_state.user_answers  = {}
                st.session_state.quiz_submitted = False
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — FLASHCARDS
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Generate Flashcards")

    fc_text = st.text_area(
        "Flashcard source text",
        height=200,
        placeholder="Paste your study material...",
        label_visibility="collapsed",
    )
    num_cards = st.slider("Number of flashcards", 3, 15, 6)

    if st.button("🃏 Generate Flashcards", use_container_width=True):
        if not fc_text.strip():
            st.warning("Please paste some notes first.")
        elif not st.session_state.gemini_model:
            st.error("Please enter your Gemini API key in the sidebar.")
        else:
            with st.spinner("Creating flashcards..."):
                try:
                    cards = generate_flashcards_gemini(
                        st.session_state.gemini_model, fc_text, num_cards
                    )
                    st.session_state.flashcards  = cards
                    st.session_state.card_index  = 0
                    st.session_state.card_flipped = False
                except Exception as e:
                    st.error(f"Error: {e}")

    if st.session_state.flashcards:
        cards = st.session_state.flashcards
        idx   = st.session_state.card_index
        card  = cards[idx]

        st.markdown("---")
        st.markdown(f"**Card {idx+1} of {len(cards)}**")

        face = card["back"] if st.session_state.card_flipped else card["front"]
        label = "📖 Answer" if st.session_state.card_flipped else "❓ Question"
        bg    = "rgba(16,185,129,0.15)" if st.session_state.card_flipped else "rgba(102,126,234,0.15)"
        border = "#10b981" if st.session_state.card_flipped else "#667eea"

        st.markdown(f"""
        <div style="background:{bg}; border:2px solid {border}; border-radius:16px;
                    padding:2.5rem; text-align:center; min-height:140px; margin-bottom:1rem;">
            <p style="color:#94a3b8; margin:0 0 0.5rem; font-size:0.85rem;">{label}</p>
            <p style="color:#f1f5f9; font-size:1.2rem; margin:0;">{face}</p>
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("⬅️ Previous") and idx > 0:
                st.session_state.card_index  = idx - 1
                st.session_state.card_flipped = False
                st.rerun()
        with c2:
            if st.button("🔄 Flip Card"):
                st.session_state.card_flipped = not st.session_state.card_flipped
                st.rerun()
        with c3:
            if st.button("➡️ Next") and idx < len(cards) - 1:
                st.session_state.card_index  = idx + 1
                st.session_state.card_flipped = False
                st.rerun()

        st.progress((idx + 1) / len(cards))


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — EXPLAIN A TOPIC
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### Ask AI to Explain Any Concept")

    topic = st.text_input("Enter a concept or topic", placeholder="e.g., Photosynthesis, Newton's Second Law, Recursion...")
    level = st.selectbox("Explain it like I'm a...", ["Middle school student", "High school student", "College student", "Complete beginner"])

    if st.button("💡 Explain It!", use_container_width=True):
        if not topic.strip():
            st.warning("Please enter a topic.")
        elif not st.session_state.gemini_model:
            st.error("Please enter your Gemini API key in the sidebar.")
        else:
            with st.spinner("Gemini is thinking..."):
                try:
                    explanation = generate_explanation_gemini(
                        st.session_state.gemini_model, topic, level
                    )
                    st.markdown("---")
                    st.markdown(f"#### 🧠 Explanation: *{topic}*")
                    st.markdown(f'<div class="summary-box">{explanation}</div>', unsafe_allow_html=True)

                    # Bonus: extract keywords from explanation
                    kws = extract_keywords_tfidf(explanation, 8)
                    if kws:
                        st.markdown("**Key terms in this explanation:**")
                        chips = "".join(f'<span class="keyword-chip">{k}</span>' for k in kws)
                        st.markdown(chips, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Error: {e}")