import streamlit as st
import pandas as pd
import re

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="QuestionIQ | Question Paper Analyzer",
    page_icon="📚",
    layout="wide"
)

# Force a readable LIGHT theme regardless of the user's
# Streamlit Cloud/browser theme.
st.markdown("""
<style>
/* Main page */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main {
    background: #f5f7fc !important;
    color: #20243a !important;
}

/* Main content width and spacing */
.block-container {
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1450px;
}

/* Make all normal text readable */
html, body, p, label, span, li,
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stCaptionContainer"] {
    color: #263047 !important;
}

/* Headings */
h1, h2, h3, h4, h5, h6,
[data-testid="stHeader"] {
    color: #222044 !important;
    font-weight: 750 !important;
}

/* Header title */
.hero-title {
    font-size: 2.45rem;
    font-weight: 850;
    color: #4f35a5 !important;
    letter-spacing: -1px;
    margin-bottom: 0.15rem;
}
.hero-subtitle {
    color: #56617a !important;
    font-size: 1.05rem;
    margin-bottom: 0.5rem;
}

/* Cards and metrics */
[data-testid="stMetric"],
div[data-testid="metric-container"] {
    background: #ffffff !important;
    border: 1px solid #e4e8f1 !important;
    border-radius: 14px !important;
    padding: 17px !important;
    box-shadow: 0 4px 14px rgba(31, 41, 70, 0.05);
}
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #64708a !important;
}
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #29234f !important;
    font-weight: 800 !important;
}

/* Text area and input fields */
textarea,
input,
[data-baseweb="textarea"] textarea,
[data-baseweb="input"] input {
    background: #ffffff !important;
    color: #20243a !important;
    -webkit-text-fill-color: #20243a !important;
    border: 1px solid #cfd6e5 !important;
    border-radius: 10px !important;
}
textarea::placeholder,
input::placeholder {
    color: #8993a8 !important;
    -webkit-text-fill-color: #8993a8 !important;
}

/* File uploader */
[data-testid="stFileUploader"],
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] section > div {
    background: #ffffff !important;
    color: #263047 !important;
    border-color: #d6dbea !important;
    border-radius: 12px !important;
}
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] button {
    color: #263047 !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #6546c7, #8b5cf6) !important;
    color: #ffffff !important;
    border: 0 !important;
    border-radius: 10px !important;
    min-height: 44px;
    font-weight: 700 !important;
}
.stButton > button p,
.stDownloadButton > button p {
    color: #ffffff !important;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(90deg, #5235ad, #7544df) !important;
    border: 0 !important;
}

/* Dataframe */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #ffffff !important;
    border: 1px solid #e2e7f0 !important;
    border-radius: 12px !important;
}

/* Tabs, expanders and alerts */
[data-testid="stExpander"],
[data-testid="stExpander"] details,
[data-testid="stAlert"] {
    background: #ffffff !important;
    color: #263047 !important;
    border-radius: 12px !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #263047 !important;
}

/* Dividers and captions */
hr {
    border-color: #dfe4ef !important;
}
[data-testid="stCaptionContainer"] p {
    color: #68748d !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #ffffff !important;
}
[data-testid="stSidebar"] * {
    color: #263047 !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #778198 !important;
    font-size: 0.88rem;
    padding-top: 0.5rem;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# HEADER
# =========================================================
st.markdown(
    '<div class="hero-title">📚 QuestionIQ</div>'
    '<div class="hero-subtitle">Intelligent Question Paper Analyzer</div>',
    unsafe_allow_html=True
)
st.caption("ANALYZE  •  CLASSIFY  •  DISCOVER  •  UNDERSTAND")
st.write(
    "Upload a question paper or paste its text to extract questions, "
    "identify subject topics, estimate difficulty and find similar questions."
)
st.divider()


# =========================================================
# TOPIC KEYWORDS
# =========================================================
topics = {
    "NLP": [
        "natural language processing", "natural language understanding",
        "natural language generation", "nlp", "natural language",
        "corpus", "tokenization", "tokenisation", "stemming",
        "lemmatization", "lemmatisation", "stop words", "stopword",
        "n-gram", "ngram", "unigram", "bigram", "trigram",
        "language model", "pos tagging", "part-of-speech",
        "parse tree", "syntactic parsing", "constituency parsing",
        "dependency parsing", "context-free grammar", "cfg", "pcfg",
        "word sense disambiguation", "wsd",
        "named entity recognition", "ner", "sentiment analysis",
        "machine translation", "bag of words", "text classification",
        "text summarization", "text preprocessing", "speech recognition",
        "speech processing", "nlp pipeline", "human language",
        "word embedding", "word embeddings", "tf-idf", "tfidf",
        "lexical analysis", "semantic analysis", "syntactic analysis",
        "morphological analysis", "parsing in nlp", "language translation",
        "precision", "recall", "f1-score", "f1 score"
    ],
    "Machine Learning": [
        "machine learning", "supervised learning", "unsupervised learning",
        "classification algorithm", "regression", "random forest",
        "decision tree", "support vector machine", "svm", "knn",
        "k-nearest neighbor", "clustering", "k-means", "naive bayes",
        "linear regression", "logistic regression", "gradient boosting"
    ],
    "Deep Learning": [
        "deep learning", "neural network", "cnn", "rnn", "lstm",
        "perceptron", "backpropagation", "convolutional neural network",
        "recurrent neural network", "activation function", "dropout"
    ],
    "DBMS": [
        "database", "sql", "normalization", "primary key", "foreign key",
        "transaction", "joins", "relational database", "acid properties"
    ],
    "Operating System": [
        "operating system", "deadlock", "process scheduling",
        "cpu scheduling", "memory management", "file system",
        "banker's algorithm", "page replacement", "semaphore"
    ],
    "Data Structures": [
        "stack", "queue", "linked list", "binary tree", "graph traversal",
        "sorting algorithm", "searching algorithm", "array", "hashing",
        "binary search tree"
    ]
}


# =========================================================
# PDF EXTRACTION
# =========================================================
def extract_pdf(uploaded_pdf):
    reader = PdfReader(uploaded_pdf)
    page_texts = []

    for page in reader.pages:
        page_texts.append(page.extract_text() or "")

    return "\n".join(page_texts)


# =========================================================
# QUESTION EXTRACTION
# =========================================================
def extract_questions(text):
    """
    Extract numbered questions such as:
    1. Question
    1) Question
    Q1. Question
    Q.1 Question

    Wrapped lines are joined to the preceding question.
    """
    questions = []
    current = []

    # Put common numbered question markers at the start of lines.
    text = re.sub(
        r"(?<!\S)(Q(?:uestion)?\.?\s*\d{1,2}\s*[.):]|\d{1,2}\s*[.)])\s*",
        r"\n\1 ",
        text,
        flags=re.IGNORECASE
    )

    pattern = re.compile(
        r"^(?:Q(?:uestion)?\.?\s*)?\d{1,2}\s*[.)]\s*(.+)$",
        re.IGNORECASE
    )

    ignored = (
        "section ", "instructions", "instruction:",
        "answer all", "attempt all", "attempt any",
        "maximum marks", "max marks", "time:",
        "note:", "all questions"
    )

    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()

        if not line:
            continue

        if line.lower().startswith(ignored):
            if current:
                questions.append(" ".join(current))
                current = []
            continue

        match = pattern.match(line)

        if match:
            candidate = match.group(1).strip()

            if candidate.lower().startswith(ignored):
                continue

            if current:
                questions.append(" ".join(current))

            current = [candidate]

        elif current:
            current.append(line)

    if current:
        questions.append(" ".join(current))

    cleaned = []
    for question in questions:
        question = re.sub(r"\s+", " ", question).strip()
        question = re.sub(
            r"\s*SECTION\s+[A-Z]\s*[-–:].*$",
            "",
            question,
            flags=re.IGNORECASE
        )
        if len(question) > 5:
            cleaned.append(question)

    return cleaned


# =========================================================
# TOPIC DETECTION
# =========================================================
def detect_topic(question):
    q = question.lower()

    # Match specific NLP terms before broader subject categories.
    for topic, keywords in topics.items():
        for keyword in keywords:
            if re.fullmatch(r"[a-z0-9-]+", keyword):
                if re.search(r"\b" + re.escape(keyword) + r"\b", q):
                    return topic
            elif keyword in q:
                return topic

    return "Other"


# =========================================================
# DIFFICULTY ESTIMATION
# =========================================================
def detect_difficulty(question):
    q = question.lower()

    advanced_words = [
        "analyze", "analyse", "evaluate", "derive", "justify",
        "architecture", "critically examine", "design",
        "optimize", "optimise"
    ]
    medium_words = [
        "explain", "differentiate", "describe", "discuss",
        "compare", "illustrate", "working", "demonstrate"
    ]

    if any(word in q for word in advanced_words):
        return "Advanced"
    if any(word in q for word in medium_words):
        return "Medium"
    return "Basic"


# =========================================================
# QUESTION TYPE
# =========================================================
def detect_type(question):
    q = question.lower().strip()

    long_words = [
        "explain in detail", "discuss in detail", "elaborate",
        "architecture", "critically examine", "major challenges",
        "describe in detail"
    ]
    short_starts = (
        "what is", "what are", "define", "list",
        "name", "state", "give", "mention"
    )

    if any(word in q for word in long_words):
        return "Long Answer"
    if q.startswith(short_starts):
        return "Short Answer"
    if any(word in q for word in ["discuss", "differentiate", "explain"]):
        return "Descriptive"
    return "Descriptive"


# =========================================================
# INPUT SECTION
# =========================================================
st.markdown("## 📄 Upload or Paste Question Paper")

uploaded_file = st.file_uploader(
    "Choose a PDF question paper",
    type=["pdf"],
    help="Upload a text-based PDF. Scanned image-only PDFs may need OCR."
)

question_text = st.text_area(
    "Or paste your question paper text here",
    height=190,
    placeholder=(
        "1. What is Natural Language Processing?\n"
        "2. Explain tokenization in NLP.\n"
        "3. What is stemming?"
    )
)

analyze = st.button(
    "🚀  Analyze Question Paper",
    type="primary",
    use_container_width=True
)


# =========================================================
# ANALYSIS
# =========================================================
if analyze:

    text = ""

    if uploaded_file is not None:
        try:
            uploaded_file.seek(0)
            text = extract_pdf(uploaded_file)

            if not text.strip():
                st.error(
                    "The PDF was uploaded, but no selectable text was found. "
                    "It may be a scanned PDF. Please try a text-based PDF."
                )
                st.stop()

        except Exception as error:
            st.error(f"Could not read this PDF: {error}")
            st.stop()

    elif question_text.strip():
        text = question_text

    else:
        st.warning("Please upload a PDF or enter some text.")
        st.stop()

    questions = extract_questions(text)

    if not questions:
        st.error(
            "No numbered questions were detected. "
            "Please use numbering such as 1. Question, 2. Question."
        )
        st.stop()

    results = []
    for question in questions:
        results.append({
            "Question": question,
            "Topic": detect_topic(question),
            "Difficulty": detect_difficulty(question),
            "Type": detect_type(question)
        })

    df = pd.DataFrame(results)

    st.success(f"Successfully analyzed {len(df)} questions!")

    # Summary metrics
    st.divider()
    st.markdown("## 📊 Analysis Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Questions", len(df))
    c2.metric("Topics Identified", df["Topic"].nunique())
    c3.metric(
        "Advanced Questions",
        int((df["Difficulty"] == "Advanced").sum())
    )
    c4.metric(
        "NLP Questions",
        int((df["Topic"] == "NLP").sum())
    )

    # Results table
    st.divider()
    st.markdown("## 📝 Extracted Questions")
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    # Charts
    st.divider()
    st.markdown("## 📈 Topic Distribution")
    st.bar_chart(df["Topic"].value_counts())

    st.markdown("## 🎯 Difficulty Distribution")
    difficulty_counts = (
        df["Difficulty"]
        .value_counts()
        .reindex(["Basic", "Medium", "Advanced"], fill_value=0)
    )
    st.bar_chart(difficulty_counts)

    st.markdown("## 📚 Question Type Distribution")
    st.bar_chart(df["Type"].value_counts())

    # Similarity
    st.divider()
    st.markdown("## 🔍 Similar Question Detection")

    if len(questions) >= 2:
        try:
            vectorizer = TfidfVectorizer(stop_words="english")
            vectors = vectorizer.fit_transform(questions)
            similarity = cosine_similarity(vectors)

            found = False
            for i in range(len(questions)):
                for j in range(i + 1, len(questions)):
                    score = similarity[i][j]
                    if score >= 0.50:
                        found = True
                        st.info(
                            f"Question {i + 1} and Question {j + 1} "
                            f"are similar ({score * 100:.1f}%)."
                        )

            if not found:
                st.success("No highly similar questions detected.")

        except ValueError:
            st.info("Not enough meaningful text for similarity analysis.")
    else:
        st.info("At least two questions are required for similarity analysis.")

    # CSV download
    st.divider()
    st.markdown("## 📥 Download Analysis Report")

    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Analysis as CSV",
        data=csv_data,
        file_name="QuestionIQ_Report.csv",
        mime="text/csv",
        use_container_width=True
    )


# =========================================================
# FOOTER
# =========================================================
st.divider()
st.markdown(
    '<div class="footer">QuestionIQ | AI-Powered Question Paper Analyzer</div>',
    unsafe_allow_html=True
)

