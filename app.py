
import streamlit as st
import pandas as pd
import re

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="QuestionIQ",
    page_icon="📚",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #f7f8fc;
}

h1 {
    color: #5535a5;
    font-weight: 800;
}

h2, h3 {
    color: #29243d;
}

.stButton button {
    border-radius: 10px;
    font-weight: bold;
    height: 45px;
}

[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #eeeeee;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 2. HEADER
# =====================================================

st.title("📚 QuestionIQ")

st.markdown("### Intelligent Question Paper Analyzer")

st.caption("Analyze • Classify • Discover • Understand")

st.write(
    "Upload your question paper or paste questions to "
    "identify topics, estimate difficulty and discover "
    "similar questions automatically."
)

st.divider()


# =====================================================
# 3. TOPIC KEYWORDS
# =====================================================

topics = {

    "NLP": [
        "natural language processing",
        "nlp",
        "natural language",
        "corpus",
        "document",
        "tokenization",
        "tokenisation",
        "tokens",
        "stemming",
        "lemmatization",
        "lemmatisation",
        "stop words",
        "stopword",
        "n-gram",
        "ngram",
        "unigram",
        "bigram",
        "trigram",
        "language model",
        "pos tagging",
        "part-of-speech",
        "parse tree",
        "syntactic parsing",
        "constituency parsing",
        "dependency parsing",
        "context-free grammar",
        "cfg",
        "pcfg",
        "word sense disambiguation",
        "wsd",
        "named entity recognition",
        "ner",
        "sentiment analysis",
        "machine translation",
        "bag of words",
        "text classification",
        "text summarization",
        "text preprocessing",
        "speech recognition",
        "speech processing",
        "nlp pipeline",
        "human language",
        "word embedding",
        "word embeddings",
        "tf-idf",
        "tfidf",
        "lexical analysis",
        "semantic analysis",
        "syntactic analysis",
        "language translation",
        "parsing in nlp",
        "morphological analysis",
        "natural language understanding",
        "natural language generation"
    ],

    "Machine Learning": [
        "machine learning",
        "supervised learning",
        "unsupervised learning",
        "classification algorithm",
        "regression",
        "random forest",
        "decision tree",
        "support vector machine",
        "svm",
        "knn",
        "k-nearest neighbor",
        "clustering",
        "k-means",
        "naive bayes",
        "linear regression",
        "logistic regression",
        "gradient boosting"
    ],

    "Deep Learning": [
        "deep learning",
        "neural network",
        "cnn",
        "rnn",
        "lstm",
        "perceptron",
        "backpropagation",
        "convolutional neural network",
        "recurrent neural network",
        "activation function",
        "dropout",
        "epoch"
    ],

    "DBMS": [
        "database",
        "sql",
        "normalization",
        "primary key",
        "foreign key",
        "transaction",
        "joins",
        "relational database",
        "acid properties",
        "database management"
    ],

    "Operating System": [
        "operating system",
        "deadlock",
        "process scheduling",
        "cpu scheduling",
        "memory management",
        "file system",
        "banker's algorithm",
        "page replacement",
        "semaphore",
        "process synchronization"
    ],

    "Data Structures": [
        "stack",
        "queue",
        "linked list",
        "binary tree",
        "graph traversal",
        "sorting algorithm",
        "searching algorithm",
        "array",
        "hashing",
        "binary search tree"
    ]
}


# =====================================================
# 4. PDF TEXT EXTRACTION
# =====================================================

def extract_pdf(file):

    reader = PdfReader(file)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# =====================================================
# 5. QUESTION EXTRACTION
# =====================================================

def extract_questions(text):

    questions = []

    current_question = []

    # Support 1. / 1) / Q1. / Q.1 / Question 1.
    pattern = re.compile(
        r"^(?:Q(?:uestion)?\.?\s*)?(\d{1,2})\s*[.)]\s*(.+)$",
        re.IGNORECASE
    )

    # Handle PDFs where multiple numbered questions
    # appear on the same extracted text line.
    text = re.sub(
        r"(?<!\S)((?:Q(?:uestion)?\.?\s*)?\d{1,2}\s*[.)]\s+)",
        r"\n\1",
        text,
        flags=re.IGNORECASE
    )

    ignored_starts = (
        "section ",
        "instructions",
        "instruction:",
        "answer all",
        "attempt all",
        "attempt any",
        "maximum marks",
        "max marks",
        "time:",
        "note:",
        "all questions"
    )

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        # Ignore paper instructions and section headings
        if line.lower().startswith(ignored_starts):

            if current_question:
                questions.append(" ".join(current_question))
                current_question = []

            continue

        match = pattern.match(line)

        if match:

            new_question = match.group(2).strip()

            # Ignore numbered instructions
            if new_question.lower().startswith(ignored_starts):
                continue

            if current_question:

                questions.append(
                    " ".join(current_question)
                )

            current_question = [new_question]

        elif current_question:

            current_question.append(line)

    if current_question:

        questions.append(" ".join(current_question))

    # Clean extracted questions
    cleaned_questions = []

    for q in questions:

        q = re.sub(r"\s+", " ", q).strip()

        q = re.sub(r"\s*-\s*SECTION [A-Z].*$", "", q,
                   flags=re.IGNORECASE)

        if len(q) > 5:
            cleaned_questions.append(q)

    return cleaned_questions


# =====================================================
# 6. TOPIC DETECTION
# =====================================================

def detect_topic(question):

    q = question.lower()

    # NLP is checked first because NLP terms such as
    # parsing and parse trees can overlap with other topics.

    for topic, keywords in topics.items():

        for keyword in keywords:

            # Use word boundaries for short terms such as
            # NLP, NER, SVM, CNN and CFG.
            if re.fullmatch(r"[a-z0-9-]+", keyword):

                if re.search(
                    r"\b" + re.escape(keyword) + r"\b",
                    q
                ):
                    return topic

            elif keyword in q:

                return topic

    return "Other"


# =====================================================
# 7. DIFFICULTY ESTIMATION
# =====================================================

def detect_difficulty(question):

    q = question.lower()

    advanced_words = [
        "analyze",
        "analyse",
        "evaluate",
        "derive",
        "justify",
        "architecture",
        "critically examine",
        "design",
        "optimize",
        "optimise"
    ]

    medium_words = [
        "explain",
        "differentiate",
        "describe",
        "discuss",
        "compare",
        "illustrate",
        "working",
        "demonstrate"
    ]

    if any(word in q for word in advanced_words):

        return "Advanced"

    elif any(word in q for word in medium_words):

        return "Medium"

    return "Basic"


# =====================================================
# 8. QUESTION TYPE DETECTION
# =====================================================

def detect_type(question):

    q = question.lower().strip()

    long_words = [
        "explain in detail",
        "discuss in detail",
        "elaborate",
        "architecture",
        "critically examine",
        "major challenges",
        "describe in detail"
    ]

    short_starts = (
        "what is",
        "what are",
        "define",
        "list",
        "name",
        "state",
        "give",
        "mention"
    )

    if any(word in q for word in long_words):

        return "Long Answer"

    elif q.startswith(short_starts):

        return "Short Answer"

    elif any(
        word in q
        for word in ["discuss", "differentiate", "explain"]
    ):

        return "Descriptive"

    return "Descriptive"


# =====================================================
# 9. INPUT SECTION
# =====================================================

st.header("📄 Upload or Paste Question Paper")

uploaded_file = st.file_uploader(
    "Upload a PDF question paper",
    type=["pdf"]
)

question_text = st.text_area(
    "Or paste your question paper here",
    height=200,
    placeholder=(
        "1. What is Natural Language Processing?\n"
        "2. Explain tokenization in NLP.\n"
        "3. What is stemming?"
    )
)

analyze = st.button(
    "🚀 Analyze Question Paper",
    type="primary",
    use_container_width=True
)


# =====================================================
# 10. MAIN ANALYSIS
# =====================================================

if analyze:

    # -------- INPUT VALIDATION --------

    if uploaded_file is not None:

        try:

            uploaded_file.seek(0)

            text = extract_pdf(uploaded_file)

            if not text.strip():

                st.error(
                    "PDF uploaded, but no readable text found. "
                    "Please use a text-based PDF."
                )

                st.stop()

        except Exception as e:

            st.error(f"PDF reading error: {e}")

            st.stop()

    else:

        text = question_text

        if not text.strip():

            st.warning(
                "Please upload a PDF or enter some text."
            )

            st.stop()

    # -------- EXTRACT QUESTIONS --------

    questions = extract_questions(text)

    if not questions:

        st.error(
            "No numbered questions detected. "
            "Please check your PDF or enter numbered questions."
        )

        st.stop()

    # -------- CLASSIFICATION --------

    results = []

    for q in questions:

        results.append({

            "Question": q,

            "Topic": detect_topic(q),

            "Difficulty": detect_difficulty(q),

            "Type": detect_type(q)

        })

    df = pd.DataFrame(results)

    st.success(
        f"Successfully analyzed {len(df)} questions!"
    )


    # =================================================
    # 11. DASHBOARD STATISTICS
    # =================================================

    st.divider()

    st.header("📊 Analysis Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Questions",
        len(df)
    )

    col2.metric(
        "Topics Identified",
        df["Topic"].nunique()
    )

    col3.metric(
        "Advanced Questions",
        (df["Difficulty"] == "Advanced").sum()
    )

    col4.metric(
        "NLP Questions",
        (df["Topic"] == "NLP").sum()
    )


    # =================================================
    # 12. QUESTION TABLE
    # =================================================

    st.divider()

    st.header("📝 Extracted Questions")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


    # =================================================
    # 13. TOPIC DISTRIBUTION
    # =================================================

    st.divider()

    st.header("📈 Topic Distribution")

    topic_count = df["Topic"].value_counts()

    st.bar_chart(topic_count)

    st.write("Topic-wise question count:")

    st.dataframe(
        topic_count.rename("Number of Questions"),
        use_container_width=True
    )


    # =================================================
    # 14. DIFFICULTY DISTRIBUTION
    # =================================================

    st.divider()

    st.header("🎯 Difficulty Distribution")

    difficulty_count = (

        df["Difficulty"]

        .value_counts()

        .reindex(
            ["Basic", "Medium", "Advanced"],
            fill_value=0
        )
    )

    st.bar_chart(difficulty_count)


    # =================================================
    # 15. QUESTION TYPE DISTRIBUTION
    # =================================================

    st.divider()

    st.header("📚 Question Type Distribution")

    type_count = df["Type"].value_counts()

    st.bar_chart(type_count)


    # =================================================
    # 16. SIMILAR QUESTION DETECTION
    # =================================================

    st.divider()

    st.header("🔍 Similar Question Detection")

    if len(questions) >= 2:

        try:

            vectorizer = TfidfVectorizer(
                stop_words="english"
            )

            vectors = vectorizer.fit_transform(questions)

            similarity = cosine_similarity(vectors)

            found = False

            for i in range(len(questions)):

                for j in range(i + 1, len(questions)):

                    score = similarity[i][j]

                    if score >= 0.50:

                        found = True

                        st.info(
                            f"Question {i+1} and Question {j+1} "
                            f"are similar ({score*100:.1f}%)"
                        )

            if not found:

                st.success(
                    "No highly similar questions detected."
                )

        except ValueError:

            st.info(
                "Not enough meaningful text for similarity analysis."
            )

    else:

        st.info(
            "At least two questions are required."
        )


    # =================================================
    # 17. DOWNLOAD REPORT
    # =================================================

    st.divider()

    st.header("📥 Download Analysis Report")

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Analysis as CSV",
        data=csv,
        file_name="QuestionIQ_Report.csv",
        mime="text/csv",
        use_container_width=True
    )


# =====================================================
# 18. FOOTER
# =====================================================

st.divider()

st.caption(
    "QuestionIQ | AI-Powered NLP Question Paper Analyzer"
)
