
import streamlit as st
import pandas as pd
import re
import matplotlib.pyplot as plt

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="QuestionIQ",
    page_icon="📚",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f8f9fc;
}
h1 {
    color: #5535a5;
}
.stButton button {
    border-radius: 10px;
    font-weight: bold;
}
[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #eeeeee;
}
</style>
""")

st.title("📚 QuestionIQ")
st.markdown("### Intelligent Question Paper Analyzer")
st.caption("Analyze • Classify • Discover • Understand")

st.write(
    "Analyze question papers, identify topics, "
    "detect similar questions and estimate difficulty."
)

# ---------------- TOPIC KEYWORDS ----------------

topics = {
    "NLP": [
        "nlp", "natural language", "tokenization",
        "stemming", "lemmatization", "parsing",
        "word sense", "speech recognition"
    ],

    "Machine Learning": [
        "machine learning", "classification",
        "regression", "knn", "svm", "decision tree",
        "clustering", "k-means", "random forest"
    ],

    "Deep Learning": [
        "neural network", "rnn", "cnn", "lstm",
        "perceptron", "deep learning", "backpropagation"
    ],

    "DBMS": [
        "database", "sql", "normalization",
        "primary key", "foreign key", "transaction",
        "joins", "relational"
    ],

    "Operating System": [
        "operating system", "process", "deadlock",
        "scheduling", "memory management",
        "file system", "banker's algorithm"
    ],

    "Data Structures": [
        "stack", "queue", "linked list", "tree",
        "graph", "sorting", "searching", "array"
    ]
}


# ---------------- PDF TEXT EXTRACTION ----------------

def extract_pdf(file):
    reader = PdfReader(file)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


# ---------------- QUESTION EXTRACTION ----------------


import re

def extract_questions(text):
    lines = text.split("\n")
    questions = []
    current_question = []

    # Detect numbered questions: 1. / 1) / Q1.
    pattern = re.compile(
        r"^(?:Q(?:uestion)?\s*)?(\d{1,2})[.)]\s*(.+)$",
        re.IGNORECASE
    )

    for line in lines:
        line = line.strip()

        if not line:
            continue

        match = pattern.match(line)

        if match:
            # Save previous question
            if current_question:
                questions.append(" ".join(current_question))

            # Start new question
            current_question = [match.group(2)]

        elif current_question:
            # Add wrapped lines to current question
            current_question.append(line)

    # Save last question
    if current_question:
        questions.append(" ".join(current_question))

    return [
        q.strip()
        for q in questions
        if len(q.strip()) > 5
    ]



# ---------------- TOPIC DETECTION ----------------

def detect_topic(question):

    question = question.lower()

    for topic, keywords in topics.items():

        for word in keywords:

            if word in question:
                return topic

    return "Other"


# ---------------- DIFFICULTY ESTIMATION ----------------

def detect_difficulty(question):

    question = question.lower()

    advanced_words = [
        "analyze", "evaluate", "derive",
        "compare", "justify", "architecture",
        "implementation"
    ]

    medium_words = [
        "explain", "differentiate",
        "describe", "discuss", "working"
    ]

    if any(word in question for word in advanced_words):
        return "Advanced"

    elif any(word in question for word in medium_words):
        return "Medium"

    else:
        return "Basic"


# ---------------- QUESTION TYPE ----------------

def detect_type(question):

    question = question.lower()

    long_words = [
        "explain in detail", "discuss",
        "elaborate", "architecture",
        "describe in detail"
    ]

    if any(word in question for word in long_words):
        return "Long Answer"

    elif question.startswith(("what", "define", "list", "name")):
        return "Short Answer"

    else:
        return "Descriptive"


# ---------------- MAIN INPUT ----------------

st.divider()

st.header("📄 Upload or Paste Question Paper")

uploaded_file = st.file_uploader(
    "Upload a PDF question paper",
    type=["pdf"]
)

question_text = st.text_area(
    "Or paste your question paper here",
    height=200,
    placeholder="1. What is Natural Language Processing?\n2. Explain tokenization in NLP."
)

analyze = st.button(
    "🚀 Analyze Question Paper",
    type="primary",
    use_container_width=True
)


# ---------------- ANALYSIS ----------------

if analyze:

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
                "Please select a PDF file or paste your questions."
            )
            st.stop()

    questions = extract_questions(text)

    if not questions:
        st.error("No numbered questions detected in the input.")
        st.stop()

    # Keep your existing code below this point


        else:

            results = []

            for q in questions:

                results.append({
                    "Question": q,
                    "Topic": detect_topic(q),
                    "Difficulty": detect_difficulty(q),
                    "Type": detect_type(q)
                })

            df = pd.DataFrame(results)

            st.success("Question paper analyzed successfully!")

            # -------- SUMMARY --------

            st.header("📊 Analysis Overview")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Questions", len(df))

            col2.metric(
                "Topics Identified",
                df["Topic"].nunique()
            )

            col3.metric(
                "Advanced Questions",
                (df["Difficulty"] == "Advanced").sum()
            )

            # -------- QUESTION TABLE --------

            st.header("📝 Extracted Questions")

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            # -------- TOPIC GRAPH --------

            st.header("📈 Topic Distribution")

            topic_count = df["Topic"].value_counts()

            st.bar_chart(topic_count)

            # -------- DIFFICULTY GRAPH --------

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

            # -------- SIMILAR QUESTION DETECTION --------

            st.header("🔍 Similar Question Detection")

            if len(questions) >= 2:

                vectorizer = TfidfVectorizer(
                    stop_words="english"
                )

                try:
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
                        st.success("No highly similar questions detected.")

                except ValueError:
                    st.info("Not enough meaningful text for similarity analysis.")

            else:
                st.info("At least two questions are required.")

            # -------- DOWNLOAD REPORT --------

            st.header("📥 Download Analysis")

            csv = df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Analysis as CSV",
                data=csv,
                file_name="QuestionIQ_Report.csv",
                mime="text/csv"
            )

st.divider()

st.caption("QuestionIQ | NLP Mini Project")
