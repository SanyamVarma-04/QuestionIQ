
from django.shortcuts import render
from pypdf import PdfReader
import re
import csv
from django.http import HttpResponse


# 1. Extract questions from PDF

def extract_questions(text):
    questions = []
    current_question = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        # Ignore section headings and instructions
        if re.match(r'^(section\s+[a-z]|instructions?:|end of)', line, re.I):
            if current_question:
                questions.append(" ".join(current_question))
                current_question = []
            continue

        # Detect numbered questions: 1. / 1) / Q1.
        match = re.match(
            r'^(?:Q(?:uestion)?\s*)?(\d{1,2})\s*[.)]\s*(.+)$',
            line,
            re.I
        )

        if match:
            if current_question:
                questions.append(" ".join(current_question))

            current_question = [match.group(2)]

        elif current_question:
            current_question.append(line)

    if current_question:
        questions.append(" ".join(current_question))

    return [
        re.sub(r'\s+', ' ', q).strip()
        for q in questions
        if len(q.strip()) > 5
    ]

# 2. Detect topic
def detect_topic(question):
    q = question.lower()

    topics = {
        "NLP": [
            "tokenization", "stop word", "stopword",
            "stemming", "lemmatization", "language processing",
            "natural language", "sentiment analysis",
            "named entity", "n-gram", "word sense"
        ],
        "Machine Learning": [
            "machine learning", "supervised learning",
            "unsupervised learning", "classification",
            "regression", "clustering", "decision tree",
            "random forest", "svm", "knn"
        ],
        "Deep Learning": [
            "neural network", "cnn", "rnn",
            "deep learning", "perceptron"
        ],
        "DBMS": ["database", "sql", "normalization", "transaction"],
        "Operating System": [
            "operating system", "process", "deadlock", "scheduling"
        ],
        "Data Structures": [
            "stack", "queue", "linked list", "tree", "graph"
        ]
    }

    for topic, keywords in topics.items():
        if any(word in q for word in keywords):
            return topic

    return "Other"

# 3. Detect difficulty
def detect_difficulty(question):

    q = question.lower()

    advanced_words = [
        "analyze", "evaluate", "justify",
        "compare", "differentiate", "derive"
    ]

    medium_words = [
        "explain", "describe", "discuss",
        "implement", "illustrate"
    ]

    if any(word in q for word in advanced_words):
        return "Advanced"

    if any(word in q for word in medium_words):
        return "Medium"

    return "Basic"


# 4. Detect question type
def detect_type(question):

    q = question.lower()

    if any(word in q for word in ["explain", "discuss", "describe", "differentiate"]):
        return "Long"

    if any(word in q for word in ["define", "what is", "list", "state"]):
        return "Short"

    return "Descriptive"


# 5. Main Django view
def home(request):

    results = []
    error = ""

    if request.method == "POST":

        pdf_file = request.FILES.get("pdf_file")

        if not pdf_file:
            error = "Please upload a PDF file."

        elif not pdf_file.name.lower().endswith(".pdf"):
            error = "Only PDF files are allowed."

        else:
            try:
                reader = PdfReader(pdf_file)

                text = ""

                for page in reader.pages:
                    text += page.extract_text() or ""
                    text += "\n"

                if not text.strip():
                    error = "No readable text found. Please upload a text-based PDF."

                else:
                    questions = extract_questions(text)

                    for question in questions:
                        results.append({
                            "question": question,
                            "topic": detect_topic(question),
                            "difficulty": detect_difficulty(question),
                            "type": detect_type(question)
                        })
                    request.session["questions"] = results

                    if not results:
                        error = "No questions detected. Please try another PDF."

            except Exception as e:
                error = f"PDF processing failed: {str(e)}"

    return render(request, "analyzer/index.html", {
        "results": results,
        "error": error,
    }
    )
    # request.session["questions"] = results
    
def download_csv(request):
    questions = request.session.get("questions", [])

    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = (
        'attachment; filename="QuestionIQ_Results.csv"'
    )

    writer = csv.writer(response)

    writer.writerow([
        "Question", "Topic", "Difficulty", "Type"
    ])

    for item in questions:
        writer.writerow([
            item["question"],
            item["topic"],
            item["difficulty"],
            item["type"]
        ])

    return response