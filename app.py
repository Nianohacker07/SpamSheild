"""
app.py
------
SpamShield — Interactive Web GUI built with Flask.
Provides:
  - Live single-message classification, exact word-weight highlighting, and charts
  - Text batch checks and uploaded TXT/CSV classification with report-ready scores
  - Support for all 4 classifiers: SVM, Logistic Regression, Naive Bayes, Rule-Based
  - A Rule-Based vs. ML challenge, NLTK breakdown, and unigram/bigram comparisons
  - Interactive confusion matrices, 5-fold CV benchmark, and vocabulary explorer
"""

from pathlib import Path
from flask import Flask, jsonify, render_template, request, send_from_directory

from src.classifier import (
    explain_message_prediction,
    load_or_train_pipeline,
    predict_message,
)
from src.input_handler import (
    get_dataset_summary,
    load_spam_dataset,
    parse_batch_messages,
    parse_uploaded_messages,
    validate_user_message,
)
from src.output_generator import save_all_visualizations


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "spam.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
CACHE_PATH = OUTPUT_DIR / "pipeline_cache.joblib"
MAX_UPLOAD_MESSAGES = 5000

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# Load dataset, load/train cached pipeline, and ensure evaluation charts exist
DATASET_DF = load_spam_dataset(DATA_PATH)
DATASET_SUMMARY = get_dataset_summary(DATASET_DF)
PIPELINE_RESULTS = load_or_train_pipeline(DATASET_DF, DATA_PATH, CACHE_PATH)
save_all_visualizations(DATASET_DF, PIPELINE_RESULTS, OUTPUT_DIR)

TOP_SPAM_20 = PIPELINE_RESULTS["top_spam_terms"].head(20).to_dict(orient="records")
TOP_HAM_20 = PIPELINE_RESULTS["top_ham_terms"].head(20).to_dict(orient="records")
CONFUSION_MATRICES_JSON = {
    name: cm.tolist() for name, cm in PIPELINE_RESULTS["confusion_matrices"].items()
}

SAMPLE_EXAMPLES = [
    {
        "title": "Prize Scam (Spam)",
        "text": "Congratulations! You have won a FREE $1,000 gift card. Click http://claim-now.biz to claim!",
    },
    {
        "title": "Urgent Phone Scam (Spam)",
        "text": "URGENT! Your mobile number has been selected for a cash prize. Call 09061701461 now!",
    },
    {
        "title": "Study Meetup (Ham)",
        "text": "Hey, are we still meeting at the library around 4 PM to finalize our NLP slides?",
    },
    {
        "title": "Assignment Reminder (Ham)",
        "text": "Please send me the updated assignment PDF before tonight's deadline. Thanks!",
    },
]

CHALLENGE_EXAMPLES = [
    {
        "title": "Account Access Notice",
        "category": "Phishing",
        "text": "Your account statement has a pending access review. Sign in to the customer portal and confirm the billing profile before service is interrupted.",
    },
    {
        "title": "Home Repayment Offer",
        "category": "Loan",
        "text": "Borrow up to 125 percent of your home's value. A short online questionnaire shows the revised payment and terms.",
    },
    {
        "title": "Unredeemed Mobile Points",
        "category": "Prize",
        "text": "Your account statement shows 800 unredeemed loyalty points. Call 08012345678 with identifier code 40533 before the record expires.",
    },
]


@app.route("/")
def index():
    """Render the SpamShield interactive web dashboard."""
    metrics_records = PIPELINE_RESULTS["metrics_df"].to_dict(orient="records")
    cv_records = PIPELINE_RESULTS["cv_df"].to_dict(orient="records")
    model_names = list(PIPELINE_RESULTS["models"].keys())

    dashboard_data = {
        "bestModel": PIPELINE_RESULTS["best_model_name"],
        "metrics": metrics_records,
        "cvResults": cv_records,
        "confusionMatrices": CONFUSION_MATRICES_JSON,
        "topSpamTerms": TOP_SPAM_20,
        "topHamTerms": TOP_HAM_20,
        "datasetSummary": DATASET_SUMMARY,
    }

    return render_template(
        "index.html",
        summary=DATASET_SUMMARY,
        metrics=metrics_records,
        cv_records=cv_records,
        best_model=PIPELINE_RESULTS["best_model_name"],
        model_names=model_names,
        samples=SAMPLE_EXAMPLES,
        challenges=CHALLENGE_EXAMPLES,
        dashboard_data=dashboard_data,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Classify a typed message and return reactive chart data + NLTK steps."""
    payload = request.get_json(silent=True) or {}
    raw_message = payload.get("message", "")
    selected_model = payload.get("model", PIPELINE_RESULTS["best_model_name"])

    try:
        clean_input = validate_user_message(raw_message)
    except (TypeError, ValueError) as err:
        return jsonify({"error": str(err)}), 400

    models = PIPELINE_RESULTS["models"]
    if selected_model not in models:
        selected_model = PIPELINE_RESULTS["best_model_name"]

    vectorizer = PIPELINE_RESULTS["vectorizer"]
    prediction = predict_message(clean_input, vectorizer, models[selected_model])
    explanation = explain_message_prediction(
        clean_input, vectorizer, models, selected_model
    )
    steps = explanation["steps"]

    return jsonify(
        {
            "model_used": selected_model,
            "predicted_label": prediction["predicted_label"],
            "is_spam": prediction["predicted_class"] == 1,
            "score": prediction["score"],
            "model_scores": explanation["model_scores"],
            "token_contributions": explanation["token_contributions"],
            "word_weights": explanation["word_weights"],
            "steps": {
                "raw": steps["raw"],
                "cleaned": steps["cleaned"],
                "tokens": steps["tokens"],
                "without_stopwords": steps["without_stopwords"],
                "stemmed": steps["stemmed"],
                "lemmatized": steps["lemmatized"],
                "final_text": steps["final_text"],
                "signals": steps["signals"],
            },
        }
    )


@app.route("/api/batch", methods=["POST"])
def api_batch():
    """Classify multiple newline-separated messages at once."""
    payload = request.get_json(silent=True) or {}
    raw_block = payload.get("messages", "")
    selected_model = payload.get("model", PIPELINE_RESULTS["best_model_name"])

    try:
        lines = parse_batch_messages(raw_block)
    except (TypeError, ValueError) as err:
        return jsonify({"error": str(err)}), 400
    if len(lines) > 50:
        return jsonify({"error": "Typed batch checks support up to 50 messages."}), 400

    models = PIPELINE_RESULTS["models"]
    if selected_model not in models:
        selected_model = PIPELINE_RESULTS["best_model_name"]

    vectorizer = PIPELINE_RESULTS["vectorizer"]
    items = []
    for msg in lines:
        pred = predict_message(msg, vectorizer, models[selected_model])
        expl = explain_message_prediction(msg, vectorizer, models, selected_model)
        active = next((m for m in expl["model_scores"] if m["model"] == selected_model), None)
        spam_percent = active["spam_percent"] if active else pred["spam_percent"]
        items.append(
            {
                "message": msg,
                "predicted_label": pred["predicted_label"],
                "is_spam": pred["predicted_class"] == 1,
                "score": pred["score"],
                "spam_percent": spam_percent,
                "confidence_percent": round(
                    spam_percent
                    if pred["predicted_class"] == 1
                    else 100.0 - spam_percent,
                    2,
                ),
            }
        )

    spam_count = sum(1 for it in items if it["is_spam"])
    return jsonify(
        {
            "model_used": selected_model,
            "total": len(items),
            "spam_count": spam_count,
            "ham_count": len(items) - spam_count,
            "items": items,
        }
    )


@app.route("/api/batch-file", methods=["POST"])
def api_batch_file():
    """Classify all non-empty messages in an uploaded UTF-8 TXT or CSV file."""
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return jsonify({"error": "Choose a .txt or .csv file to scan."}), 400

    try:
        messages = parse_uploaded_messages(upload.filename, upload.read())
    except (TypeError, ValueError) as err:
        return jsonify({"error": str(err)}), 400
    if len(messages) > MAX_UPLOAD_MESSAGES:
        return jsonify(
            {
                "error": (
                    f"Uploads can contain up to {MAX_UPLOAD_MESSAGES:,} non-empty messages."
                )
            }
        ), 400

    selected_model = request.form.get(
        "model", PIPELINE_RESULTS["best_model_name"]
    )
    models = PIPELINE_RESULTS["models"]
    if selected_model not in models:
        selected_model = PIPELINE_RESULTS["best_model_name"]

    vectorizer = PIPELINE_RESULTS["vectorizer"]
    items = []
    for message in messages:
        prediction = predict_message(message, vectorizer, models[selected_model])
        items.append(
            {
                "message": message,
                "predicted_label": prediction["predicted_label"],
                "is_spam": prediction["predicted_class"] == 1,
                "score": prediction["score"],
                "spam_percent": prediction["spam_percent"],
                "confidence_percent": prediction["confidence_percent"],
            }
        )

    spam_count = sum(1 for item in items if item["is_spam"])
    return jsonify(
        {
            "model_used": selected_model,
            "total": len(items),
            "spam_count": spam_count,
            "ham_count": len(items) - spam_count,
            "items": items,
        }
    )


@app.errorhandler(413)
def handle_upload_too_large(error):
    """Return a clear API error when an upload exceeds Flask's request limit."""
    return (
        jsonify({"error": "The uploaded file exceeds the 5 MB size limit."}),
        error.code,
    )


@app.route("/charts/<path:filename>")
def serve_chart(filename: str):
    """Serve saved PNG charts from the outputs directory."""
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    print("Starting SpamShield Web GUI at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
