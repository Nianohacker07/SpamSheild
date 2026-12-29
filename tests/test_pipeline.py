"""Automated tests for SpamShield NLP preprocessing, classifiers, and Flask API."""

from io import BytesIO

import pytest

from src.classifier import RuleBasedSpamClassifier, explain_message_prediction
from src.input_handler import (
    parse_batch_messages,
    parse_uploaded_messages,
    validate_user_message,
)
from src.preprocessor import preprocess_step_by_step, preprocess_text


def test_input_validation():
    assert validate_user_message("  hello world  ") == "hello world"
    with pytest.raises(ValueError):
        validate_user_message("   ")
    assert parse_batch_messages("line 1\n\nline 2\n") == ["line 1", "line 2"]


def test_preprocessing_steps():
    msg = "Congratulations! Win $1,000 FREE at http://example.com!"
    steps = preprocess_step_by_step(msg)
    assert "urltoken" in steps["tokens"]
    assert "numtoken" in steps["tokens"]
    assert "at" not in steps["without_stopwords"]
    assert "congratul" in steps["stemmed"]
    assert "congratulation" in steps["lemmatized"]
    assert steps["signals"]["url_count"] == 1
    assert steps["signals"]["currency_count"] == 1
    assert preprocess_text(msg, method="lemmatize") == steps["final_text"]


def test_rule_based_classifier():
    clf = RuleBasedSpamClassifier(threshold=2.0)
    preds = clf.predict([
        "URGENT! Win FREE $500 cash prize click http://promo.biz !!",
        "Hi, let's meet at the library at 4pm.",
    ])
    assert list(preds) == [1, 0]


def test_parse_uploaded_messages():
    assert parse_uploaded_messages("messages.txt", b" first message \n\nsecond message") == [
        "first message",
        "second message",
    ]
    assert parse_uploaded_messages(
        "messages.csv",
        b"label,message\nham,\"See you at 4, thanks\"\nspam,account notice",
    ) == ["See you at 4, thanks", "account notice"]
    assert parse_uploaded_messages("plain.csv", b"first row\nsecond row") == [
        "first row",
        "second row",
    ]
    with pytest.raises(ValueError, match="message, text"):
        parse_uploaded_messages("unsupported.csv", b"label,subject\nham,hello")


def test_flask_endpoints():
    from app import app

    client = app.test_client()
    home = client.get("/")
    assert home.status_code == 200
    html = home.get_data(as_text=True)
    assert "SpamShield" in html
    assert "Mahnoor" not in html

    pred_resp = client.post(
        "/api/predict",
        json={"message": "Claim your FREE $1,000 cash prize now!", "model": "Support Vector Machine (SVM)"},
    )
    assert pred_resp.status_code == 200
    data = pred_resp.get_json()
    assert data["is_spam"] is True
    assert len(data["model_scores"]) == 4
    assert len(data["token_contributions"]) > 0
    assert data["word_weights"]
    assert all(
        "Claim your FREE $1,000 cash prize now!"[item["start"] : item["end"]]
        == item["text"]
        for item in data["word_weights"]
    )

    batch_resp = client.post(
        "/api/batch",
        json={"messages": "Win FREE cash now!\nSee you in class tomorrow."},
    )
    assert batch_resp.status_code == 200
    bdata = batch_resp.get_json()
    assert bdata["total"] == 2

    for filename, content in (
        ("messages.txt", b"Claim your parcel today\nSee you after class"),
        ("messages.csv", b"message\nClaim your parcel today\nSee you after class"),
    ):
        file_resp = client.post(
            "/api/batch-file",
            data={
                "model": "Support Vector Machine (SVM)",
                "file": (BytesIO(content), filename),
            },
            content_type="multipart/form-data",
        )
        assert file_resp.status_code == 200
        file_data = file_resp.get_json()
        assert file_data["total"] == 2
        assert all(0 <= item["confidence_percent"] <= 100 for item in file_data["items"])


def test_rule_based_vs_svm_challenge_examples():
    from app import CHALLENGE_EXAMPLES, PIPELINE_RESULTS

    vectorizer = PIPELINE_RESULTS["vectorizer"]
    models = PIPELINE_RESULTS["models"]
    svm = models["Support Vector Machine (SVM)"]
    rule = models["Rule-Based (Dictionary)"]

    for challenge in CHALLENGE_EXAMPLES:
        assert list(rule.predict([challenge["text"]])) == [0]
        features = vectorizer.transform(
            [preprocess_text(challenge["text"], method="lemmatize")]
        )
        assert list(svm.predict(features)) == [1]
        explanation = explain_message_prediction(
            challenge["text"],
            vectorizer,
            models,
            "Support Vector Machine (SVM)",
        )
        expected_impact = float(features.dot(svm.coef_.T)[0, 0])
        assert sum(item["weight"] for item in explanation["word_weights"]) == pytest.approx(
            expected_impact,
            abs=1e-5,
        )
