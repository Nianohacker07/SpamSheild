"""
classifier.py
-------------
Stage 3 of the SpamShield NLP Pipeline: Processing Logic.
Implements and compares four approaches referenced in the project brief:
  1. Rule-Based / Dictionary Classifier (interpretable heuristic baseline)
  2. Multinomial Naive Bayes
  3. Logistic Regression
  4. Support Vector Machine (LinearSVC)
Also performs 5-Fold Stratified Cross-Validation, computes full classification
metrics, extracts top Spam/Ham keywords, and provides per-token explanations.
"""

from pathlib import Path
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.input_handler import INT_TO_LABEL
from src.preprocessor import (
    extract_structural_signals,
    preprocess_step_by_step,
    preprocess_text,
)


class RuleBasedSpamClassifier:
    """Interpretable Dictionary & Heuristic Baseline Classifier.

    Scores each raw message using curated spam trigger keywords, URL/currency
    presence, excessive exclamation marks, and uppercase character ratio.
    """

    def __init__(self, threshold: float = 2.0):
        self.threshold = threshold

    def score_message(self, raw_text: str) -> tuple[float, list[dict]]:
        """Compute an additive rule score and breakdown of triggered rules."""
        sig = extract_structural_signals(raw_text)
        score = 0.0
        reasons = []

        if sig["matched_triggers"]:
            pts = len(sig["matched_triggers"]) * 1.25
            score += pts
            reasons.append(
                {
                    "term": f"triggers ({', '.join(sig['matched_triggers'][:3])})",
                    "tfidf": 1.0,
                    "impact": round(pts, 3),
                    "direction": "spam",
                }
            )
        if sig["url_count"] > 0:
            pts = min(2.0, sig["url_count"] * 1.0)
            score += pts
            reasons.append(
                {"term": "url_present", "tfidf": 1.0, "impact": round(pts, 3), "direction": "spam"}
            )
        if sig["currency_count"] > 0:
            pts = 1.0
            score += pts
            reasons.append(
                {"term": "currency_symbol", "tfidf": 1.0, "impact": pts, "direction": "spam"}
            )
        if sig["exclamation_count"] >= 2:
            pts = 0.75
            score += pts
            reasons.append(
                {"term": "multiple_!", "tfidf": 1.0, "impact": pts, "direction": "spam"}
            )
        if sig["uppercase_ratio"] >= 0.30 and len(raw_text) >= 10:
            pts = 1.0
            score += pts
            reasons.append(
                {"term": "high_uppercase", "tfidf": 1.0, "impact": pts, "direction": "spam"}
            )

        if score == 0.0:
            reasons.append(
                {"term": "no_spam_rules_hit", "tfidf": 1.0, "impact": -1.5, "direction": "ham"}
            )

        return score, reasons

    def predict(self, raw_texts) -> np.ndarray:
        """Predict 1 (Spam) if rule score >= threshold, else 0 (Ham)."""
        preds = [1 if self.score_message(txt)[0] >= self.threshold else 0 for txt in raw_texts]
        return np.array(preds, dtype=int)

    def predict_proba(self, raw_texts) -> np.ndarray:
        """Map rule score smoothly to [0, 1] Ham/Spam probabilities."""
        probs = []
        for txt in raw_texts:
            s, _ = self.score_message(txt)
            p_spam = float(1.0 / (1.0 + np.exp(-(s - self.threshold))))
            probs.append([1.0 - p_spam, p_spam])
        return np.array(probs, dtype=float)


def build_ml_models() -> dict:
    """Create the three supervised ML classifiers compared on TF-IDF features."""
    return {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=5.0, random_state=42),
        "Support Vector Machine (SVM)": LinearSVC(C=1.0, random_state=42),
    }


def train_and_evaluate(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Preprocess messages, vectorize via TF-IDF, run CV, and evaluate all 4 models."""
    processed_texts = df["message"].apply(lambda m: preprocess_text(m, method="lemmatize"))
    raw_texts = df["message"]
    y = df["target"].values

    # Stratified train/test split preserves exact Ham vs Spam ratio
    idx_train, idx_test = train_test_split(
        np.arange(len(df)),
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    X_train_text = processed_texts.iloc[idx_train]
    X_test_text = processed_texts.iloc[idx_test]
    raw_test_text = raw_texts.iloc[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]

    # Convert lemmatized tokens into TF-IDF unigram + bigram vectors
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=50000, sublinear_tf=True
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    ml_models = build_ml_models()
    results_rows = []
    confusion_matrices = {}
    reports = {}
    trained_models = {}

    for name, model in ml_models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results_rows.append(_compute_metric_row(name, y_test, y_pred))
        confusion_matrices[name] = confusion_matrix(y_test, y_pred)
        reports[name] = classification_report(
            y_test, y_pred, target_names=["Ham", "Spam"], digits=4
        )
        trained_models[name] = model

    # Evaluate the Rule-Based / Dictionary Baseline on the exact same test split
    rule_model = RuleBasedSpamClassifier(threshold=2.0)
    y_rule_pred = rule_model.predict(raw_test_text)
    rule_name = "Rule-Based (Dictionary)"
    results_rows.append(_compute_metric_row(rule_name, y_test, y_rule_pred))
    confusion_matrices[rule_name] = confusion_matrix(y_test, y_rule_pred)
    reports[rule_name] = classification_report(
        y_test, y_rule_pred, target_names=["Ham", "Spam"], digits=4
    )
    trained_models[rule_name] = rule_model

    metrics_df = (
        pd.DataFrame(results_rows)
        .sort_values(by="F1-Score", ascending=False)
        .reset_index(drop=True)
    )

    # 5-Fold Stratified Cross-Validation on the 3 ML classifiers (using training set)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_rows = []
    for name, fresh_clf in build_ml_models().items():
        scores = cross_val_score(fresh_clf, X_train, y_train, cv=cv, scoring="f1", n_jobs=1)
        cv_rows.append(
            {
                "Model": name,
                "Mean_F1": round(float(scores.mean()) * 100, 2),
                "Std_F1": round(float(scores.std()) * 100, 2),
                "Fold_Scores": [round(float(s) * 100, 2) for s in scores],
            }
        )
    cv_df = pd.DataFrame(cv_rows).sort_values(by="Mean_F1", ascending=False).reset_index(drop=True)

    best_model_name = metrics_df.iloc[0]["Model"]
    top_spam_terms = extract_top_spam_terms(
        vectorizer, trained_models["Naive Bayes"], top_n=20
    )
    top_ham_terms = extract_top_ham_terms(
        vectorizer, trained_models["Naive Bayes"], top_n=20
    )

    return {
        "vectorizer": vectorizer,
        "models": trained_models,
        "metrics_df": metrics_df,
        "cv_df": cv_df,
        "best_model_name": best_model_name,
        "best_model": trained_models[best_model_name],
        "confusion_matrices": confusion_matrices,
        "reports": reports,
        "top_spam_terms": top_spam_terms,
        "top_ham_terms": top_ham_terms,
        "split_sizes": {"train": len(X_train_text), "test": len(X_test_text)},
    }


def _compute_metric_row(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_true, y_pred) * 100, 2),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0) * 100, 2),
        "Recall": round(recall_score(y_true, y_pred, zero_division=0) * 100, 2),
        "F1-Score": round(f1_score(y_true, y_pred, zero_division=0) * 100, 2),
    }


def extract_top_spam_terms(
    vectorizer: TfidfVectorizer,
    nb_model: MultinomialNB,
    top_n: int = 15,
) -> pd.DataFrame:
    """Identify words/phrases most strongly associated with Spam using Naive Bayes."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    spam_log_odds = nb_model.feature_log_prob_[1] - nb_model.feature_log_prob_[0]
    top_indices = np.argsort(spam_log_odds)[-top_n:][::-1]
    return pd.DataFrame(
        {
            "Term": feature_names[top_indices],
            "Spam_Log_Odds": np.round(spam_log_odds[top_indices], 3),
        }
    )


def extract_top_ham_terms(
    vectorizer: TfidfVectorizer,
    nb_model: MultinomialNB,
    top_n: int = 15,
) -> pd.DataFrame:
    """Identify words/phrases most strongly associated with Ham using Naive Bayes."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    ham_log_odds = nb_model.feature_log_prob_[0] - nb_model.feature_log_prob_[1]
    top_indices = np.argsort(ham_log_odds)[-top_n:][::-1]
    return pd.DataFrame(
        {
            "Term": feature_names[top_indices],
            "Ham_Log_Odds": np.round(ham_log_odds[top_indices], 3),
        }
    )


def _spam_likelihood_percent(model, features, raw_text: str) -> float:
    """Return a 0-100 Spam likelihood score for any model (ML or Rule-Based)."""
    if isinstance(model, RuleBasedSpamClassifier):
        return round(float(model.predict_proba([raw_text])[0][1]) * 100, 2)
    if hasattr(model, "predict_proba"):
        return round(float(model.predict_proba(features)[0][1]) * 100, 2)
    if hasattr(model, "decision_function"):
        margin = float(model.decision_function(features)[0])
        prob = 1.0 / (1.0 + np.exp(-margin * 2.0))
        return round(float(prob) * 100, 2)
    return 50.0


def predict_message(text: str, vectorizer: TfidfVectorizer, model) -> dict:
    """Predict whether a single message is Spam or Ham with interpretable details."""
    steps = preprocess_step_by_step(text)
    features = vectorizer.transform([steps["final_text"]])
    if isinstance(model, RuleBasedSpamClassifier):
        pred_class = int(model.predict([text])[0])
        rule_score, _ = model.score_message(text)
        score_label = f"rule score {rule_score:.2f} / {model.threshold:.1f}"
    else:
        pred_class = int(model.predict(features)[0])
        if hasattr(model, "predict_proba"):
            confidence = float(model.predict_proba(features)[0][pred_class]) * 100
            score_label = f"{confidence:.1f}% confidence"
        elif hasattr(model, "decision_function"):
            margin = float(model.decision_function(features)[0])
            score_label = f"decision margin {margin:+.2f}"
        else:
            score_label = "N/A"

    spam_percent = _spam_likelihood_percent(model, features, text)
    return {
        "raw_message": text,
        "preprocessed_tokens": steps["lemmatized"],
        "predicted_class": pred_class,
        "predicted_label": INT_TO_LABEL[pred_class],
        "score": score_label,
        "spam_percent": spam_percent,
        "confidence_percent": round(
            spam_percent if pred_class == 1 else 100.0 - spam_percent, 2
        ),
    }


def explain_message_prediction(
    text: str,
    vectorizer: TfidfVectorizer,
    models: dict,
    selected_model_name: str,
    max_tokens: int = 12,
) -> dict:
    """Return multi-model scores and per-token/rule contributions for a message."""
    steps = preprocess_step_by_step(text)
    features = vectorizer.transform([steps["final_text"]])

    model_scores = []
    for name, clf in models.items():
        if isinstance(clf, RuleBasedSpamClassifier):
            pred_class = int(clf.predict([text])[0])
        else:
            pred_class = int(clf.predict(features)[0])
        spam_pct = _spam_likelihood_percent(clf, features, text)
        model_scores.append(
            {
                "model": name,
                "predicted_label": INT_TO_LABEL[pred_class],
                "is_spam": pred_class == 1,
                "spam_percent": spam_pct,
                "ham_percent": round(100.0 - spam_pct, 2),
            }
        )

    active_model = models[selected_model_name]
    if isinstance(active_model, RuleBasedSpamClassifier):
        _, contributions = active_model.score_message(text)
    else:
        feature_names = vectorizer.get_feature_names_out()
        nonzero_cols = features.nonzero()[1]

        if hasattr(active_model, "coef_"):
            weights = active_model.coef_[0]
        elif hasattr(active_model, "feature_log_prob_"):
            weights = active_model.feature_log_prob_[1] - active_model.feature_log_prob_[0]
        else:
            weights = np.zeros(len(feature_names))

        contributions = []
        for col in nonzero_cols:
            tfidf_val = float(features[0, col])
            impact = round(tfidf_val * float(weights[col]), 4)
            contributions.append(
                {
                    "term": str(feature_names[col]),
                    "tfidf": round(tfidf_val, 3),
                    "impact": impact,
                    "direction": "spam" if impact >= 0 else "ham",
                }
            )
        contributions.sort(key=lambda item: abs(item["impact"]), reverse=True)

    return {
        "steps": steps,
        "model_scores": model_scores,
        "token_contributions": contributions[:max_tokens],
        "word_weights": get_word_weight_explanations(
            text, vectorizer, active_model, features
        ),
    }


def get_word_weight_explanations(
    text: str,
    vectorizer: TfidfVectorizer,
    model,
    features,
) -> list[dict]:
    """Map unigram feature impacts back to exact word spans in the raw message."""
    token_matches = list(
        re.finditer(
            r"https?://\S+|www\.\S+|\b[\w.-]+@[\w.-]+\.\w+\b|\b\d[\d,.]*\b|[A-Za-z]+",
            text,
            flags=re.IGNORECASE,
        )
    )
    normalized_tokens = []
    for match in token_matches:
        normalized = preprocess_text(match.group(), method="lemmatize").split()
        normalized_tokens.append(normalized[0] if len(normalized) == 1 else "")

    if isinstance(model, RuleBasedSpamClassifier):
        triggers = set(extract_structural_signals(text)["matched_triggers"])
        weights_by_feature = None
    elif hasattr(model, "coef_"):
        weights_by_feature = model.coef_[0]
        triggers = set()
    elif hasattr(model, "feature_log_prob_"):
        weights_by_feature = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        triggers = set()
    else:
        weights_by_feature = np.zeros(len(vectorizer.vocabulary_))
        triggers = set()

    token_weights = [0.0] * len(token_matches)
    normalized_sequence = [
        (index, token)
        for index, token in enumerate(normalized_tokens)
        if token
    ]
    if not isinstance(model, RuleBasedSpamClassifier):
        feature_names = vectorizer.get_feature_names_out()
        for column in features.nonzero()[1]:
            ngram = str(feature_names[column]).split()
            matches = [
                tuple(
                    pair[0]
                    for pair in normalized_sequence[offset : offset + len(ngram)]
                )
                for offset in range(len(normalized_sequence) - len(ngram) + 1)
                if [
                    token
                    for _, token in normalized_sequence[offset : offset + len(ngram)]
                ] == ngram
            ]
            if not matches:
                continue
            contribution = (
                float(features[0, column]) * float(weights_by_feature[column])
            ) / len(matches) / len(ngram)
            for matching_indices in matches:
                for index in matching_indices:
                    token_weights[index] += contribution

    explanations = []
    for index, match in enumerate(token_matches):
        if isinstance(model, RuleBasedSpamClassifier):
            weight = 1.25 if match.group().lower() in triggers else 0.0
        else:
            weight = token_weights[index]

        explanations.append(
            {
                "text": match.group(),
                "start": match.start(),
                "end": match.end(),
                "weight": round(weight, 6),
            }
        )
    return explanations


def load_or_train_pipeline(
    df: pd.DataFrame,
    data_path: str | Path,
    cache_path: str | Path,
) -> dict:
    """Load cached trained models when dataset and code version match; else retrain."""
    data_file = Path(data_path)
    cache_file = Path(cache_path)
    stat = data_file.stat()
    signature = ("v2_4models_cv", stat.st_size, int(stat.st_mtime))

    if cache_file.exists():
        try:
            payload = joblib.load(cache_file)
            if payload.get("signature") == signature:
                return payload["results"]
        except Exception:
            pass

    results = train_and_evaluate(df)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"signature": signature, "results": results}, cache_file)
    return results
