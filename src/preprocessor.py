"""
preprocessor.py
---------------
Stage 2 of the SpamShield NLP Pipeline: Text Preprocessing & Linguistic Signals.
Implements core Natural Language Processing steps using NLTK:
  1. Lowercasing & Noise Normalization (URLs -> urltoken, emails -> emailtoken,
     numbers/currency -> numtoken, punctuation cleanup)
  2. Tokenization (nltk.word_tokenize)
  3. Stopword Removal (nltk.corpus.stopwords)
  4. Stemming (PorterStemmer)
  5. Lemmatization (WordNetLemmatizer)
Also extracts interpretable rule-based signals (URL count, uppercase ratio,
exclamation count, trigger keywords) for the Rule-Based classifier & UI.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize


def ensure_nltk_resources() -> None:
    """Download required NLTK corpora quietly if not already present."""
    required = {
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
    }
    for resource_path, package_name in required.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


ensure_nltk_resources()

STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()
LEMMATIZER = WordNetLemmatizer()

# Memoization caches accelerate batch preprocessing on 46k+ messages
_LEMMA_CACHE: dict[str, str] = {}
_STEM_CACHE: dict[str, str] = {}

SPAM_TRIGGER_KEYWORDS = {
    "free", "win", "winner", "won", "claim", "prize", "cash", "urgent",
    "congratulation", "congratulations", "offer", "guaranteed", "bonus",
    "click", "viagra", "cialis", "pill", "rich", "lottery", "reward",
    "gift", "discount", "credit", "loan", "unsubscribe", "limited", "selected",
}


def _fast_lemmatize(token: str) -> str:
    cached = _LEMMA_CACHE.get(token)
    if cached is None:
        cached = LEMMATIZER.lemmatize(token)
        _LEMMA_CACHE[token] = cached
    return cached


def _fast_stem(token: str) -> str:
    cached = _STEM_CACHE.get(token)
    if cached is None:
        cached = STEMMER.stem(token)
        _STEM_CACHE[token] = cached
    return cached


def extract_structural_signals(text: str) -> dict:
    """Extract interpretable surface/rule-based signals from raw message text."""
    url_count = len(re.findall(r"http\S+|www\.\S+", text, flags=re.IGNORECASE))
    email_count = len(re.findall(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", text))
    number_count = len(re.findall(r"\b\d[\d,\.]*\b", text))
    exclamation_count = text.count("!")
    currency_count = len(re.findall(r"[$£€]", text))

    letters = [ch for ch in text if ch.isalpha()]
    uppercase_ratio = (
        round(sum(1 for ch in letters if ch.isupper()) / len(letters), 3)
        if letters
        else 0.0
    )

    lowered_words = set(re.findall(r"[a-z]+", text.lower()))
    matched_triggers = sorted(lowered_words & SPAM_TRIGGER_KEYWORDS)

    return {
        "url_count": url_count,
        "email_count": email_count,
        "number_count": number_count,
        "exclamation_count": exclamation_count,
        "currency_count": currency_count,
        "uppercase_ratio": uppercase_ratio,
        "matched_triggers": matched_triggers,
    }


def clean_raw_text(text: str) -> str:
    """Lowercase text and normalize URLs, emails, numbers, and punctuation."""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", " emailtoken ", text)
    text = re.sub(r"\b\d[\d,\.]*\b", " numtoken ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_step_by_step(text: str) -> dict:
    """Run and return each NLTK preprocessing stage for inspection and UI display."""
    cleaned = clean_raw_text(text)

    # 1. Word Tokenization (NLTK)
    tokens = word_tokenize(cleaned)

    # 2. Stopword Removal (filter common words and 1-character noise)
    tokens_no_stop = [
        tok for tok in tokens if tok not in STOP_WORDS and len(tok) > 1
    ]

    # 3. Stemming (Porter Stemmer)
    stemmed_tokens = [_fast_stem(tok) for tok in tokens_no_stop]

    # 4. Lemmatization (WordNet Lemmatizer)
    lemmatized_tokens = [_fast_lemmatize(tok) for tok in tokens_no_stop]

    return {
        "raw": text,
        "cleaned": cleaned,
        "tokens": tokens,
        "without_stopwords": tokens_no_stop,
        "stemmed": stemmed_tokens,
        "lemmatized": lemmatized_tokens,
        "final_text": " ".join(lemmatized_tokens),
        "signals": extract_structural_signals(text),
    }


def preprocess_text(text: str, method: str = "lemmatize") -> str:
    """Preprocess a single message into a normalized string for vectorization."""
    cleaned = clean_raw_text(text)
    tokens_no_stop = [
        tok for tok in cleaned.split() if tok not in STOP_WORDS and len(tok) > 1
    ]
    if method == "stem":
        return " ".join(_fast_stem(tok) for tok in tokens_no_stop)
    if method == "both":
        return " ".join(_fast_stem(_fast_lemmatize(tok)) for tok in tokens_no_stop)
    return " ".join(_fast_lemmatize(tok) for tok in tokens_no_stop)
