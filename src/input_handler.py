"""
input_handler.py
----------------
Stage 1 of the SpamShield NLP Pipeline: Input Handling.
Responsible for loading the multi-source Spam/Ham dataset, validating schema
integrity, computing descriptive statistics, and sanitizing single or batch
user inputs before preprocessing.
"""

import io
from pathlib import Path
import pandas as pd


LABEL_TO_INT = {"ham": 0, "spam": 1}
INT_TO_LABEL = {0: "Ham (Legitimate)", 1: "Spam"}


def load_spam_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load, validate, and clean the Spam/Ham dataset from CSV.

    Args:
        csv_path: Path to CSV containing 'label' and 'message' columns.

    Returns:
        Cleaned DataFrame with ['label', 'message', 'target'] columns.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Run setup or place 'spam.csv' in data/."
        )

    df = pd.read_csv(path, encoding="utf-8")

    required_columns = {"label", "message"}
    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Dataset must contain {required_columns}, found {set(df.columns)}."
        )

    # Remove missing/empty entries and normalize whitespace & label casing
    df = df[["label", "message"]].dropna().copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["message"].str.len() > 0].drop_duplicates(subset=["message"]).reset_index(drop=True)

    unknown_labels = set(df["label"].unique()) - set(LABEL_TO_INT.keys())
    if unknown_labels:
        raise ValueError(f"Unexpected label values found: {unknown_labels}")

    df["target"] = df["label"].map(LABEL_TO_INT)
    return df


def get_dataset_summary(df: pd.DataFrame) -> dict:
    """Compute descriptive summary metrics for the dataset."""
    counts = df["label"].value_counts().to_dict()
    total = len(df)
    lengths = df["message"].str.len()
    return {
        "total_messages": total,
        "ham_count": counts.get("ham", 0),
        "spam_count": counts.get("spam", 0),
        "ham_percent": round(counts.get("ham", 0) / total * 100, 2),
        "spam_percent": round(counts.get("spam", 0) / total * 100, 2),
        "avg_char_length": round(float(lengths.mean()), 1),
        "median_char_length": round(float(lengths.median()), 1),
    }


def validate_user_message(raw_text: str) -> str:
    """Validate and normalize a single message provided by the user."""
    if not isinstance(raw_text, str):
        raise TypeError("Input message must be a string.")
    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("Input message cannot be empty.")
    return cleaned


def parse_batch_messages(raw_block: str) -> list[str]:
    """Split a multi-line input block into validated non-empty messages."""
    if not isinstance(raw_block, str):
        raise TypeError("Batch input must be a string.")
    lines = [line.strip() for line in raw_block.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Please provide at least one non-empty message line.")
    return lines


def parse_uploaded_messages(filename: str, content: bytes) -> list[str]:
    """Extract non-empty message rows from a UTF-8 TXT or CSV upload."""
    suffix = Path(filename).suffix.lower()
    if suffix not in {".txt", ".csv"}:
        raise ValueError("Please upload a .txt or .csv file.")
    if not content:
        raise ValueError("The uploaded file is empty.")

    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as err:
        raise ValueError("The uploaded file must use UTF-8 encoding.") from err

    if suffix == ".txt":
        return parse_batch_messages(decoded)

    try:
        frame = pd.read_csv(io.StringIO(decoded), dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as err:
        raise ValueError("The CSV file does not contain any message rows.") from err
    except pd.errors.ParserError as err:
        raise ValueError("The CSV file could not be parsed. Check its quoting and delimiters.") from err

    message_columns = ("message", "text", "sms", "body", "content")
    column_lookup = {str(column).strip().lower(): column for column in frame.columns}
    message_column = next(
        (column_lookup[name] for name in message_columns if name in column_lookup),
        None,
    )
    if message_column is None:
        if len(frame.columns) == 1:
            frame = pd.read_csv(
                io.StringIO(decoded),
                header=None,
                dtype=str,
                keep_default_na=False,
            )
            message_column = frame.columns[0]
        else:
            raise ValueError(
                "The CSV must include a message, text, sms, body, or content column."
            )

    messages = [value.strip() for value in frame[message_column].astype(str) if value.strip()]
    if not messages:
        raise ValueError("The uploaded file contains no non-empty messages.")
    return messages
