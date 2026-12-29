"""
main.py
-------
Main CLI entry point for SpamShield (NLP-Based Spam Detection System).
Runs all four required pipeline stages cleanly:
  1. Input Handling     (src/input_handler.py)
  2. Text Preprocessing (src/preprocessor.py)
  3. Processing Logic   (src/classifier.py)
  4. Output Generation  (src/output_generator.py)

Usage:
  python main.py                      # Run pipeline, 5-fold CV, and save charts
  python main.py --interactive        # Launch interactive live message tester
  python main.py --batch messages.txt # Classify each line in a text file
"""

import argparse
from pathlib import Path

from src.classifier import load_or_train_pipeline, predict_message
from src.input_handler import (
    get_dataset_summary,
    load_spam_dataset,
    parse_batch_messages,
    validate_user_message,
)
from src.output_generator import (
    display_dataset_summary,
    display_evaluation_results,
    display_preprocessing_demo,
    display_sample_predictions,
    print_section_header,
    save_all_visualizations,
)
from src.preprocessor import preprocess_step_by_step


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "spam.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
CACHE_PATH = OUTPUT_DIR / "pipeline_cache.joblib"

SAMPLE_MESSAGES = [
    "Congratulations! You have won a FREE $1,000 gift card. Click http://claim-now.biz to claim!",
    "Hey, are we still meeting at the library around 4 PM to finalize our NLP slides?",
    "URGENT! Your mobile number has been selected for a cash prize. Call 09061701461 now!",
    "Please send me the updated assignment PDF before tonight's deadline. Thanks!",
    "FREE entry in 2 a weekly comp to win FA Cup final tkts! Text FA to 87121 now.",
]


def run_interactive_mode(vectorizer, model, model_name: str) -> None:
    """Allow the user to type custom messages and inspect live predictions."""
    print_section_header(f"INTERACTIVE SPAM DETECTOR ({model_name})")
    print("Type any SMS/email message below and press Enter (type 'quit' to exit).\n")
    while True:
        try:
            user_input = input("Enter message > ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive mode.")
            break

        if user_input.strip().lower() in {"quit", "exit", "q"}:
            print("Exiting interactive mode.")
            break

        try:
            clean_input = validate_user_message(user_input)
        except ValueError as err:
            print(f"Input error: {err}\n")
            continue

        result = predict_message(clean_input, vectorizer, model)
        print(f"  -> Prediction : {result['predicted_label']} ({result['score']})")
        print(f"  -> Tokens     : {result['preprocessed_tokens']}\n")


def run_batch_file(batch_path: Path, vectorizer, model) -> None:
    """Classify every non-empty line in a user-provided text file."""
    if not batch_path.exists():
        raise FileNotFoundError(f"Batch input file not found: {batch_path}")
    messages = parse_batch_messages(batch_path.read_text(encoding="utf-8"))
    preds = [predict_message(msg, vectorizer, model) for msg in messages]
    print_section_header(f"BATCH FILE PREDICTIONS ({batch_path.name})")
    for idx, pred in enumerate(preds, start=1):
        print(f"[{idx}] {pred['predicted_label']} ({pred['score']}) -> {pred['raw_message']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="SpamShield — NLP Spam Detection System")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start interactive message testing after evaluation.",
    )
    parser.add_argument(
        "--batch",
        type=Path,
        default=None,
        help="Path to a .txt file with one message per line to classify.",
    )
    args = parser.parse_args()

    # 1. Input Handling
    df = load_spam_dataset(DATA_PATH)
    summary = get_dataset_summary(df)
    display_dataset_summary(summary)

    # 2. Text Preprocessing Walkthrough
    demo_steps = preprocess_step_by_step(SAMPLE_MESSAGES[0])
    display_preprocessing_demo(demo_steps)

    # 3. Processing Logic (Rule-Based + Naive Bayes + Logistic Regression + SVM + 5-Fold CV)
    results = load_or_train_pipeline(df, DATA_PATH, CACHE_PATH)
    display_evaluation_results(results)

    # 4. Output Generation (Sample Predictions + Saved Charts)
    sample_preds = [
        predict_message(msg, results["vectorizer"], results["best_model"])
        for msg in SAMPLE_MESSAGES
    ]
    display_sample_predictions(sample_preds)

    saved_charts = save_all_visualizations(df, results, OUTPUT_DIR)
    print_section_header("SAVED VISUALIZATION CHARTS")
    for label, path in saved_charts.items():
        print(f"  - {label:<24}: {path}")

    if args.batch:
        run_batch_file(args.batch, results["vectorizer"], results["best_model"])

    if args.interactive:
        run_interactive_mode(
            results["vectorizer"],
            results["best_model"],
            results["best_model_name"],
        )


if __name__ == "__main__":
    main()
