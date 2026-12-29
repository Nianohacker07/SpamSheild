"""
output_generator.py
-------------------
Stage 4 of the SpamShield NLP Pipeline: Output Generation.
Prints structured evaluation reports (4-model comparison, 5-fold CV summary,
preprocessing walkthrough, and sample predictions) and saves high-DPI PNG
visualizations for reporting and PowerPoint slides.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd


def print_section_header(title: str) -> None:
    """Print a clean formatted banner for each pipeline stage."""
    line = "=" * 72
    print(f"\n{line}\n  {title}\n{line}")


def display_dataset_summary(summary: dict) -> None:
    """Print descriptive dataset overview statistics."""
    print_section_header("STEP 1: INPUT HANDLING & DATASET SUMMARY")
    print(f"Total Unique Messages : {summary['total_messages']:,}")
    print(f"Ham (Legitimate)      : {summary['ham_count']:,} ({summary['ham_percent']}%)")
    print(f"Spam                  : {summary['spam_count']:,} ({summary['spam_percent']}%)")
    print(f"Average Length        : {summary['avg_char_length']} chars (median {summary['median_char_length']})")


def display_preprocessing_demo(steps: dict) -> None:
    """Print step-by-step NLTK preprocessing output on a sample message."""
    print_section_header("STEP 2: TEXT PREPROCESSING WALKTHROUGH (NLTK)")
    print(f"Raw Input         : {steps['raw']}")
    print(f"Cleaned Text      : {steps['cleaned']}")
    print(f"Tokenization      : {steps['tokens']}")
    print(f"Stopword Removal  : {steps['without_stopwords']}")
    print(f"Stemming (Porter) : {steps['stemmed']}")
    print(f"Lemmatization     : {steps['lemmatized']}")
    print(f"Rule Signals      : {steps['signals']}")
    print(f"Final Model Input : {steps['final_text']}")


def display_evaluation_results(results: dict) -> None:
    """Print 4-model evaluation metrics, 5-fold CV results, and top terms."""
    print_section_header("STEP 3: MODEL EVALUATION & 5-FOLD CROSS-VALIDATION")
    print(
        f"Train/Test Split  : {results['split_sizes']['train']:,} train / "
        f"{results['split_sizes']['test']:,} test (80% / 20% stratified)"
    )
    print("\nClassifier Comparison (%):")
    print(results["metrics_df"].to_string(index=False))

    print("\n5-Fold Stratified Cross-Validation (Training Set F1-Score %):")
    cv_display = results["cv_df"][["Model", "Mean_F1", "Std_F1"]].copy()
    cv_display.columns = ["Model", "Mean F1 (%)", "Std Dev (%)"]
    print(cv_display.to_string(index=False))

    best = results["best_model_name"]
    print(f"\nBest Performing Model: {best}")
    print("\nDetailed Classification Report (Best Model):")
    print(results["reports"][best])

    print("Top 10 Spam Indicator Terms (Naive Bayes Log-Odds):")
    print(results["top_spam_terms"].head(10).to_string(index=False))


def display_sample_predictions(predictions: list[dict]) -> None:
    """Print formatted predictions for sample SMS/email messages."""
    print_section_header("STEP 4: SAMPLE MESSAGE PREDICTIONS")
    for idx, pred in enumerate(predictions, start=1):
        print(f"\n[Sample {idx}] Message : {pred['raw_message']}")
        print(f"           Tokens  : {pred['preprocessed_tokens']}")
        print(f"           Result  : {pred['predicted_label']} ({pred['score']})")


def save_all_visualizations(
    df: pd.DataFrame,
    results: dict,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Generate and save six high-DPI analysis charts as PNG images."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.02)

    saved_files = {}

    # 1. Class Distribution Chart
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    counts = df["label"].value_counts()
    bars = ax.bar(
        ["Ham (Legitimate)", "Spam"],
        [counts["ham"], counts["spam"]],
        color=["#16A34A", "#DC2626"],
        width=0.5,
    )
    ax.set_title(
        f"Expanded Spam Collection ({len(df):,} Messages): Class Distribution",
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel("Number of Messages")
    for bar in bars:
        height = bar.get_height()
        pct = height / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + len(df) * 0.015,
            f"{int(height):,} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts) * 1.16)
    fig.tight_layout()
    p1 = out_path / "class_distribution.png"
    fig.savefig(p1, dpi=220)
    plt.close(fig)
    saved_files["class_distribution"] = p1

    # 2. 4-Model Performance Comparison Chart (Rule-Based vs ML Models)
    metrics_df = results["metrics_df"].copy()
    short_labels = {
        "Support Vector Machine (SVM)": "Linear SVM",
        "Logistic Regression": "Logistic Reg.",
        "Naive Bayes": "Naive Bayes",
        "Rule-Based (Dictionary)": "Rule-Based",
    }
    metrics_df["Short_Model"] = metrics_df["Model"].map(lambda m: short_labels.get(m, m))
    melted = metrics_df.melt(
        id_vars="Short_Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
        var_name="Metric",
        value_name="Score (%)",
    )
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    sns.barplot(data=melted, x="Short_Model", y="Score (%)", hue="Metric", ax=ax, palette="viridis")
    ax.set_title("Rule-Based vs. ML Classifier Performance (Test Set)", fontweight="bold", pad=28)
    min_score = max(0, float(melted["Score (%)"].min()) - 8)
    ax.set_ylim(min_score, 103)
    ax.set_xlabel("Classifier")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=4,
        frameon=True,
        fontsize=9,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=8, padding=2)
    fig.tight_layout()
    p2 = out_path / "model_comparison.png"
    fig.savefig(p2, dpi=220)
    plt.close(fig)
    saved_files["model_comparison"] = p2

    # 3. Confusion Matrix for Best Model
    best_name = results["best_model_name"]
    cm = results["confusion_matrices"][best_name]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted Ham", "Predicted Spam"],
        yticklabels=["Actual Ham", "Actual Spam"],
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix ({best_name})", fontweight="bold", pad=12)
    fig.tight_layout()
    p3 = out_path / "confusion_matrix.png"
    fig.savefig(p3, dpi=220)
    plt.close(fig)
    saved_files["confusion_matrix"] = p3

    # 4. Top Spam Indicator Terms
    top_terms = results["top_spam_terms"].head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.barh(top_terms["Term"], top_terms["Spam_Log_Odds"], color="#DC2626", alpha=0.88)
    ax.set_title("Top 12 Spam Indicator Terms (Naive Bayes Log-Odds)", fontweight="bold", pad=12)
    ax.set_xlabel("Log-Probability Ratio (Spam vs Ham)")
    fig.tight_layout()
    p4 = out_path / "top_spam_words.png"
    fig.savefig(p4, dpi=220)
    plt.close(fig)
    saved_files["top_spam_words"] = p4

    # 5. 5-Fold Cross-Validation F1 Stability Chart
    cv_df = results["cv_df"]
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    folds = [1, 2, 3, 4, 5]
    colors = ["#2563EB", "#16A34A", "#D97706"]
    for idx, row in cv_df.iterrows():
        ax.plot(
            folds,
            row["Fold_Scores"],
            marker="o",
            linewidth=2.2,
            label=f"{row['Model']} (Mean {row['Mean_F1']}% ± {row['Std_F1']}%)",
            color=colors[idx % len(colors)],
        )
    ax.set_title("5-Fold Stratified Cross-Validation F1-Score Stability", fontweight="bold", pad=12)
    ax.set_xlabel("Validation Fold")
    ax.set_ylabel("F1-Score (%)")
    ax.set_xticks(folds)
    ax.set_ylim(93, 99.5)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.tight_layout()
    p5 = out_path / "cross_validation_scores.png"
    fig.savefig(p5, dpi=220)
    plt.close(fig)
    saved_files["cross_validation_scores"] = p5

    # 6. Class-contrastive unigram and bigram indicators
    vectorizer = results["vectorizer"]
    nb_model = results["models"]["Naive Bayes"]
    feature_names = vectorizer.get_feature_names_out()
    ham_log_odds = nb_model.feature_log_prob_[0] - nb_model.feature_log_prob_[1]
    spam_log_odds = -ham_log_odds
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row_index, ngram_size in enumerate((1, 2)):
        mask = np.array([len(term.split()) == ngram_size for term in feature_names])
        for column_index, (class_name, class_weights, color) in enumerate(
            (
                ("Ham", ham_log_odds, "#16A34A"),
                ("Spam", spam_log_odds, "#DC2626"),
            )
        ):
            ax = axes[row_index, column_index]
            candidates = np.flatnonzero(mask)
            top_indices = candidates[
                np.argsort(class_weights[candidates])[-10:]
            ]
            top_indices = top_indices[np.argsort(class_weights[top_indices])]
            ax.barh(
                feature_names[top_indices],
                class_weights[top_indices],
                color=color,
                alpha=0.88,
            )
            ax.set_title(f"Top {class_name} {'Unigrams' if ngram_size == 1 else 'Bigrams'}")
            ax.set_xlabel("Class log-probability advantage")
            ax.grid(axis="x", alpha=0.2)

    fig.suptitle(
        "Spam vs. Ham Vocabulary: Unigrams and Bigrams",
        fontsize=16,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p6 = out_path / "spam_ham_ngram_comparison.png"
    fig.savefig(p6, dpi=260, bbox_inches="tight")
    plt.close(fig)
    saved_files["ngram_comparison"] = p6

    return saved_files
