# SpamShield — NLP-Based SMS & Text Spam Detection System

**Topic:** Spam Detection  
**Course:** Natural Language Processing  

---

## Project Highlights
**SpamShield** implements a complete, interpretable Natural Language Processing (NLP) pipeline in Python to classify SMS, email, and social messages as **Spam** or **Ham (Legitimate)** using a **46,283-message multi-source dataset** (combining the **UCI SMS Spam Collection**, **Enron Spam**, and **Deysi Spam Detection** corpora).

### Core NLP & Machine Learning Pipeline
1. **Input Handling (`src/input_handler.py`)**: Validates CSV schema, deduplicates messages, encodes labels (`ham -> 0`, `spam -> 1`), and parses single or multi-line batch inputs.
2. **Text Preprocessing (`src/preprocessor.py`)**: Applies NLTK **word tokenization**, **stopword removal**, **Porter stemming**, **WordNet lemmatization**, URL/email/number normalization (`urltoken`, `emailtoken`, `numtoken`), and rule-based structural signal extraction.
3. **Processing Logic (`src/classifier.py`)**: Compares **four approaches** on an 80/20 stratified split plus **5-Fold Stratified Cross-Validation**:
   - **Support Vector Machine (`LinearSVC`)** *(Best Model)*
   - **Logistic Regression**
   - **Multinomial Naïve Bayes**
   - **Rule-Based / Dictionary Baseline**
4. **Output Generation & Web GUI (`src/output_generator.py`, `main.py`, `app.py`)**:
   - Prints formatted evaluation reports, 5-fold CV stability metrics, and saves analysis charts in `outputs/`, including `spam_ham_ngram_comparison.png`.
   - Provides **SpamShield**, an interactive Flask GUI with exact word-level classifier-weight highlighting, a rule-vs-ML challenge, drag-and-drop `.txt`/`.csv` batch scanning with downloadable confidence reports, live model charts, session tracking, and unigram/bigram comparisons.

---

## Project Structure
```text
NLP/
├── data/
│   ├── spam.csv                         # Combined 46,283-message Spam/Ham dataset
│   └── uci_sms_spam_original.csv        # Original 5,574-row UCI SMS Spam snapshot
├── outputs/                             # Charts, demo screenshots, cached model, and terminal logs
├── src/
│   ├── __init__.py
│   ├── input_handler.py                 # Stage 1: Data loading & input validation
│   ├── preprocessor.py                  # Stage 2: NLTK preprocessing & rule signals
│   ├── classifier.py                    # Stage 3: 4 classifiers, 5-fold CV & explainability
│   └── output_generator.py              # Stage 4: Evaluation tables & analysis charts
├── static/
│   ├── charts.js                        # Reactive SVG/HTML visualizations
│   └── style.css                        # Dashboard styling
├── templates/
│   └── index.html                       # SpamShield Web UI
├── tests/
│   └── test_pipeline.py                 # Automated unit & Flask API tests
├── app.py                               # Flask web server (http://127.0.0.1:5000)
├── main.py                              # CLI runner (--interactive, --batch)
├── Start_SpamShield_Web.cmd             # One-click Windows launcher for Web GUI
├── Run_SpamShield_CLI.cmd               # One-click Windows launcher for Interactive CLI
├── generate_ppt.py                      # Generates formal PowerPoint presentation
├── Spam_Detection_NLP_Project.ipynb     # Self-contained Google Colab / Jupyter notebook
├── Spam_Detection_Presentation.pptx     # Formal academic PPT
├── requirements.txt
├── pytest.ini                           # Stable project-root test imports
└── README.md
```

---

## How to Run

### Option A: One-Click Windows Launchers (`.cmd`)
- Double-click `Start_SpamShield_Web.cmd` to start the Flask server and automatically open `http://127.0.0.1:5000` in your browser.
- Double-click `Run_SpamShield_CLI.cmd` to run the full pipeline and launch the interactive terminal tester.

### Option B: Command Line
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the full CLI pipeline, 5-fold CV, and chart generator:
   ```bash
   python main.py
   python main.py --interactive
   ```
3. Launch the **SpamShield Web GUI**:
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.
   In Batch mode, upload a UTF-8 `.txt` file (one message per line) or `.csv` file (a `message`, `text`, `sms`, `body`, or `content` column). Files are limited to 5 MB and 5,000 non-empty messages.
4. Run automated tests:
   ```bash
   pytest -v
   ```
5. Regenerate the PowerPoint after the live demo screenshots are available in `outputs/`:
   ```bash
   python generate_ppt.py
   ```
