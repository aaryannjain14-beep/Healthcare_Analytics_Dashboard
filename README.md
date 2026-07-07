# 🏥 Healthcare Analytics Dashboard

An interactive analytics dashboard built with **Streamlit**, **Plotly**, and
**TextBlob**. It visualizes patient demographics, treatment costs/outcomes,
and runs sentiment analysis on patient feedback text.

---

## Project Structure

```
healthcare_analytics_dashboard/
│
├── app.py                          # Main Streamlit application (run this)
├── requirements.txt                # Python dependencies
├── README.md                       # This file
│
├── data/
│   └── sample_healthcare_data.csv  # Pre-generated sample dataset
│
└── utils/
    ├── __init__.py
    ├── data_generator.py           # Synthetic healthcare data generator
    └── sentiment_analysis.py       # TextBlob sentiment analysis helpers
```

---

## Features

- **Overview tab** — department distribution, gender split, age histogram,
  admissions trend over time
- **Cost & Outcomes tab** — outcomes breakdown, cost box plots, cost vs.
  length-of-stay scatter, insurance cost comparison, department/outcome
  heatmap
- **Sentiment Analysis tab** — TextBlob-powered polarity/subjectivity
  scoring of patient feedback, sentiment distribution, department-level
  sentiment comparison, and a live "try it yourself" text box
- **Raw Data tab** — filterable table + CSV download
- Sidebar filters: department, gender, age range, and adjustable dataset size

---

## Setup & Execution Steps (VS Code)

### 1. Prerequisites
- Python 3.9+ installed
- VS Code with the **Python extension** installed

### 2. Get the project into VS Code
1. Unzip `healthcare_analytics_dashboard.zip` to a folder on your machine.
2. Open VS Code → `File` → `Open Folder...` → select the
   `healthcare_analytics_dashboard` folder.

### 3. Create a virtual environment (recommended)
Open the VS Code integrated terminal (`` Ctrl+` `` or `` Cmd+` ``) and run:

```bash
python -m venv venv
```

Activate it:

- **Windows (PowerShell):**
  ```bash
  venv\Scripts\activate
  ```
- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

In VS Code, select this environment as your interpreter:
`Ctrl+Shift+P` → `Python: Select Interpreter` → choose the `venv` option.

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

TextBlob also needs a small NLTK corpus download the first time:

```bash
python -m textblob.download_corpora
```
(If this step fails or is skipped, TextBlob's default pattern-based
analyzer will still work for this project's polarity/subjectivity scoring —
the corpora are mainly used for POS tagging/noun-phrase features, which
this app does not rely on.)

### 5. Run the app

```bash
streamlit run app.py
```

### 6. View it in your browser (localhost)
Streamlit will automatically open your default browser. If it doesn't,
manually go to the URL shown in the terminal, typically:

```
Local URL: http://localhost:8501
```

You should now see the **Healthcare Analytics Dashboard** running locally,
with the sidebar controls on the left and tabs across the top.

### 7. Stop the app
Go back to the terminal and press `Ctrl+C`.

---

## Notes

- The dataset is **synthetically generated** on each run (controlled by the
  "Number of patient records" slider and "Random seed" in the sidebar) so
  the app works out-of-the-box without any external data source or database.
  A static snapshot is also included at `data/sample_healthcare_data.csv`
  if you want to inspect the format or plug in your own data instead.
- To use your **own real dataset**, replace the call to
  `generate_healthcare_data()` in `app.py` with `pd.read_csv("your_file.csv")`,
  making sure your CSV has a `feedback` text column (and ideally the same
  column names: `age`, `gender`, `department`, `diagnosis`, `admit_date`,
  `length_of_stay`, `treatment_cost`, `outcome`, `insurance_type`).
