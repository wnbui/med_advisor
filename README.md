# Medical Diagnosis Advisor
## Overview

The Medical Diagnosis Advisor is a Python-based application that predicts likely diseases based on user-selected symptoms.
It uses a Bernoulli Naive Bayes model where each symptom is treated as either present or absent.

The system also explains why a disease was predicted by showing how individual symptoms contributed to the decision using log-odds–based reasoning.

This project is intended for educational purposes only.

## Code Overview

> gui_tk.py

Tkinter-based graphical user interface.
Allows users to search and select symptoms, view predicted diseases, and see explanations.

> cli.py

Command-line interface for running predictions without the GUI.
Useful for testing and debugging.

> sklearn_eval.py

Offline evaluation script using scikit-learn’s BernoulliNB.
Used to compute accuracy, precision, recall, and F1-score using an 80/20 train–test split.

> engine/model.py

Custom Bernoulli Naive Bayes classifier.
Computes disease probabilities and ranks predicted conditions.

> engine/explain.py

Explanation module.
Computes log-odds–based contribution scores showing how each symptom (or absence) supports or contradicts a disease.

> engine/data.py

Loads and parses the processed dataset (dataset.json) containing disease priors and symptom likelihoods.

## How to Run
1. Create and activate a virtual environment (recommended)
- macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
```

- Windows
```bash
python -m venv .venv
..venv\Scripts\Activate.ps1
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Run the GUI (recommended)

- From the project root directory:
```bash
python -m src.gui_tk
```

4. Run the CLI version
```bash
python -m src.cli
```

5. Run the scikit-learn evaluation
```bash
python -m src.sklearn_eval
```
- This evaluates the Bernoulli Naive Bayes classifier on the Kaggle dataset using an 80/20 train–test split.

## Disclaimer

This software is for educational use only and is not a real medical diagnostic tool.