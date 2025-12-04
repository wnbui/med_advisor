import pandas as pd
import json
from collections import Counter
from pathlib import Path

DATASET_CSV = Path("data_external/dataset.csv")
OUT_JSON    = Path("src/data/dataset.json")
ALPHA       = 1.0

def clean_symptom(s):
    """Normalize symptom strings to match your JSON style."""
    if not isinstance(s, str):
        return None
    s = s.strip()
    if not s or s.lower() in ("nan", "none"):
        return None
    return s.lower().replace(" ", "_")

def main():
    df = pd.read_csv(DATASET_CSV)

    # Columns: 'Disease', 'Symptom_1'...'Symptom_17'
    sym_cols = [c for c in df.columns if c.lower().startswith("symptom")]
    if "Disease" not in df.columns:
        raise ValueError("Expected a 'Disease' column in dataset.csv")

    symptom_set = set()
    for col in sym_cols:
        for val in df[col].dropna().unique():
            s = clean_symptom(val)
            if s:
                symptom_set.add(s)
    symptom_list = sorted(symptom_set)

    diseases = {}
    total_rows = len(df)

    # Group by disease and estimate priors + P(symptom|disease)
    grouped = df.groupby("Disease")
    for disease_name, group in grouped:
        disease_key = disease_name.strip().replace(" ", "_")
        n_rows = len(group)

        prior = n_rows / total_rows

        # Count how many rows for this disease contain each symptom
        present_counts = Counter()
        for _, row in group.iterrows():
            case_syms = set()
            for col in sym_cols:
                s = clean_symptom(row[col])
                if s:
                    case_syms.add(s)
            for s in case_syms:
                present_counts[s] += 1

        likelihoods = {}
        for s in symptom_list:
            c = present_counts.get(s, 0)
            p = (c + ALPHA) / (n_rows + 2 * ALPHA)
            likelihoods[s] = round(float(p), 3)

        diseases[disease_key] = {
            "prior": round(float(prior), 3),
            "likelihoods": likelihoods
        }

    out_data = {
        "symptoms": symptom_list,
        "diseases": diseases
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out_data, f, indent=2)

    print(f"Wrote {OUT_JSON}")
    print(f"Symptoms: {len(symptom_list)}")
    print(f"Diseases: {len(diseases)}")

if __name__ == "__main__":
    main()
