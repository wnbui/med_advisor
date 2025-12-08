from __future__ import annotations
import os, json
from .engine.data import load_dataset
from .engine.model import NaiveBayesDiag
from .engine.explain import symptom_contributions

def main():
    here = os.path.dirname(__file__)
    ds_path = os.path.join(here, 'data', 'dataset.json')
    symptoms, diseases = load_dataset(ds_path)
    model = NaiveBayesDiag(symptoms, diseases, laplace=1e-3)

    print("Medical Diagnosis Advisor — CLI (education only)\n")
    print("Available symptoms:") 
    print(", ".join(symptoms))
    raw = input("Enter present symptoms (comma-separated): ").strip().lower()
    present = [s.strip() for s in raw.split(',') if s.strip()]
    absent = [s for s in symptoms if s not in present]

    top = model.topk(present, absent, k=3)
    print("\nTop conditions:")
    for name, p in top:
        print(f" - {name}: {p:.2f}")

    # simple explanation for top-1
    if top:
        name, _ = top[0]
        info = diseases[name]
        contr = symptom_contributions(info, present, absent)
        print(f"\nWhy {name}? (log-odds contributions)")
        for s in present:
            if s in contr:
                print(f" + {s}: {contr[s]:+.2f}")
        for s in symptoms:
            if s not in present and s in contr and contr[s] > 0.5:
                print(f" (absence) {s}: {contr[s]:+.2f}")

    print("\nDISCLAIMER: Educational tool, not medical advice.")

if __name__ == '__main__':
    main()
