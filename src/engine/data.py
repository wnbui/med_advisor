from __future__ import annotations
import json, os
from typing import Dict, List, Tuple

def load_dataset(path: str) -> Tuple[List[str], Dict[str, dict]]:
    with open(path, 'r') as f:
        data = json.load(f)
    symptoms = data['symptoms']
    diseases = data['diseases']
    
    for d,info in diseases.items():
        for s in symptoms:
            if s not in info['likelihoods']:
                raise ValueError(f"Disease {d} missing likelihood for symptom {s}")
    return symptoms, diseases
