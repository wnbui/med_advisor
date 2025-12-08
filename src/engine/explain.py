from __future__ import annotations
from typing import Dict, List, Tuple
import math

def symptom_contributions(disease_info: dict, present: List[str], absent: List[str]) -> Dict[str, float]:
    """Return log-odds contributions per symptom for one disease model."""
    like = disease_info['likelihoods']
    contrib = {}
    for s in present:
        p = like.get(s, 0.0)
        # contribution approximated as log(p/(1-p)) (positive if p>0.5)
        eps = 1e-6
        p = min(max(p, eps), 1-eps)
        contrib[s] = math.log(p/(1.0-p))
    for s in absent:
        p = like.get(s, 0.0)
        eps = 1e-6
        p = min(max(p, eps), 1-eps)
        contrib[s] = math.log((1.0-p)/p)  # absence favors diseases where symptom is rare
    return contrib
