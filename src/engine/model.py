from __future__ import annotations
from typing import Dict, List, Tuple
import math

class NaiveBayesDiag:
    def __init__(self, symptoms: List[str], diseases: Dict[str, dict], laplace: float = 1e-3):
        self.symptoms = symptoms
        self.diseases = diseases
        self.laplace = laplace
        self._priors = self._normalize_priors()

    def _normalize_priors(self) -> Dict[str, float]:
        priors = {d: info.get('prior', 1.0) for d,info in self.diseases.items()}
        s = sum(priors.values())
        return {d: p/s for d,p in priors.items()}

    def predict_proba(self, present: List[str], absent: List[str] = None) -> Dict[str, float]:
        absent = absent or []
        # compute log posterior up to a constant: log P(D) + sum log P(sym|D) + sum log (1-P(sym)|D)
        logps = {}
        for d,info in self.diseases.items():
            lp = math.log(self._priors[d] + 1e-12)
            like = info['likelihoods']
            for s in present:
                p = min(max(like.get(s, 0.0), 0.0), 1.0)
                p = (p*(1.0 - self.laplace) + 0.5*self.laplace)  # slight smoothing
                lp += math.log(p + 1e-12)
            for s in absent:
                p = min(max(like.get(s, 0.0), 0.0), 1.0)
                p = (p*(1.0 - self.laplace) + 0.5*self.laplace)
                lp += math.log((1.0 - p) + 1e-12)
            logps[d] = lp
        # normalize
        m = max(logps.values())
        exps = {d: math.exp(v - m) for d,v in logps.items()}
        z = sum(exps.values())
        return {d: v/z for d,v in exps.items()}

    def topk(self, present: List[str], absent: List[str] = None, k: int = 3) -> List[Tuple[str, float]]:
        probs = self.predict_proba(present, absent)
        return sorted(probs.items(), key=lambda x: x[1], reverse=True)[:k]
