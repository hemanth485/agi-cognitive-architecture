class Metacognition:
    def __init__(self):
        self.predictions = []
    def record(self, predicted: float, actual: float) -> None:
        self.predictions.append((predicted, actual))
    def calibration_error(self) -> float:
        if not self.predictions: return 0.0
        return sum(abs(p - a) for p, a in self.predictions) / len(self.predictions)

    def brier_score(self) -> float:
        """Mean squared error of probabilistic predictions (lower better)."""
        if not self.predictions: return 0.0
        return sum((p-a)**2 for p,a in self.predictions)/len(self.predictions)
    def bias(self) -> float:
        """Mean confidence minus mean accuracy: >0 overconfident."""
        if not self.predictions: return 0.0
        return (sum(p for p,_ in self.predictions)
                - sum(a for _,a in self.predictions))/len(self.predictions)
    def should_abstain(self, confidence: float, threshold: float = 0.4) -> bool:
        """Abstain/ask when confidence is low or calibration is poor."""
        return confidence < threshold or self.calibration_error() > 0.35
    def summary(self) -> dict:
        return {"n":len(self.predictions),
                "calibration_error":round(self.calibration_error(),4),
                "brier":round(self.brier_score(),4),
                "bias":round(self.bias(),4)}

    def expected_calibration_error(self, bins: int = 5) -> float:
        """ECE: binned |confidence - accuracy|, weighted by bin size."""
        if not self.predictions: return 0.0
        total=len(self.predictions); ece=0.0
        for b in range(bins):
            lo,hi=b/bins,(b+1)/bins
            in_bin=[(p,a) for p,a in self.predictions if lo<=p<hi or (b==bins-1 and p==1.0)]
            if not in_bin: continue
            conf=sum(p for p,_ in in_bin)/len(in_bin)
            acc=sum(a for _,a in in_bin)/len(in_bin)
            ece+=len(in_bin)/total*abs(conf-acc)
        return ece
