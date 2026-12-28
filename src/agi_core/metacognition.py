class Metacognition:
    def __init__(self):
        self.predictions = []
    def record(self, predicted: float, actual: float) -> None:
        self.predictions.append((predicted, actual))
    def calibration_error(self) -> float:
        if not self.predictions: return 0.0
        return sum(abs(p - a) for p, a in self.predictions) / len(self.predictions)
