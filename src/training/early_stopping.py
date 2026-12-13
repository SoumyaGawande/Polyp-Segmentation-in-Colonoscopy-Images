
class EarlyStopping:
    def __init__(self, patience: int = 20, min_delta: float = 0.0, mode: str = "max"):
        assert mode in ("max", "min")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best = None
        self.bad_epochs = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        improved = (
            self.best is None
            or (
                value > self.best + self.min_delta
                if self.mode == "max"
                else value < self.best - self.min_delta
            )
        )

        if improved:
            self.best = value
            self.bad_epochs = 0
            self.should_stop = False
        else:
            self.bad_epochs += 1
            self.should_stop = self.bad_epochs >= self.patience

        return improved
