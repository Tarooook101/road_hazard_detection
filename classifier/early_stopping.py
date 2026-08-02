"""Simple, dependency-light early stopping on validation loss."""
import copy


class EarlyStopping:
    def __init__(self, patience: int = 7, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.best_state_dict = None
        self.best_epoch = -1
        self.num_bad_epochs = 0

    def step(self, val_loss: float, epoch: int, model) -> bool:
        """Call once per epoch after computing val_loss. Returns True if
        training should stop now. Keeps an in-memory copy of the best
        weights seen so far so the caller can restore them."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.best_state_dict = copy.deepcopy(model.state_dict())
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
        return self.num_bad_epochs >= self.patience

    def restore_best(self, model) -> None:
        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)
