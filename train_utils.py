import numpy as np
import copy
from pathlib import Path
from accelerate import load_checkpoint_and_dispatch


class ScoreMonitor:
    def __init__(
        self,
        best_model_path,
        checkpoint_path,
        patience=40,
        min_delta=1e-5,
        mode="max",
        verbose=True,
    ):
        self.patience = patience
        self.min_delta = min_delta

        self.best_model_path = best_model_path
        Path(self.best_model_path).mkdir(parents=True, exist_ok=True)

        self.checkpoint_path = checkpoint_path
        Path(self.checkpoint_path).mkdir(parents=True, exist_ok=True)

        self.wait_counter = 0
        self.stopped_epoch = 0

        assert mode in ["min", "max"], "Mode must be either 'min' or 'max'."
        if mode == "min":
            self.best_score = np.Inf
        elif mode == "max":
            self.best_score = -np.Inf
        self.mode = mode

        self.best_epoch = 0
        # self.best_weights_dict = None
        self.verbose = verbose

    def check_continue_train(self, model, epoch, current_score, accelerator):
        ###
        if self.patience is None or self.patience == 0:
            return True

        if (
            self.mode == "min" and current_score < self.best_score - self.min_delta
        ) or (self.mode == "max" and current_score > self.best_score + self.min_delta):
            if self.verbose:
                accelerator.print()
                accelerator.print(
                    f"Metric has imoroved from {self.best_score} to {current_score}"
                )
                accelerator.print()

            self.best_score = current_score
            self.best_epoch = epoch

            accelerator.save_model(model, self.best_model_path)
            # self.best_weights_dict = copy.deepcopy(model.state_dict())

            self.wait_counter = 0
        else:
            self.wait_counter += 1

        if self.wait_counter >= self.patience:
            self.stopped_epoch = epoch
            if self.verbose:
                accelerator.print()
                accelerator.print(f"Early stopping at epoch {self.stopped_epoch}")
                accelerator.print()
            return False

        return True

    def load_best_weights(self, model, accelerator, score_name="score"):
        if self.patience is None or self.patience == 0:
            if self.verbose:
                accelerator.print()
                accelerator.print(f"Loading last checkpoint model")
                accelerator.print()
            model_path = Path(self.checkpoint_path, "model.safetensors")
        else:
            if self.verbose:
                accelerator.print()
                accelerator.print(
                    f"Loading best model with best {score_name}: epoch-{self.best_epoch}-{self.best_score}"
                )
                accelerator.print()
            model_path = Path(self.best_model_path, "model.safetensors")
        model = load_checkpoint_and_dispatch(
            model,
            checkpoint=Path(model_path).as_posix(),
        )
        return model

    def save_checkpoint(self, model, accelerator):
        accelerator.save_model(model, self.checkpoint_path)

    def reset(self):
        self.wait_counter = 0
        self.stopped_epoch = 0
        self.best_epoch = 0
        Path(self.best_model_path, "model.safetensors").unlink()
        # self.best_weights_dict = None
