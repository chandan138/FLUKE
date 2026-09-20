import sys
from copy import deepcopy
import torch

sys.path.append(".")
sys.path.append("..")

from fluke.algorithms.scaffold import SCAFFOLDClient, SCAFFOLDServer, SCAFFOLD
from fluke.utils.model import state_dict_zero_like, unwrap
from fluke.utils import clear_cuda_cache

__all__ = ["DampedSCAFFOLDClient", "DampedSCAFFOLDServer", "DampedSCAFFOLD"]


class DampedSCAFFOLDClient(SCAFFOLDClient):
    def __init__(self, *args, gamma: float = 0.3, **kwargs):
        super().__init__(*args, **kwargs)
        self.gamma = gamma

    def fit(self, override_local_epochs: int = 0) -> float:
        epochs = (
            override_local_epochs if override_local_epochs > 0 else self.hyper_params.local_epochs
        )
        self.model.to(self.device)
        self.model.train()

        if self.optimizer is None:
            self.optimizer, self.scheduler = self._optimizer_cfg(self.model)

        K = 0
        running_loss = 0.0
        for _ in range(epochs):
            for _, (X, y) in enumerate(self.train_set):
                K += 1
                X, y = X.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                y_hat = self.model(X)
                loss = self.hyper_params.loss_fn(y_hat, y)
                loss.backward()

                for n, p in unwrap(self.model).named_parameters():
                    p.grad.data = p.grad.data + self.gamma * (
                        self.server_control[n].to(self.device) - self.control[n].to(self.device)
                    )

                self._clip_grads(self.model)
                self.optimizer.step()
                running_loss += loss.item()
            self.scheduler.step()

        self.model.cpu()

        with torch.no_grad():
            c_plus = state_dict_zero_like(self.control)
            c_delta = state_dict_zero_like(self.control)
            model_params = unwrap(self.model).state_dict()
            for key in model_params:
                c_plus[key] = (
                    self.control[key]
                    - self.server_control[key]
                    + (self.server_model[key] - model_params[key])
                    / (K * self.scheduler.get_last_lr()[0])
                )
            for key in model_params:
                c_delta[key] = c_plus[key] - self.control[key]

            self.control = deepcopy(c_plus)
            self.delta_control = c_delta

        running_loss /= epochs * len(self.train_set)
        clear_cuda_cache()
        return running_loss


class DampedSCAFFOLDServer(SCAFFOLDServer):
    pass


class DampedSCAFFOLD(SCAFFOLD):
    def get_client_class(self):
        return DampedSCAFFOLDClient

    def get_server_class(self):
        return DampedSCAFFOLDServer
