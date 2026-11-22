import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def fit_temperature(val_logits: torch.Tensor, val_labels: torch.Tensor, lr: float = 0.05, max_iter: int = 50) -> float:
    log_temp = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=lr, max_iter=max_iter)
    criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp)
        loss = criterion(val_logits / temp, val_labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).item())


def compute_split_conformal_q_hat(cal_probs: torch.Tensor, cal_labels: torch.Tensor, alpha: float = 0.10) -> float:
    n_cal = len(cal_labels)
    true_probs = cal_probs[torch.arange(n_cal), cal_labels]
    nonconformity = (1.0 - true_probs).detach().cpu().numpy()
    q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    return float(np.quantile(nonconformity, q_level))


def apply_temperature(logits: torch.Tensor, temp: float) -> torch.Tensor:
    return F.softmax(logits / temp, dim=-1)
