import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    confidences, predictions = probs.max(dim=-1)
    accuracies = predictions.eq(labels).float()
    ece = 0.0
    bins = torch.linspace(0, 1, n_bins + 1)
    for i in range(n_bins):
        in_bin = (confidences > bins[i]) & (confidences <= bins[i + 1])
        prop_in_bin = in_bin.float().mean().item()
        if prop_in_bin > 0:
            acc_in_bin = accuracies[in_bin].mean().item()
            conf_in_bin = confidences[in_bin].mean().item()
            ece += abs(acc_in_bin - conf_in_bin) * prop_in_bin
    return float(ece)


def compute_normalized_entropy(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    num_classes = probs.shape[-1]
    ent = -(probs * torch.log(probs.clamp(min=eps))).sum(dim=-1)
    return ent / np.log(num_classes)


def error_detection_auroc(is_correct: np.ndarray, uncertainty: np.ndarray) -> float:
    errors = (1.0 - is_correct).astype(int)
    if len(np.unique(errors)) < 2:
        return float("nan")
    return float(roc_auc_score(errors, uncertainty))


def risk_coverage_curve(is_correct: np.ndarray, uncertainty: np.ndarray, coverages=None):
    if coverages is None:
        coverages = np.linspace(0.2, 1.0, 17)
    n = len(is_correct)
    order = np.argsort(uncertainty)
    sorted_correct = is_correct[order]
    sel_accs = []
    risks = []
    for c in coverages:
        k = max(1, int(np.floor(c * n)))
        acc_c = float(sorted_correct[:k].mean())
        sel_accs.append(acc_c)
        risks.append(1.0 - acc_c)
    return np.array(coverages), np.array(sel_accs), np.array(risks)
