import torch
import torch.nn.functional as F
from src.calibration import apply_temperature
from src.metrics import compute_ece, error_detection_auroc


def eval_baseline_pair(logits: torch.Tensor, labels: torch.Tensor, temp: float):
    probs_raw = F.softmax(logits, dim=-1)
    probs_cal = apply_temperature(logits, temp)
    confs_cal, preds_cal = probs_cal.max(dim=-1)
    is_correct = preds_cal.eq(labels).float().numpy()
    return {
        "accuracy": float(is_correct.mean()),
        "ece_softmax_T1": compute_ece(probs_raw, labels),
        "ece_temp_scaled": compute_ece(probs_cal, labels),
        "err_auroc_cal_conf": error_detection_auroc(is_correct, (1.0 - confs_cal).numpy()),
    }
