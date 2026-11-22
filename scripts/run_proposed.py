import numpy as np
import torch
from src.calibration import apply_temperature
from src.metrics import compute_normalized_entropy, error_detection_auroc, risk_coverage_curve


def eval_proposed_abstention(logits: torch.Tensor, labels: torch.Tensor, temp: float, q_hat: float):
    probs_cal = apply_temperature(logits, temp)
    confs_cal, preds_cal = probs_cal.max(dim=-1)
    is_correct = preds_cal.eq(labels).float().numpy()
    unc_ent = compute_normalized_entropy(probs_cal).numpy()
    conf_reject = ((1.0 - confs_cal).numpy() > q_hat).astype(float)
    unc_conf_hybrid = conf_reject + (1.0 - confs_cal).numpy()
    covs, sel_accs, risks = risk_coverage_curve(is_correct, unc_ent)
    return {
        "err_auroc_entropy": error_detection_auroc(is_correct, unc_ent),
        "err_auroc_conformal": error_detection_auroc(is_correct, unc_conf_hybrid),
        "conformal_abstention_rate_qhat": float(conf_reject.mean()),
        "coverages": covs.tolist(),
        "sel_accs_entropy": sel_accs.tolist(),
        "risks_entropy": risks.tolist(),
    }
