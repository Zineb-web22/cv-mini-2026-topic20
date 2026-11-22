import numpy as np
import torch
from src.calibration import fit_temperature, compute_split_conformal_q_hat, apply_temperature
from src.metrics import compute_ece, compute_normalized_entropy, risk_coverage_curve


def test_metrics_and_calibration_shapes():
    torch.manual_seed(42)
    logits = torch.randn(200, 10)
    labels = torch.randint(0, 10, (200,))
    temp = fit_temperature(logits, labels, max_iter=10)
    assert temp > 0
    probs = apply_temperature(logits, temp)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(200), atol=1e-5)
    ece = compute_ece(probs, labels, n_bins=10)
    assert 0.0 <= ece <= 1.0
    ent = compute_normalized_entropy(probs)
    assert ent.shape == (200,)
    q_hat = compute_split_conformal_q_hat(probs, labels, alpha=0.10)
    assert 0.0 <= q_hat <= 1.0
    is_correct = (probs.argmax(dim=-1) == labels).float().numpy()
    covs, sel_accs, risks = risk_coverage_curve(is_correct, ent.numpy(), coverages=[0.5, 1.0])
    assert len(covs) == 2 and len(sel_accs) == 2 and len(risks) == 2
