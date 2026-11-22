# Research Protocol — Subject 20

- **Research Question:** Can calibrated prediction confidence reliably identify uncertain examples under visual corruptions?
- **Operational Scope:** Frozen `google/siglip2-base-patch16-224` visual encoder + linear classifier on clean CIFAR-100 train features; calibration strictly on validation split; evaluation on `CIFAR-100-C` (`gaussian_noise` severities 1, 3, 5) using softmax confidence, temperature scaling, normalized entropy, and split conformal abstention.
- **Primary Metrics:** ECE, Error-Detection AUROC, Risk-Coverage curves, Selective Accuracy.
- **Ablations:** Corruption intensity (severities 1, 3, 5) and rejection rate (0.0, 0.1, 0.2, 0.3, 0.5).
