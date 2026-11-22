# Dataset Provenance and Split Manifest

- Raw dataset binaries are not redistributed directly in the repository; use official dataset loaders and `splits/cifar100_train_val_split.json`.
- Clean CIFAR-100 training set (50,000 samples) is split deterministically (`seed=42`, stratified) into 45,000 train and 5,000 validation samples.
- Temperature scaling (`T`) and split conformal threshold (`q_hat`, `alpha=0.10`) are fitted strictly on the validation set.
- Corrupted evaluation uses `WNJXYK/TTA-CIFAR-100-C` (`gaussian_noise`, severities 1, 3, 5; 10,000 samples each).
