# Limitations and Non-Claims

- This mini-project evaluates post-hoc calibration and abstention on frozen visual embeddings under `CIFAR-100-C` Gaussian noise corruptions; full autonomous navigation or physical control is out of scope.
- Temperature scaling tuned on clean validation (`T < 1`) lowers ECE on clean validation data but can increase overconfidence/ECE under severe noise when accuracy drops sharply.
- Results are bounded to the evaluated dataset splits, model checkpoint, and random seed (42).
