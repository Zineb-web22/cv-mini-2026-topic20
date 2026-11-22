# Topic 20: Uncertainty-Aware Visual Perception and Decision-Making

Six-week computer vision mini-research project (Subject 20) evaluating post-hoc calibration (`Temperature Scaling`), normalized entropy abstention, and split conformal abstention on frozen `google/siglip2-base-patch16-224` visual features trained on clean `CIFAR-100` (45k train / 5k val, seed=42) and evaluated under `CIFAR-100-C` Gaussian noise corruptions (severities 1, 3, 5).

## Setup & Run Commands

```bash
pip install -r requirements.txt
pytest tests/test_uncertainty.py
python -m scripts.evaluate
```
