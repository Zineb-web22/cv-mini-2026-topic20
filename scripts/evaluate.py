import os
import pandas as pd


def main():
    res_path = "experiments/results.csv"
    abl_path = "experiments/ablation.csv"
    assert os.path.exists(res_path), "Missing experiments/results.csv"
    assert os.path.exists(abl_path), "Missing experiments/ablation.csv"
    print("=== RESULTS ===")
    print(pd.read_csv(res_path).to_string(index=False))
    print("\n=== ABLATION ===")
    print(pd.read_csv(abl_path).to_string(index=False))


if __name__ == "__main__":
    main()
