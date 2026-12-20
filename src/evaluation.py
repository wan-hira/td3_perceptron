import os
import numpy as np
import matplotlib.pyplot as plt
from entry import PATTERN_A, PATTERN_C, TARGET_A, TARGET_C
from training import train_alternating


def add_noise(grid, p):
    # Flip each pixel (0 <-> 1) independently with probability p
    flip_mask = np.random.rand(*grid.shape) < p
    return np.logical_xor(grid, flip_mask).astype(float)


def evaluate_noise(net, trials=500, save_path="results/noise_robustness.png"):
    # Probabilities from 0% (clean image) to 50% (completely random noise)
    probs = np.linspace(0.0, 0.5, 11)
    acc_a, acc_c, acc_total = [], [], []

    for p in probs:
        ok_a = 0
        ok_c = 0
        for _ in range(trials):
            pred_a = net.forward(add_noise(PATTERN_A, p))
            pred_c = net.forward(add_noise(PATTERN_C, p))
            if np.array_equal(pred_a, TARGET_A):
                ok_a += 1
            if np.array_equal(pred_c, TARGET_C):
                ok_c += 1

        rate_a = 100.0 * ok_a / trials
        rate_c = 100.0 * ok_c / trials
        acc_a.append(rate_a)
        acc_c.append(rate_c)
        acc_total.append((rate_a + rate_c) / 2.0)

    plt.figure(figsize=(7, 4))
    plt.plot(probs, acc_a, marker="o", label="Accuracy on A")
    plt.plot(probs, acc_c, marker="s", label="Accuracy on C")
    plt.plot(probs, acc_total, marker="^", linestyle="--", color="black", label="Average")
    plt.title("Perceptron generalization under noise")
    plt.xlabel("Noise probability p")
    plt.ylabel("Accuracy (%)")
    plt.ylim(-5, 105)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.show()


def shift_grid(grid, d_col=0, d_row=0):
    # Shift pattern inside the 4x5 grid, filling empty borders with 0
    shifted = np.zeros_like(grid)
    rows, cols = grid.shape
    for r in range(rows):
        for c in range(cols):
            nr, nc = r + d_row, c + d_col
            if 0 <= nr < rows and 0 <= nc < cols:
                shifted[nr, nc] = grid[r, c]
    return shifted


def test_transformations(net):
    print("\n--- Translation & rotation tests ---")
    cases = [
        ("A original", PATTERN_A, TARGET_A),
        ("A shifted left", shift_grid(PATTERN_A, d_col=-1), TARGET_A),
        ("A shifted right", shift_grid(PATTERN_A, d_col=+1), TARGET_A),
        ("C original", PATTERN_C, TARGET_C),
        ("C shifted left", shift_grid(PATTERN_C, d_col=-1), TARGET_C),
        ("C shifted right", shift_grid(PATTERN_C, d_col=+1), TARGET_C),
    ]

    for label, mat, target in cases:
        pred = net.forward(mat)
        status = "OK" if np.array_equal(pred, target) else "FAIL"
        print(f"{label:18s} -> pred={pred} | expected={target} [{status}]")

    # rotating a 4x5 matrix by 90° gives 5x4, which doesn't match the 4x5 weights
    # test on a 180° rotation since it preserves the 4x5 shape
    rot_a = np.rot90(PATTERN_A, k=2)
    rot_c = np.rot90(PATTERN_C, k=2)
    print(f"{'A rotated 180°':18s} -> pred={net.forward(rot_a)} | expected={TARGET_A}")
    print(f"{'C rotated 180°':18s} -> pred={net.forward(rot_c)} | expected={TARGET_C}")


if __name__ == "__main__":
    np.random.seed(42)  
    net_alt, _, _ = train_alternating()
    evaluate_noise(net_alt)
    test_transformations(net_alt)
