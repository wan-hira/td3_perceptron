import os
import numpy as np
import matplotlib.pyplot as plt
from entry import PATTERN_A, PATTERN_C, TARGET_A, TARGET_C
from network import Perceptron2D


def error_score(err_vec):
    # Total error across both output neurons (0 = exact match, 1 or 2 = wrong)
    return float(np.sum(np.abs(err_vec)))


def train_sequential(lr=0.1, max_steps=30):
    net = Perceptron2D(lr=lr)
    hist_a, hist_c = [], []

    # train only on A until it is classified correctly
    for _ in range(max_steps):
        err_a = net.update_weights(PATTERN_A, TARGET_A)
        # Check current error on C without updating weights on it
        err_c = TARGET_C - net.forward(PATTERN_C)
        hist_a.append(error_score(err_a))
        hist_c.append(error_score(err_c))
        if error_score(err_a) == 0:
            break

    # train only on C until it is classified correctly
    for _ in range(max_steps):
        err_c = net.update_weights(PATTERN_C, TARGET_C)
        # Check if A is still remembered or forgotten
        err_a = TARGET_A - net.forward(PATTERN_A)
        hist_a.append(error_score(err_a))
        hist_c.append(error_score(err_c))
        if error_score(err_c) == 0:
            break

    return net, hist_a, hist_c


def train_alternating(lr=0.1, max_epochs=30):
    net = Perceptron2D(lr=lr)
    hist_a, hist_c = [], []

    for _ in range(max_epochs):
        err_a = net.update_weights(PATTERN_A, TARGET_A)
        err_c = net.update_weights(PATTERN_C, TARGET_C)
        hist_a.append(error_score(err_a))
        hist_c.append(error_score(err_c))
        if error_score(err_a) == 0 and error_score(err_c) == 0:
            break

    return net, hist_a, hist_c


def plot_training_curves(save_path="results/training_comparison.png"):
    net_seq, seq_a, seq_c = train_sequential()
    net_alt, alt_a, alt_c = train_alternating()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Sequential training
    steps_seq = np.arange(1, len(seq_a) + 1)
    axes[0].plot(steps_seq, seq_a, marker="o", label="Error on A")
    axes[0].plot(steps_seq, seq_c, marker="s", label="Error on C")
    axes[0].set_title("Sequential training (A then C)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Total absolute error")
    axes[0].set_ylim(-0.1, 2.2)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    # Alternating training
    epochs_alt = np.arange(1, len(alt_a) + 1)
    axes[1].plot(epochs_alt, alt_a, marker="o", label="Error on A")
    axes[1].plot(epochs_alt, alt_c, marker="s", label="Error on C")
    axes[1].set_title("Alternating training (A, C, A, C...)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Total absolute error")
    axes[1].set_ylim(-0.1, 2.2)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.show()

    # Print final check 
    print("--- Final predictions ---")
    print(f"Sequential -> A: {net_seq.forward(PATTERN_A)}, C: {net_seq.forward(PATTERN_C)}")
    print(f"Alternating -> A: {net_alt.forward(PATTERN_A)}, C: {net_alt.forward(PATTERN_C)}")


if __name__ == "__main__":
    plot_training_curves()
