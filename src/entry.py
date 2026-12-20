import numpy as np
import matplotlib.pyplot as plt

# 4x5 binary grids (1 = black, 0 = white)
PATTERN_A = np.array([
    [0, 1, 1, 1, 0],
    [0, 1, 0, 1, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 0, 1, 0],
], dtype=float)

PATTERN_C = np.array([
    [0, 1, 1, 1, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 1, 1, 0],
], dtype=float)

TARGET_A = np.array([1.0, 0.0])
TARGET_C = np.array([0.0, 1.0])


def plot_patterns(save_path="results/patterns.png"):
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    patterns = [(PATTERN_A, "Pattern A (target: [1, 0])"),
                (PATTERN_C, "Pattern C (target: [0, 1])")]

    for ax, (grid, title) in zip(axes, patterns):
        ax.imshow(grid, cmap="Greys", vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        # Grid lines to clearly see each pixel
        ax.set_xticks(np.arange(-0.5, grid.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-0.5, grid.shape[0], 1), minor=True)
        ax.grid(which="minor", color="lightgray", linewidth=1)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()


if __name__ == "__main__":
    plot_patterns()
