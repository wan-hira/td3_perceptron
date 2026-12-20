import os
import numpy as np
import matplotlib.pyplot as plt
from training import train_alternating


def plot_learned_weights(net, save_path="results/learned_weights.png"):
    # Symmetric color scale centered at 0 so negative and positive weights stand out
    vmax = np.max(np.abs(net.weights))
    vmin = -vmax

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), constrained_layout=True)
    titles = ["Weights for neuron A", "Weights for neuron C"]

    for idx, (ax, title) in enumerate(zip(axes, titles)):
        w_grid = net.weights[idx]
        im = ax.imshow(w_grid, cmap="coolwarm", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10)

        for r in range(w_grid.shape[0]):
            for c in range(w_grid.shape[1]):
                ax.text(c, r, f"{w_grid[r, c]:.1f}", ha="center", va="center",
                        color="black", fontsize=8)

        ax.set_xticks([])
        ax.set_yticks([])

    fig.colorbar(im, ax=axes, shrink=0.85, label="Weight value")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.show()


if __name__ == "__main__":
    net_alt, _, _ = train_alternating()
    plot_learned_weights(net_alt)
