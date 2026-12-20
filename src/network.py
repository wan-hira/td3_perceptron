import numpy as np


class Perceptron2D:
    def __init__(self, grid_shape=(4, 5), n_classes=2, threshold=1.0):
        self.threshold = threshold
        # One 4x5 weight grid per output neuron
        self.weights = np.zeros((n_classes, grid_shape[0], grid_shape[1]))

    def step_fn(self, z):
        return (z >= 0).astype(float)

    def forward(self, grid):
        # Weighted sum on 2D grids 
        weighted_sum = np.sum(self.weights * grid, axis=(1, 2))
        return self.step_fn(weighted_sum - self.threshold)


if __name__ == "__main__":
    from entry import PATTERN_A, PATTERN_C

    net = Perceptron2D()
    print("Output for A (before training):", net.forward(PATTERN_A))
    print("Output for C (before training):", net.forward(PATTERN_C))
