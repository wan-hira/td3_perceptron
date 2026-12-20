import numpy as np


class Perceptron2D:
    def __init__(self, grid_shape=(4, 5), n_classes=2, threshold=1.0, lr=0.1):
        # Threshold theta fixed to 1.0
        self.threshold = threshold
        # Learning rate (mu) controls how big each weight update is
        self.lr = lr
        # One 4x5 weight grid per output neuron
        self.weights = np.zeros((n_classes, grid_shape[0], grid_shape[1]))

    def step_fn(self, z):
        # Heaviside activation: outputs 1 if potential >= 0, else 0
        return (z >= 0).astype(float)

    def forward(self, grid):
        # Weighted sum on 2D grids 
        weighted_sum = np.sum(self.weights * grid, axis=(1, 2))
        return self.step_fn(weighted_sum - self.threshold)

    def update_weights(self, grid, target):
        # Get current prediction and compute error vector (y_target - y_predicted)
        pred = self.forward(grid)
        error = target - pred

        # reshape error to (2, 1, 1) 
        # only active pixels (1) get their weights updated
        self.weights += self.lr * error[:, None, None] * grid
        return error

if __name__ == "__main__":
    from entry import PATTERN_A, PATTERN_C, TARGET_A, TARGET_C

    net = Perceptron2D(lr=0.1)

    print("Alternating training test:")
    for epoch in range(1, 11):
        err_a = net.update_weights(PATTERN_A, TARGET_A)
        err_c = net.update_weights(PATTERN_C, TARGET_C)
        print(f"Epoch {epoch:2d} | err_A={err_a} | err_C={err_c}")
        if np.all(err_a == 0) and np.all(err_c == 0):
            print(f"Converged at epoch {epoch}.")
            break

    print("Final output for A:", net.forward(PATTERN_A))
    print("Final output for C:", net.forward(PATTERN_C))