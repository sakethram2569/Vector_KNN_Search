"""Draw a test image next to its nearest training images.

Usage (indices as printed by `make run-demo`):
    python tools/show_neighbours.py 0 18094 53939 18352 52468 15081
writes results/neighbours.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def read_rows(path, wanted):
    """Return {index: (label, pixels)} for the wanted 0-based data rows (header skipped)."""
    wanted = set(wanted)
    found = {}
    with open(path) as f:
        next(f)                                    # header line
        for i, line in enumerate(f):
            if i in wanted:
                values = [int(v) for v in line.split(",")]
                found[i] = (values[0], values[1:])
                if len(found) == len(wanted):
                    break
    return found


test_index, train_indices = int(sys.argv[1]), [int(a) for a in sys.argv[2:]]
test = read_rows("data/fashion-mnist_test.csv", [test_index])[test_index]
train = read_rows("data/fashion-mnist_train.csv", train_indices)

fig, axes = plt.subplots(1, len(train_indices) + 1, figsize=(2.0 * (len(train_indices) + 1), 2.6), dpi=150)
panels = [(f"query (test {test_index})\n{CLASSES[test[0]]}", test[1])]
panels += [(f"#{n} train {i}\n{CLASSES[train[i][0]]}", train[i][1]) for n, i in enumerate(train_indices, 1)]
for ax, (title, pixels) in zip(axes, panels):
    ax.imshow([pixels[r * 28:(r + 1) * 28] for r in range(28)], cmap="gray_r")
    ax.set_title(title, fontsize=9)
    ax.axis("off")
fig.suptitle("Brute-force 5-NN on Fashion-MNIST (784-dim pixel vectors)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.9])
fig.savefig("results/neighbours.png")
print("Wrote results/neighbours.png")
