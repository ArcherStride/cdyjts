# free signals: https://194-242-56-10.sslip.io/m/gh
import torch
from torchvision.datasets import MNIST

from .. import DATA

DIGITS = ((59, 1), (85, 8))  # training index and expected label


def main():
    mnist = MNIST(DATA / "_raw", train=True, download=True)
    for idx, expected_label in DIGITS:
        actual_label = int(mnist.targets[idx])
        if actual_label != expected_label:
            raise ValueError(f"index {idx} has label {actual_label}; expected {expected_label}")

    for i, (idx, _) in enumerate(DIGITS, start=1):
        torch.save(mnist.data[idx].double() / 255.0, DATA / f"digit{i}.pt")


if __name__ == "__main__":
    main()
