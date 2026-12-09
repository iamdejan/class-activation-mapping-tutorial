import torch
from torch import Tensor, nn
import matplotlib.pyplot as plt
from beartype import beartype
from jaxtyping import jaxtyped

from torch.utils.data import DataLoader, TensorDataset


@jaxtyped(typechecker=beartype)
def make_data(n: int) -> tuple[Tensor, Tensor]:
    X = 0.05 * torch.rand(n, 1, 16, 16)
    y = torch.randint(0, 2, (n,))

    for i, label in enumerate(y):
        r = torch.randint(1, 6, ()).item()
        c = torch.randint(1, 6, ()).item()

        if label == 0:
            # horizontal line
            X[i, 0, r:r+2, c:c+10] = 1
        else:
            # vertical line
            X[i, 0, r:r+10, c:c+2] = 1

    return X, y


def main() -> None:
    torch.manual_seed(0)
    X_train, y_train = make_data(1024)
    X_test, y_test = make_data(256)

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=64,
        shuffle=True
    )
    _ = loader


if __name__ == "__main__":
    main()
