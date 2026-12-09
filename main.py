import torch
from torch import Tensor, nn
import matplotlib.pyplot as plt
from beartype import beartype
from jaxtyping import jaxtyped
from sklearn.metrics import classification_report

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


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=4,
            kernel_size=3,
            padding=1
        )
        self.fc = nn.Linear(4, 2)


    def forward(self, x):
        A = self.conv(x).relu()

        pooled = A.mean(dim=(2, 3))

        logits = self.fc(pooled)

        return logits, A


def main() -> None:
    # setup model
    torch.manual_seed(0)
    X_train, y_train = make_data(1024)
    X_test, y_test = make_data(256)

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=64,
        shuffle=True
    )

    model = TinyCNN()
    print(sum(p.numel() for p in model.parameters()))

    # train model
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.03
    )
    criterion = nn.CrossEntropyLoss()
    
    model.train()

    for epoch in range(200):
        for x, y in loader:
            logits, _ = model(x)

            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        print(f"Epoch {epoch + 1}: {loss.item():.8f}")

    # evaluate model
    model.eval()

    with torch.inference_mode(mode=True):
        logits, _ = model(X_test)
        y_pred = logits.argmax(dim=1)
        print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
