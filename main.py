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

    x = X_test[0:1]
    logits, A = model(x)
    c = logits.argmax(dim=1).item()

    print("Input: ", x.shape)
    print("Activation: ", A.shape)
    print("FC weights: ", model.fc.weight.shape)
    print("Logits: ", logits.shape)
    print("Predicted class:", c)

    plt.imshow(x[0].detach().permute(1, 2, 0), cmap="gray")
    plt.title("Sample")
    plt.savefig("sample_visualization.png")
    plt.close()

    # visualization
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))

    for k in range(4):
        kernel = model.conv.weight[k, 0].detach()

        axes[0, k].imshow(kernel, cmap="coolwarm")
        axes[0, k].set_title(f"Kernel {k}")

        axes[1, k].imshow(A[0, k].detach(), cmap="gray")
        axes[1, k].set_title(f"Activation {k}")

        axes[0, k].axis("off")
        axes[1, k].axis("off")

    plt.tight_layout()
    plt.savefig("model_visualization.png")


if __name__ == "__main__":
    main()
