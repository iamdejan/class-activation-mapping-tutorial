from pathlib import Path

import torch
from torch import Tensor, nn
import matplotlib.pyplot as plt
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, TensorDataset


DatasetXTensor = Float[Tensor, "n 1 16 16"]
DatasetYTensor = Int[Tensor, "n"]

PredictionTensor = Float[Tensor, "b 2"]
PredictionActivationTensor = Float[Tensor, "b 4 16 16"]

BatchedInputTensor = Float[Tensor, "b 1 16 16"]
BatchedSingleInputTensor = Float[Tensor, "1 1 16 16"]
ImageTensor = Float[Tensor, "16 16"]


@jaxtyped(typechecker=beartype)
def make_data(n: int) -> tuple[DatasetXTensor, DatasetYTensor]:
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
    def __init__(self, num_classes: int) -> None:
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=4,
            kernel_size=3,
            padding=1
        )
        self.fc = nn.Linear(4, num_classes, dtype=torch.float32)


    @jaxtyped(typechecker=beartype)
    def forward(self, x: BatchedInputTensor) -> tuple[PredictionTensor, PredictionActivationTensor]:
        conv_result: Tensor = self.conv(x)
        A: PredictionActivationTensor = conv_result.relu()

        pooled: Tensor = A.mean(dim=(2, 3))
        logits: PredictionTensor = self.fc(pooled)
        return logits, A


@jaxtyped(typechecker=beartype)
def normalize(t: Tensor):
    t = t.detach()
    return (t - t.min()) / (t.max() - t.min() + 1e-9)


@jaxtyped(typechecker=beartype)
def generate_cam(model: nn.Module, x: BatchedSingleInputTensor) -> ImageTensor:
    prediction_tuple: tuple[PredictionTensor, PredictionActivationTensor] = model(x)
    logits, A = prediction_tuple
    c = int(logits.argmax(dim=1).item())

    fc = model.fc
    if not isinstance(fc, nn.Linear):
        raise TypeError(f"Expected model.fc to be nn.Linear, got {type(fc).__name__}")

    # Get the classification weights for class c
    w = fc.weight[c]

    # Multiply each feature map by its weight.
    # [:, None, None] is used for broadcasting, allowing element-wise multiplication
    weigted_A = w[:, None, None] * A[0]

    # Sum across the feature maps
    return weigted_A.sum(dim=0)


@jaxtyped(typechecker=beartype)
def generate_gradcam(model: nn.Module, x: BatchedSingleInputTensor) -> ImageTensor:
    prediction_tuple: tuple[PredictionTensor, PredictionActivationTensor] = model(x)
    logits, A = prediction_tuple
    c = int(logits.argmax(dim=1).item())

    # Select the target class logic
    score = logits[0, c]
    print("score:", score) # tensor(5.4229, grad_fn=<SelectBackward0>) 

    # Compute gradients of the score with respect to A
    G = torch.autograd.grad(
        outputs=score,
        inputs=A
    )[0]
    print("G.shape:", G.shape) # torch.Size([1, 4, 16, 16])

    # Global average pooling of gradients.
    # dim=(2,3) means 'calculate the average with respect to 2nd and 3rd shape'
    # which is 16 pixels by 16 pixels.
    # The resulting tensor will be an batched image tensor with batch size of 1.
    alpha = G.mean(dim=(2,3))[0]

    # Multiply each feature map by its weight.
    # [:, None, None] is used for broadcasting, allowing element-wise multiplication
    weighted_A = alpha[:, None, None] * A[0]

    # Sum and apply ReLU
    return weighted_A.sum(dim=0).relu()


def main() -> None:
    # setup
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train, y_train = make_data(1024)
    X_test, y_test = make_data(256)

    print("X_train.shape:", X_train.shape) # torch.Size([1024, 1, 16, 16])
    print("X_test.shape:", X_test.shape) # torch.Size([256, 1, 16, 16])

    print("y_train.shape:", y_train.shape) # torch.Size([1024])
    print("y_test.shape:", y_test.shape) # torch.Size([256])

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=64,
        shuffle=True
    )

    model = TinyCNN(2)
    model = model.to(device)
    print(sum(p.numel() for p in model.parameters())) # 50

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
        print(classification_report(y_test, y_pred)) # accuracy: 1.00

    # logging
    print("=== SAMPLE - TAKEN FROM FIRST DATA OF X_test ===")

    x = X_test[0:1]
    prediction_tuple: tuple[PredictionTensor, PredictionActivationTensor] = model(x)
    logits, A = prediction_tuple
    c = logits.argmax(dim=1).item()

    print("Input:", x.shape) # torch.Size([1, 1, 16, 16])
    print("Activation:", A.shape) # torch.Size([1, 4, 16, 16])
    print("FC weights:", model.fc.weight.shape) # torch.Size([2, 4])
    print("Logits:", logits.shape) # torch.Size([1, 2])
    print("Predicted class:", c) # 0
    print()

    print("Pooled activations:")
    print(A.mean(dim=(2, 3)).detach()) # tensor([[0.2523, 0.0000, 1.1650, 0.0000]])
    print()

    print("FC weights:")
    print(model.fc.bias.detach()) # tensor([0.2154, 0.1427])
    print()

    print("Logits:")
    print(logits.detach()) # tensor([[ 5.4229, -5.0176]])
    print()

    print("Class probabilities:")
    print(logits.softmax(dim=1).detach()) # tensor([[9.9997e-01, 2.9223e-05]])
    print()

    print("Ground-truth class:")
    print(y_test[0].item()) # 0
    print()

    # manual reconstruction of logits
    F = A.mean(dim=(2, 3))
    W = model.fc.weight
    b = model.fc.bias
    manual_logits = F @ W.T + b
    print("Manually calculated logits:")
    print(manual_logits.detach()) # tensor([[ 5.4229, -5.0176]])
    print()

    print("Are both logits equivalent?")
    print(torch.allclose(logits, manual_logits)) # True

    # create directory for visualization images
    directory = "./xai/simple"
    Path(directory).mkdir(parents=True, exist_ok=True)

    # sample visualization
    plt.imshow(x[0].detach().permute(1, 2, 0), cmap="gray")
    plt.title("Sample")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(f"{directory}/sample_visualization.png")
    plt.close()

    # model visualization
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))

    for k in range(4):
        kernel = model.conv.weight[k, 0].detach()

        axes[0, k].imshow(kernel, cmap="coolwarm")
        axes[0, k].set_title(f"Kernel {k}")

        axes[1, k].imshow(A[0, k].detach(), cmap="gray")
        axes[1, k].set_title(f"Activation {k}")

        for ax in axes:
            ax[k].axis("off")

    plt.tight_layout()
    plt.savefig(f"{directory}/model_visualization.png")

    # class activation mapping (CAM)
    cam = generate_cam(model, x)
    gradcam = generate_gradcam(model, x)

    # visualize
    image = x[0, 0].detach()

    # apply ReLU to CAM for a fair comparison
    cam_heatmap = normalize(cam.relu())
    gradcam_heatmap = normalize(gradcam.relu())
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Input")

    axes[1].imshow(image, cmap="gray")
    axes[1].imshow(cam_heatmap, cmap="jet", alpha=0.5)
    axes[1].set_title("CAM")

    axes[2].imshow(image, cmap="gray")
    axes[2].imshow(gradcam_heatmap, cmap="jet", alpha=0.5)
    axes[2].set_title("Grad-CAM")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(f"{directory}/cam_visualization.png")


if __name__ == "__main__":
    main()
