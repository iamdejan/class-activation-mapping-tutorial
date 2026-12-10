from pathlib import Path

import torch
from torch import Tensor, nn
import matplotlib.pyplot as plt
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST


DatasetXTensor = Float[Tensor, "n 1 28 28"]
DatasetYTensor = Int[Tensor, "n"]

PredictionTensor = Float[Tensor, "b 10"]
PredictionActivationTensor = Float[Tensor, "b 4 28 28"]

BatchedInputTensor = Float[Tensor, "b 1 28 28"]
BatchedSingleInputTensor = Float[Tensor, "1 1 28 28"]
ImageTensor = Float[Tensor, "28 28"]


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
    c = logits.argmax(dim=1).item()

    # Get the classification weights for class c
    w = model.fc.weight[c]

    # Multiply each feature map by its weight.
    # [:, None, None] is used for broadcasting, allowing element-wise multiplication
    weigted_A = w[:, None, None] * A[0]

    # Sum across the feature maps
    return weigted_A.sum(dim=0)


@jaxtyped(typechecker=beartype)
def generate_gradcam(model: nn.Module, x: BatchedSingleInputTensor) -> ImageTensor:
    prediction_tuple: tuple[PredictionTensor, PredictionActivationTensor] = model(x)
    logits, A = prediction_tuple
    c = logits.argmax(dim=1).item()

    # Select the target class logic
    score = logits[0, c]

    # Compute gradients of the score with respect to A
    G = torch.autograd.grad(
        outputs=score,
        inputs=A
    )[0]
    print("G.shape:", G.shape) # torch.Size([1, 4, 28, 28])

    # Global average pooling of gradients.
    # dim=(2,3) means 'calculate the average with respect to 2nd and 3rd shape'
    # which is 28 pixels by 28 pixels.
    # The resulting tensor will be an batched image tensor with batch size of 1.
    alpha = G.mean(dim=(2,3))[0]

    # Multiply each feature map by its weight.
    # [:, None, None] is used for broadcasting, allowing element-wise multiplication
    weighted_A = alpha[:, None, None] * A[0]

    # Sum and apply ReLU
    return weighted_A.sum(dim=0).relu()


def main() -> None:
    # setup model
    torch.manual_seed(0)

    # download dataset
    Path("./data").mkdir(parents=True, exist_ok=True)
    train_dataset = MNIST(
        root="./data",
        train=True,
        download=True,
    )
    test_dataset = MNIST(
        root="./data",
        train=False,
        download=True,
    )

    X_train = train_dataset.data.unsqueeze(dim=1).float() / 255.0
    X_test = test_dataset.data.unsqueeze(dim=1).float() / 255.0
    print("X_train.shape:", X_train.shape) # torch.Size([60000, 1, 28, 28])
    print("X_test.shape:", X_test.shape) # torch.Size([10000, 1, 28, 28])

    y_train = train_dataset.targets
    y_test = test_dataset.targets
    print("y_train.shape:", y_train.shape) # torch.Size([60000])
    print("y_test.shape:", y_test.shape) # torch.Size([10000])

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=128,
        shuffle=True,
    )

    model = TinyCNN(10)
    print(sum(p.numel() for p in model.parameters())) # 90

    # train model
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.005
    )
    criterion = nn.CrossEntropyLoss()
    
    model.train()

    for epoch in range(100):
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
    #               precision    recall  f1-score   support
    #
    #            0       0.59      0.66      0.62       980
    #            1       0.89      0.96      0.92      1135
    #            2       0.33      0.23      0.27      1032
    #            3       0.40      0.56      0.47      1010
    #            4       0.48      0.57      0.52       982
    #            5       0.54      0.42      0.47       892
    #            6       0.22      0.18      0.20       958
    #            7       0.41      0.63      0.50      1028
    #            8       0.38      0.44      0.41       974
    #            9       0.44      0.06      0.10      1009
    #
    #     accuracy                           0.48     10000
    #    macro avg       0.47      0.47      0.45     10000
    # weighted avg       0.47      0.48      0.45     10000

    # logging
    print("=== SAMPLE - TAKEN FROM FIRST DATA OF X_test ===")

    x = X_test[0:1]
    prediction_tuple: tuple[PredictionTensor, PredictionActivationTensor] = model(x)
    logits, A = prediction_tuple
    c = logits.argmax(dim=1).item()

    print("Input:", x.shape) # torch.Size([1, 1, 28, 28])
    print("Activation:", A.shape) # torch.Size([1, 4, 28, 28])
    print("FC weights:", model.fc.weight.shape) # torch.Size([10, 4])
    print("Logits:", logits.shape) # torch.Size([1, 10])
    print("Predicted class:", c) # 7
    print()

    print("Pooled activations:")
    print(A.mean(dim=(2, 3)).detach()) # tensor([[5.8861, 8.4613, 7.0782, 0.4574]])
    print()

    print("FC weights:")
    print(model.fc.bias.detach()) # tensor([ 0.1087, -2.4266,  1.5706,  1.7150, -1.9630,  2.5615, -0.8104, -0.4936, -0.8967, -1.5009])
    print()

    print("Logits:")
    print(logits.detach()) # tensor([[-7.2631, -2.4791, -2.5281, -2.7069, -3.1382, -3.1411, -2.4648, -0.6552, -3.5717, -1.9251]])
    print()

    print("Class probabilities:")
    print(logits.softmax(dim=1).detach()) # tensor([[0.0006, 0.0765, 0.0728, 0.0609, 0.0396, 0.0394, 0.0776, 0.4739, 0.0256, 0.1331]])
    print()

    print("Ground-truth class:")
    print(y_test[0].item()) # 7
    print()

    # manual reconstruction of logits
    F = A.mean(dim=(2, 3))
    W = model.fc.weight
    b = model.fc.bias
    manual_logits = F @ W.T + b
    print("Manually calculated logits:")
    print(manual_logits.detach()) # tensor([[-7.2631, -2.4791, -2.5281, -2.7069, -3.1382, -3.1411, -2.4648, -0.6552, -3.5717, -1.9251]])
    print()

    print("Are both logits equivalent?")
    print(torch.allclose(logits, manual_logits)) # True

    # create directory for visualization images
    directory = "./xai/mnist"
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
