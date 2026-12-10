from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn
import matplotlib.pyplot as plt
from beartype import beartype
from jaxtyping import Float, jaxtyped
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10


CONVOLUTION_LAYER_CHANNELS = [4, 8, 16]


PredictionTensor = Float[Tensor, "b 10"]
PredictionActivationTensor = Float[Tensor, "b 16 32 32"]

BatchedInputTensor = Float[Tensor, "b 3 32 32"]
BatchedSingleInputTensor = Float[Tensor, "1 3 32 32"]
ImageTensor = Float[Tensor, "32 32"]


def find_last_convolution_layer(sequential: nn.Sequential) -> nn.Conv2d | None:
    for i in reversed(range(len(sequential))):
        layer = sequential[i]
        if isinstance(layer, nn.Conv2d):
            return cast(nn.Conv2d, layer)
    return None


class TinyCNN(nn.Module):
    def __init__(self, image_channels: int, num_classes: int) -> None:
        super().__init__()

        seq: list[nn.Module] = []
        for channel in CONVOLUTION_LAYER_CHANNELS:
            if len(seq) == 0:
                in_ch = image_channels
            else:
                in_ch = cast(int, seq[-2].out_channels)
            out_ch = channel
            conv = nn.Conv2d(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=3,
                padding=1,
                padding_mode="reflect"
            )
            seq.append(conv)
            seq.append(nn.ReLU())
        self.sequential: nn.Sequential = nn.Sequential(*seq)

        self.fc = nn.Linear(CONVOLUTION_LAYER_CHANNELS[-1], num_classes, dtype=torch.float32)


    @jaxtyped(typechecker=beartype)
    def forward(self, x: BatchedInputTensor) -> tuple[PredictionTensor, PredictionActivationTensor]:
        A: PredictionActivationTensor = self.sequential(x)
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
    print("score:", score) # tensor(2.6698, grad_fn=<SelectBackward0>)

    # Compute gradients of the score with respect to A
    G = torch.autograd.grad(
        outputs=score,
        inputs=A
    )[0]
    print("G.shape:", G.shape) # torch.Size([1, 16, 32, 32])

    # Global average pooling of gradients.
    # dim=(2,3) means 'calculate the average with respect to 2nd and 3rd shape'
    # which is 32 pixels by 32 pixels.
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

    # download dataset
    Path("./data").mkdir(parents=True, exist_ok=True)
    train_dataset = CIFAR10(
        root="./data",
        train=True,
        download=True,
    )
    test_dataset = CIFAR10(
        root="./data",
        train=False,
        download=True,
    )

    X_train = torch.from_numpy(train_dataset.data).permute(0, 3, 1, 2).float() / 255.0
    X_test = torch.from_numpy(test_dataset.data).permute(0, 3, 1, 2).float() / 255.0
    print("X_train.shape:", X_train.shape) # torch.Size([50000, 3, 32, 32])
    print("X_test.shape:", X_test.shape) # torch.Size([10000, 3, 32, 32])

    y_train = torch.tensor(train_dataset.targets)
    y_test = torch.tensor(test_dataset.targets)
    print("y_train.shape:", y_train.shape) # torch.Size([50000])
    print("y_test.shape:", y_test.shape) #  torch.Size([10000])

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=128,
        shuffle=True,
    )

    model = TinyCNN(int(X_train.shape[1]), 10)
    model = model.to(device)
    print(sum(p.numel() for p in model.parameters())) # 1746

    # train model
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.005
    )
    criterion = nn.CrossEntropyLoss()
    
    model.train()

    for epoch in range(60):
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

    #            0       0.52      0.62      0.57      1000
    #            1       0.69      0.63      0.66      1000
    #            2       0.47      0.41      0.44      1000
    #            3       0.37      0.22      0.27      1000
    #            4       0.46      0.52      0.49      1000
    #            5       0.44      0.55      0.49      1000
    #            6       0.62      0.63      0.63      1000
    #            7       0.60      0.56      0.58      1000
    #            8       0.60      0.61      0.61      1000
    #            9       0.61      0.66      0.63      1000

    #     accuracy                           0.54     10000
    #    macro avg       0.54      0.54      0.54     10000
    # weighted avg       0.54      0.54      0.54     10000

    # logging
    print("=== SAMPLE - TAKEN FROM FIRST DATA OF X_test ===")

    x = X_test[0:1]
    prediction_tuple: tuple[PredictionTensor, PredictionActivationTensor] = model(x)
    logits, A = prediction_tuple
    c = logits.argmax(dim=1).item()

    print("Input:", x.shape) # torch.Size([1, 3, 32, 32])
    print("Activation (last layer):", A.shape) # torch.Size([1, 16, 32, 32])
    print("FC weights:", model.fc.weight.shape) # torch.Size([10, 16])
    print("Logits:", logits.shape) # torch.Size([1, 10])
    print("Predicted class:", c) # 6
    print()

    print("Pooled activations:")
    # tensor([[1.9065, 0.0000, 3.0696, 0.8215, 5.2269, 0.6880, 4.1063, 0.0000, 2.2342,
    #          0.0000, 0.0000, 1.2802, 0.1199, 0.5428, 2.4054, 0.0000]])
    print(A.mean(dim=(2, 3)).detach())
    print()

    print("FC weights:")
    # tensor([-0.3798,  0.3490,  0.1767,  1.3350,  0.1499,  0.0546,  0.9960, -2.5929,
    #          1.0885, -0.8292])
    print(model.fc.bias.detach())
    print()

    print("Logits:")
    # tensor([[-0.8771, -4.8035,  0.6461,  1.0957,  0.4465,  0.3629,  2.6698, -2.1621,
    #          -0.6483, -3.6389]])
    print(logits.detach())
    print()

    print("Class probabilities:")
    # tensor([[1.7757e-02, 3.5009e-04, 8.1455e-02, 1.2770e-01, 6.6716e-02, 6.1362e-02,
    #          6.1631e-01, 4.9126e-03, 2.2323e-02, 1.1219e-03]])
    print(logits.softmax(dim=1).detach())
    print()

    print("Ground-truth class:")
    print(y_test[0].item()) # 3
    print()

    # manual reconstruction of logits
    F = A.mean(dim=(2, 3))
    W = model.fc.weight
    b = model.fc.bias
    manual_logits = F @ W.T + b
    print("Manually calculated logits:")
    # tensor([[-0.8771, -4.8035,  0.6461,  1.0957,  0.4465,  0.3629,  2.6698, -2.1621,
    #          -0.6483, -3.6389]])
    print(manual_logits.detach())
    print()

    print("Are both logits equivalent?")
    print(torch.allclose(logits, manual_logits)) # True

    # create directory for visualization images
    directory = "./xai/cifar10"
    Path(directory).mkdir(parents=True, exist_ok=True)

    # sample visualization
    plt.imshow(x[0].detach().permute(1, 2, 0), cmap="gray")
    plt.title("Sample")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(f"{directory}/sample_visualization.png")
    plt.close()

    # model visualization
    fig, axes = plt.subplots(2, CONVOLUTION_LAYER_CHANNELS[-1], figsize=(60, 5))

    last_conv_layer = find_last_convolution_layer(model.sequential)
    if not isinstance(last_conv_layer, nn.Conv2d):
        raise TypeError("Expected model.sequential to have nn.Conv2d layer")

    all_weights = last_conv_layer.weight.detach()
    weight_max = all_weights.abs().max().item()
    activation_max = max(A.max().item(), 1e-8)

    for k in range(CONVOLUTION_LAYER_CHANNELS[-1]):
        kernel = last_conv_layer.weight[k, 0].detach().cpu()

        axes[0, k].imshow(kernel, cmap="coolwarm", vmin=-weight_max, vmax=weight_max)
        axes[0, k].set_title(f"Kernel {k}")

        axes[1, k].imshow(A[0, k].detach(), cmap="gray", vmin=0, vmax=activation_max)
        axes[1, k].set_title(f"Activation {k}")

        for ax in axes:
            ax[k].axis("off")

    plt.tight_layout()
    plt.savefig(f"{directory}/model_visualization.png")

    # class activation mapping (CAM)
    cam = generate_cam(model, x)
    gradcam = generate_gradcam(model, x)

    # visualize
    image = x[0].detach().cpu().permute(1, 2, 0)
    
    signed_cam = cam.detach().cpu()
    cam_limit = max(signed_cam.abs().max().item(), 1e-8)

    # apply ReLU to CAM for a fair comparison
    cam_heatmap = normalize(cam.relu()).cpu()
    gradcam_heatmap = normalize(gradcam.relu()).cpu()
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    axes[0].imshow(image)
    axes[0].set_title("Input")

    signed_plot = axes[1].imshow(signed_cam, cmap="coolwarm", vmin=-cam_limit, vmax=cam_limit)
    axes[1].set_title("Signed CAM")
    fig.colorbar(signed_plot, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(image)
    axes[2].imshow(cam_heatmap, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    axes[2].set_title("CAM + ReLU")

    axes[3].imshow(gradcam_heatmap, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    axes[3].set_title("Grad-CAM")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(f"{directory}/cam_visualization.png")
    plt.close()


if __name__ == "__main__":
    main()
