"""Run lab4 experiments and dump metrics for conclusions."""
import copy
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from sklearn.metrics import classification_report, confusion_matrix

OUT = Path(__file__).parent / "_run_out"
OUT.mkdir(exist_ok=True)
results = {}

torch.set_num_threads(max(1, torch.get_num_threads()))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)
if device.type == "cuda":
    print("gpu:", torch.cuda.get_device_name(0))

IMG_SIZE = 64
train_transform = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ]
)
test_transform = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ]
)
batch_size = 32

trainset = torchvision.datasets.OxfordIIITPet(
    root="./data",
    split="trainval",
    target_types="binary-category",
    download=True,
    transform=train_transform,
)
trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=batch_size, shuffle=True, num_workers=0
)
testset = torchvision.datasets.OxfordIIITPet(
    root="./data",
    split="test",
    target_types="binary-category",
    download=True,
    transform=test_transform,
)
testloader = torch.utils.data.DataLoader(
    testset, batch_size=batch_size, shuffle=True, num_workers=0
)
classes = ("cat", "dog")
print(f"train {len(trainset)} test {len(testset)}")

n_dog = sum(1 for _, y in testset if y == 1)
n_cat = len(testset) - n_dog
results["baseline_always_dog"] = 100 * n_dog / len(testset)
results["test_counts"] = {"cat": n_cat, "dog": n_dog}
print("always-dog baseline:", results["baseline_always_dog"])


class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 20, kernel_size=5)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(20, 50, kernel_size=5)
        self.fc1 = nn.Linear(50 * 13 * 13, 300)
        self.fc2 = nn.Linear(300, 100)
        self.fc3 = nn.Linear(100, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


lenet = LeNet()
param_num = sum(p.numel() for p in lenet.parameters())
assert param_num == 2592172
assert lenet(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)).shape == (1, 2)
print("LeNet ok")

net = LeNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(net.parameters(), lr=1e-3)

net.train()
losses = []
t0 = time.time()
for epoch in range(15):
    running_loss = 0.0
    for inputs, labels in trainloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    avg = running_loss / len(trainloader)
    losses.append(avg)
    print(f"Epoch {epoch + 1}, loss: {avg:.4f}")
results["lenet_losses"] = losses
results["lenet_train_time_s"] = round(time.time() - t0, 1)

correct = 0
total = 0
net.eval()
with torch.no_grad():
    for images, labels in testloader:
        outputs = net(images.to(device))
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels.to(device)).sum().item()
results["lenet_acc"] = 100 * correct / total
print("LeNet acc:", results["lenet_acc"])

correct_pred = {c: 0 for c in classes}
total_pred = {c: 0 for c in classes}
with torch.no_grad():
    for images, labels in testloader:
        outputs = net(images.to(device))
        _, predictions = torch.max(outputs, 1)
        for label, prediction in zip(labels, predictions.cpu()):
            classname = classes[label.item()]
            if label.item() == prediction.item():
                correct_pred[classname] += 1
            total_pred[classname] += 1
results["lenet_per_class"] = {
    c: 100 * correct_pred[c] / total_pred[c] for c in classes
}
print("per class:", results["lenet_per_class"])


def get_predictions(model, loader):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            y_pred.append(outputs.argmax(dim=1).cpu())
            y_true.append(labels)
    return torch.cat(y_true).numpy(), torch.cat(y_pred).numpy()


y_true, y_pred = get_predictions(net, testloader)
results["lenet_report"] = classification_report(
    y_true, y_pred, target_names=classes, digits=3, output_dict=True
)
results["lenet_cm"] = confusion_matrix(y_true, y_pred).tolist()
print(classification_report(y_true, y_pred, target_names=classes, digits=3))

# ---- transfer learning ----
torch.manual_seed(17)
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
train_augs = torchvision.transforms.Compose(
    [
        torchvision.transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
        normalize,
    ]
)
test_augs = torchvision.transforms.Compose(
    [
        torchvision.transforms.Resize(256),
        torchvision.transforms.CenterCrop(224),
        torchvision.transforms.ToTensor(),
        normalize,
    ]
)

pet_train = torchvision.datasets.OxfordIIITPet(
    root="./data", split="trainval", target_types="category", download=True, transform=train_augs
)
pet_test = torchvision.datasets.OxfordIIITPet(
    root="./data", split="test", target_types="category", download=True, transform=test_augs
)
train_iter = torch.utils.data.DataLoader(pet_train, batch_size=batch_size, shuffle=True, num_workers=0)
test_iter = torch.utils.data.DataLoader(pet_test, batch_size=batch_size, shuffle=False, num_workers=0)
breed_names = pet_train.classes
num_classes = len(breed_names)
print(num_classes, "breeds")

pretrained_net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)


def train_model(model, dataloaders, criterion, optimizer, num_epochs=25):
    since = time.time()
    val_acc_history = []
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    last_train_acc = 0.0

    for epoch in range(1, num_epochs + 1):
        print("Epoch {}/{}".format(epoch, num_epochs))
        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()
            running_loss = 0.0
            running_corrects = 0
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    _, preds = torch.max(outputs, 1)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data).item()
            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects / len(dataloaders[phase].dataset)
            print("{} Loss: {:.4f} Acc: {:.4f}".format(phase, epoch_loss, epoch_acc))
            if phase == "train":
                last_train_acc = epoch_acc
            if phase == "val" and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
            if phase == "val":
                val_acc_history.append(epoch_acc)
        print()
    print("Training complete in {:.0f}m {:.0f}s".format((time.time() - since) // 60, (time.time() - since) % 60))
    print("Best val Acc: {:4f}".format(best_acc))
    model.load_state_dict(best_model_wts)
    return model, val_acc_history, last_train_acc, best_acc


tl_net = copy.deepcopy(pretrained_net)
for param in tl_net.parameters():
    param.requires_grad = False
tl_net.fc = nn.Linear(tl_net.fc.in_features, num_classes)
optimizer = optim.Adam(tl_net.fc.parameters(), lr=1e-3)
trainable_params = sum(p.numel() for p in tl_net.parameters() if p.requires_grad)
assert tl_net.fc.out_features == num_classes
assert trainable_params == 2048 * num_classes + num_classes
print("TL setup ok")

tl_net = tl_net.to(device)
criterion = nn.CrossEntropyLoss()
tl_net, hist_tl, tl_last_train, tl_best = train_model(
    tl_net, {"train": train_iter, "val": test_iter}, criterion, optimizer, num_epochs=7
)
results["tl_hist"] = hist_tl
results["tl_best_val"] = tl_best
results["tl_last_train"] = tl_last_train


def most_confused(y_true, y_pred, class_names, k=10):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    np.fill_diagonal(cm, 0)
    pairs = []
    for idx in np.argsort(cm, axis=None)[::-1][:k]:
        t, p = np.unravel_index(idx, cm.shape)
        pairs.append({"true": class_names[t], "pred": class_names[p], "n": int(cm[t, p])})
        print(f"{class_names[t]:28s} -> {class_names[p]:28s} {cm[t, p]:3d} razy")
    return pairs


y_true_tl, y_pred_tl = get_predictions(tl_net, test_iter)
results["tl_report"] = classification_report(
    y_true_tl, y_pred_tl, target_names=breed_names, digits=3, output_dict=True
)
results["tl_confused"] = most_confused(y_true_tl, y_pred_tl, breed_names)
breed_to_species = {}
raw2 = torchvision.datasets.OxfordIIITPet(
    root="./data", split="trainval", target_types="category", download=False
)
raw_bin = torchvision.datasets.OxfordIIITPet(
    root="./data", split="trainval", target_types="binary-category", download=False
)
for i in range(len(raw2)):
    breed_to_species[raw2[i][1]] = raw_bin[i][1]
breed_species = np.array([breed_to_species[i] for i in range(num_classes)])
true_species = breed_species[y_true_tl]
pred_species = breed_species[y_pred_tl]
results["tl_species_mistakes"] = int((true_species != pred_species).sum())
print("TL species mistakes (cat<->dog):", results["tl_species_mistakes"])


def make_fine_tuning_optimizer(net, learning_rate):
    for param in net.parameters():
        param.requires_grad = True
    head_params = []
    backbone_params = []
    for name, param in net.named_parameters():
        if name in ("fc.weight", "fc.bias"):
            head_params.append(param)
        else:
            backbone_params.append(param)
    return torch.optim.Adam(
        [
            {"params": backbone_params, "lr": learning_rate},
            {"params": head_params, "lr": 10 * learning_rate},
        ]
    )


ft_net = copy.deepcopy(tl_net)
optimizer = make_fine_tuning_optimizer(ft_net, learning_rate=1e-5)
assert all(p.requires_grad for p in ft_net.parameters())
print("FT setup ok, starting fine-tune...")

ft_net, hist_ft, ft_last_train, ft_best = train_model(
    ft_net, {"train": train_iter, "val": test_iter}, criterion, optimizer, num_epochs=5
)
results["ft_hist"] = hist_ft
results["ft_best_val"] = ft_best
results["ft_last_train"] = ft_last_train

y_true_ft, y_pred_ft = get_predictions(ft_net, test_iter)
results["ft_report"] = classification_report(
    y_true_ft, y_pred_ft, target_names=breed_names, digits=3, output_dict=True
)
results["ft_confused"] = most_confused(y_true_ft, y_pred_ft, breed_names)
true_species = breed_species[y_true_ft]
pred_species = breed_species[y_pred_ft]
results["ft_species_mistakes"] = int((true_species != pred_species).sum())
print("FT species mistakes:", results["ft_species_mistakes"])


def forward_with_activations(model, x):
    with torch.no_grad():
        x = model.conv1(x)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
    activations = x.requires_grad_(True)
    pooled = model.avgpool(activations)
    logits = model.fc(torch.flatten(pooled, 1))
    return activations, logits


def grad_cam(model, image, class_idx=None):
    model.eval()
    x = image.unsqueeze(0).to(device)
    activations, logits = forward_with_activations(model, x)
    if class_idx is None:
        class_idx = logits.argmax(dim=1).item()
    score = logits[0, class_idx]
    score.backward()
    gradients = activations.grad
    alpha = gradients.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((alpha * activations).sum(dim=1))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = F.interpolate(cam.unsqueeze(0), size=image.shape[1:], mode="bilinear", align_corners=False)[0, 0]
    return cam.detach().cpu().numpy(), class_idx


test_image, _ = pet_test[0]
heatmap, c = grad_cam(ft_net, test_image)
assert heatmap.shape == (224, 224)
with torch.no_grad():
    A, logits = forward_with_activations(ft_net, test_image.unsqueeze(0).to(device))
    assert c == logits.argmax(dim=1).item()
    w = ft_net.fc.weight[c].view(1, -1, 1, 1)
    ref = F.relu((w * A).sum(dim=1, keepdim=True))
    ref = (ref - ref.min()) / (ref.max() - ref.min() + 1e-8)
    ref = F.interpolate(ref, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
assert np.allclose(heatmap, ref, atol=1e-3)
print("Grad-CAM ok")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def denormalize(img):
    img = img.permute(1, 2, 0).numpy()
    img = IMAGENET_STD * img + IMAGENET_MEAN
    return np.clip(img, 0, 1)


def save_grad_cam(model, image, label, path, class_idx=None):
    heatmap, class_idx = grad_cam(model, image, class_idx)
    img = denormalize(image)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    axes[0].imshow(img)
    axes[0].set_title(f"true: {breed_names[label]}", fontsize=9)
    axes[1].imshow(img)
    axes[1].imshow(heatmap, cmap="jet", alpha=0.4)
    axes[1].set_title(f"Grad-CAM for: {breed_names[class_idx]}", fontsize=9)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


rng = np.random.default_rng(0)
for i, idx in enumerate(rng.choice(len(pet_test), size=6, replace=False)):
    image, label = pet_test[int(idx)]
    save_grad_cam(ft_net, image, label, OUT / f"gradcam_ok_{i}.png")

wrong = np.where(y_pred_ft != y_true_ft)[0]
results["ft_n_wrong"] = int(len(wrong))
print("wrong preds:", len(wrong))
for i, idx in enumerate(rng.choice(wrong, size=min(6, len(wrong)), replace=False)):
    image, label = pet_test[int(idx)]
    save_grad_cam(ft_net, image, label, OUT / f"gradcam_wrong_true_{i}.png", class_idx=int(label))
    save_grad_cam(
        ft_net, image, label, OUT / f"gradcam_wrong_pred_{i}.png", class_idx=int(y_pred_ft[idx])
    )
    print(
        f"wrong {i}: true={breed_names[label]} pred={breed_names[y_pred_ft[idx]]}"
    )

torch.save({"tl": tl_net.state_dict(), "ft": ft_net.state_dict(), "lenet": net.state_dict()}, OUT / "weights.pt")
with open(OUT / "results.json", "w") as f:
    json.dump(results, f, indent=2, default=float)
print("DONE", OUT / "results.json")
