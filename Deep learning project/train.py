"""
MobileNetV2 Food Classification Training & Fine-Tuning Pipeline
Supports training on custom food datasets with data augmentation,
learning rate scheduling, transfer learning, and checkpoint saving.

Usage:
    # 1. Quick demo mode to verify training loop in VS Code:
    python train.py --demo

    # 2. Train on a custom food dataset directory:
    python train.py --data_dir path/to/food_dataset --epochs 15 --batch_size 32 --lr 0.0003
"""

import os
import sys
import time
import argparse
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, models
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from PIL import Image, ImageDraw


def get_device() -> torch.device:
    """Detect Apple Silicon GPU (MPS), NVIDIA CUDA, or fallback to CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def create_demo_dataset(base_dir: str = "demo_dataset", samples_per_class: int = 24):
    """
    Creates a lightweight synthetic food demo dataset with distinct visual patterns
    so the user can immediately test the full training loop in VS Code without
    downloading gigabytes of data.
    """
    os.makedirs(base_dir, exist_ok=True)
    classes = {
        "pizza": (220, 60, 40),       # Tomato red / cheese
        "hamburger": (140, 80, 40),   # Grilled patty brown
        "sushi": (40, 140, 90),       # Nori dark green / salmon
        "samosa": (210, 160, 50),     # Golden crispy crust
        "waffles": (230, 190, 110)    # Warm waffle gold
    }

    for split in ["train", "val"]:
        n = samples_per_class if split == "train" else max(6, samples_per_class // 4)
        for class_name, base_color in classes.items():
            dir_path = os.path.join(base_dir, split, class_name)
            os.makedirs(dir_path, exist_ok=True)
            for i in range(n):
                img = Image.new("RGB", (224, 224), color=base_color)
                draw = ImageDraw.Draw(img)
                # Draw geometric food-like patterns
                if class_name == "pizza":
                    draw.ellipse([30, 30, 194, 194], outline=(255, 215, 0), width=8)
                    draw.ellipse([80, 80, 110, 110], fill=(180, 20, 20))
                elif class_name == "hamburger":
                    draw.rectangle([40, 90, 184, 134], fill=(80, 40, 20))
                    draw.arc([40, 40, 184, 110], 180, 360, fill=(210, 150, 75), width=15)
                elif class_name == "sushi":
                    draw.rectangle([50, 50, 174, 174], fill=(20, 40, 20))
                    draw.ellipse([70, 70, 154, 154], fill=(240, 240, 240))
                    draw.ellipse([90, 90, 134, 134], fill=(255, 100, 80))
                elif class_name == "samosa":
                    draw.polygon([(112, 30), (30, 190), (194, 190)], fill=(230, 180, 60), outline=(180, 120, 30))
                elif class_name == "waffles":
                    for g in range(40, 190, 25):
                        draw.line([(g, 40), (g, 184)], fill=(160, 110, 50), width=4)
                        draw.line([(40, g), (184, g)], fill=(160, 110, 50), width=4)
                img.save(os.path.join(dir_path, f"{class_name}_{i:03d}.jpg"))

    print(f"✅ Demo food dataset created at: {base_dir}/ (Classes: {list(classes.keys())})")
    return base_dir


def build_mobilenet_v2(num_classes: int, freeze_backbone: bool = False) -> nn.Module:
    """
    Constructs a MobileNetV2 model initialized with ImageNet weights,
    with a customized classifier head for food recognition.
    """
    weights = MobileNet_V2_Weights.DEFAULT
    model = mobilenet_v2(weights=weights)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    # Replace final classifier layer
    in_features = model.last_channel  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes)
    )
    return model


def get_data_transforms():
    """Returns training augmentations and validation preprocessing transforms."""
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return train_transforms, val_transforms


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Runs a single training epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == targets.data).item()
        total += images.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate(model, loader, criterion, device):
    """Evaluates the model on validation data."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == targets.data).item()
            total += images.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def main():
    parser = argparse.ArgumentParser(description="Train MobileNetV2 for Food Image Recognition")
    parser.add_argument("--data_dir", type=str, default="", help="Path to dataset containing 'train' and 'val' subfolders")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs (default: 3)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--lr", type=float, default=0.0005, help="Learning rate (default: 0.0005)")
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze feature extraction layers")
    parser.add_argument("--output_model", type=str, default="food_mobilenet_v2_best.pth", help="Output path for best checkpoint")
    parser.add_argument("--demo", action="store_true", help="Run quick demo training with synthetic food data")
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print(" 🏋️  TRAINING MOBILENETV2 FOR FOOD RECOGNITION")
    print("=" * 65)

    device = get_device()
    print(f"Computing Device: {device} ({'Apple Silicon Metal' if device.type == 'mps' else 'Standard Device'})")

    data_dir = args.data_dir
    if args.demo or not data_dir:
        if not data_dir:
            print("Notice: No --data_dir specified. Running in demo mode with sample dataset.")
        data_dir = create_demo_dataset()

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    if not os.path.exists(train_dir) or not os.path.exists(val_dir):
        print(f"❌ Error: Data directory must contain 'train' and 'val' subfolders at: {data_dir}", file=sys.stderr)
        sys.exit(1)

    train_tf, val_tf = get_data_transforms()
    train_dataset = datasets.ImageFolder(train_dir, transform=train_tf)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_tf)

    class_names = train_dataset.classes
    num_classes = len(class_names)
    print(f"Loaded {len(train_dataset)} training images across {num_classes} classes: {class_names}")
    print(f"Loaded {len(val_dataset)} validation images.")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    print("\nConstructing MobileNetV2 architecture with pretrained ImageNet backbone...")
    model = build_mobilenet_v2(num_classes=num_classes, freeze_backbone=args.freeze_backbone)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print("\n" + "-" * 65)
    print(f"Beginning training for {args.epochs} epochs (Batch Size: {args.batch_size}, LR: {args.lr})...")
    print("-" * 65)
    print(f"{'Epoch':<8} {'Train Loss':<14} {'Train Acc':<14} {'Val Loss':<14} {'Val Acc':<12} {'Status'}")
    print("-" * 65)

    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        v_loss, v_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        status = ""
        if v_acc > best_val_acc or epoch == 1:
            best_val_acc = v_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "classes": class_names,
                "val_acc": v_acc
            }, args.output_model)
            status = f"⭐ Saved Best ({v_acc*100:.1f}%)"

        print(f"{epoch:<8} {t_loss:<14.4f} {t_acc*100:<13.2f}% {v_loss:<14.4f} {v_acc*100:<11.2f}% {status}")

    elapsed = time.time() - start_time
    print("-" * 65)
    print(f"🎉 Training complete in {elapsed:.1f}s!")
    print(f"🏆 Best Validation Accuracy: {best_val_acc*100:.2f}%")
    print(f"💾 Checkpoint saved to: {args.output_model}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
