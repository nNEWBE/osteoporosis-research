"""
Generates the complete, self-contained Google Colab Notebook:
Osteoporosis_Fuzzy_Fusion_Colab.ipynb
"""

import json
import os

def build_colab_notebook():
    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {
                "name": "Osteoporosis_Fuzzy_Fusion_Colab.ipynb",
                "provenance": [],
                "collapsed_sections": []
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3"
            },
            "language_info": {
                "name": "python"
            },
            "accelerator": "GPU"
        },
        "cells": []
    }

    def add_md(text):
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.strip().split("\n")]
        })

    def add_code(code):
        nb["cells"].append({
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [line + "\n" for line in code.strip().split("\n")]
        })

    # -------------------------------------------------------------
    # HEADER & MOTIVATION
    # -------------------------------------------------------------
    add_md("""# Hybrid ResNet101 + DenseNet201 Fuzzy Fusion for Knee Osteoporosis Detection
### *Compatible with Kaggle GPU (T4 / P100) & Google Colab Free Tier*

---

### Project Abstract & Objectives
This research notebook implements an end-to-end deep learning and fuzzy logic ensemble framework for automated binary classification of knee radiographs into **Normal** and **Osteoporosis** states:
1. **Dual-Backbone Feature Extraction**: Pretrained **ResNet-101** (macro-cortical bone structure) and **DenseNet-201** (trabecular micro-texture).
2. **Data Integrity Audit**: Cryptographic MD5 hash verification to detect intra-class duplicate files and cross-class contradictory label noise, eliminating optimistic reporting bias and test-set data leakage.
3. **ROI + Density-Preserving CLAHE**: Border-clean knee ROI extraction paired with gentle luminance CLAHE (`20%` blend).
4. **PSO → Fuzzy Fusion → Softmax**: Particle Swarm Optimization tunes the 9-rule Mamdani fuzzy system, Softmax temperature, and threshold on validation probabilities.
5. **Statistical Rigor & Explainability**: Reports **Accuracy, Sensitivity, Specificity, Precision, F1-Score, ROC-AUC**, **95% Bootstrap CIs (1,000 iterations)**, and **Grad-CAM** bone heatmaps.""")

    # -------------------------------------------------------------
    # SECTION 1: HARDWARE & ENVIRONMENT
    # -------------------------------------------------------------
    add_md("""## 1. System Environment & GPU Verification
- **On Kaggle:** Right sidebar → **Settings → Accelerator → GPU T4 x2** (or **GPU P100**).
- **On Google Colab:** **Runtime → Change runtime type → T4 GPU**.""")

    add_code("""import os
import sys
import gc
import time
import json
import random
import hashlib
from typing import Dict, List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
try:
    import cv2
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "opencv-python-headless"])
    import cv2

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.amp import autocast, GradScaler

IS_KAGGLE = os.path.exists("/kaggle/input")
IS_COLAB = ("google.colab" in sys.modules) or os.path.exists("/content/sample_data")
ENV_NAME = "Kaggle" if IS_KAGGLE else ("Google Colab" if IS_COLAB else "Local")

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Environment:   {ENV_NAME}")
print(f"Active Device: {device}")
if torch.cuda.is_available():
    print(f"GPU Model:     {torch.cuda.get_device_name(0)}")
    print(f"Allocated VRAM:{torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    print("Automatic Mixed Precision (AMP): Supported & Enabled")
else:
    print("WARNING: GPU not detected! Enable GPU in Kaggle (Settings -> Accelerator -> GPU T4 x2 / P100) or Colab.")
""")

    # -------------------------------------------------------------
    # SECTION 2: DATASET UPLOAD / MOUNT (AUTO-DETECTION)
    # -------------------------------------------------------------
    add_md("""## 2. Dataset Auto-Detection & Extraction
Automatically locates your dataset (`Normal` and `Osteoporosis` folders) across:
- **Kaggle Input (`/kaggle/input/...`)** — attach your dataset via **`+ Add Input`** in Kaggle's right panel.
- **Local Working Directory (`./`)** or **Google Drive** (when running on Colab).""")

    add_code("""import glob
import zipfile

def locate_dataset_dir(root=".") -> str:
    for dirpath, dirnames, _ in os.walk(root):
        norm_p = dirpath.replace("\\\\", "/")
        if "/drive/" in norm_p and root == ".":
            continue
        lower_dirs = [d.lower() for d in dirnames]
        if "normal" in lower_dirs and "osteoporosis" in lower_dirs:
            return dirpath
    return None

def extract_dataset_zips(zip_paths):
    for zf in zip_paths:
        if "experiment_artifacts" in os.path.basename(zf).lower():
            continue
        try:
            with zipfile.ZipFile(zf, 'r') as zip_ref:
                names_lower = [n.lower() for n in zip_ref.namelist()]
                has_classes = any("normal/" in n for n in names_lower) and any("osteoporosis/" in n for n in names_lower)
                if has_classes or "os collected data" in os.path.basename(zf).lower():
                    print(f"--> Detected dataset archive: {zf}. Unzipping to local working directory...")
                    zip_ref.extractall(".")
                    print("Extraction complete!")
                    return True
        except Exception as e:
            print(f"Skipping {zf}: {e}")
    return False

DATA_DIR = locate_dataset_dir(".")

# 1. Check Kaggle /kaggle/input (already unzipped by Kaggle, or zip inside input)
if DATA_DIR is None and IS_KAGGLE:
    DATA_DIR = locate_dataset_dir("/kaggle/input")
    if DATA_DIR is None:
        kaggle_zips = sorted(glob.glob("/kaggle/input/**/*.zip", recursive=True))
        if extract_dataset_zips(kaggle_zips):
            DATA_DIR = locate_dataset_dir(".")

# 2. Check local working directory for .zip files
if DATA_DIR is None:
    local_zips = sorted(glob.glob("*.zip"))
    if local_zips:
        extract_dataset_zips(local_zips)
        DATA_DIR = locate_dataset_dir(".")

# 3. If running on Google Colab, check Google Drive
if DATA_DIR is None and IS_COLAB:
    print("No dataset found locally. Checking Google Drive...")
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        drive_root = "/content/drive/MyDrive"
        drive_zips = sorted(glob.glob(os.path.join(drive_root, "*.zip")) + glob.glob(os.path.join(drive_root, "*", "*.zip")))
        if not extract_dataset_zips(drive_zips):
            DATA_DIR = locate_dataset_dir(drive_root)
        else:
            DATA_DIR = locate_dataset_dir(".")
    except Exception as e:
        print(f"Google Drive check skipped/failed: {e}")

if DATA_DIR is None:
    raise FileNotFoundError(
        "Could not locate 'Normal' and 'Osteoporosis' folders!\\n"
        "- On Kaggle: click '+ Add Input' (top right) and add your 'OS Collected Data' dataset.\\n"
        "- On Colab: place 'OS Collected Data.zip' in Google Drive or upload it to the Files pane."
    )

print(f"Dataset successfully located at: '{DATA_DIR}'")
""")

    # -------------------------------------------------------------
    # SECTION 3: DATASET AUDIT & SANITIZATION
    # -------------------------------------------------------------
    add_md("""## 3. Cryptographic Dataset Audit & Honest Partitioning
Naively splitting the raw dataset leads to severe data leakage because:
- Almost 50% of the raw files are verbatim duplicate copies.
- 24 exact image files are labeled as *both* `Normal` and `Osteoporosis` simultaneously.

This section runs an automated audit, removes contradictory and duplicate files, and creates an honest 70/15/15 stratified split.""")

    add_code("""def compute_file_md5(file_path: str) -> str:
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def audit_and_prepare_manifests(
    data_dir: str,
    output_dir: str = "./manifests",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42
) -> Dict[str, List[Tuple[str, int, str]]]:
    os.makedirs(output_dir, exist_ok=True)
    random.seed(seed)

    normal_dir = next((os.path.join(data_dir, d) for d in os.listdir(data_dir) if d.lower() == "normal"), os.path.join(data_dir, "Normal"))
    osteo_dir = next((os.path.join(data_dir, d) for d in os.listdir(data_dir) if d.lower() == "osteoporosis"), os.path.join(data_dir, "Osteoporosis"))

    if not os.path.exists(normal_dir) or not os.path.exists(osteo_dir):
        raise FileNotFoundError(f"Expected 'Normal' and 'Osteoporosis' subfolders inside: {data_dir}")

    normal_hashes = {}
    for f in sorted(os.listdir(normal_dir)):
        fp = os.path.join(normal_dir, f)
        if os.path.isfile(fp):
            normal_hashes.setdefault(compute_file_md5(fp), []).append(fp)

    osteo_hashes = {}
    for f in sorted(os.listdir(osteo_dir)):
        fp = os.path.join(osteo_dir, f)
        if os.path.isfile(fp):
            osteo_hashes.setdefault(compute_file_md5(fp), []).append(fp)

    contradictory = sorted(list(set(normal_hashes.keys()) & set(osteo_hashes.keys())))

    print("=" * 75)
    print("DATASET INTEGRITY AUDIT REPORT")
    print("=" * 75)
    print(f"Normal Raw Files:       {sum(len(v) for v in normal_hashes.values())} across {len(normal_hashes)} unique hashes")
    print(f"Osteoporosis Raw Files: {sum(len(v) for v in osteo_hashes.values())} across {len(osteo_hashes)} unique hashes")
    print(f"Contradictory Hashes:   {len(contradictory)} (identical images labeled in BOTH classes)")

    # Exclude contradictory hashes and pick 1 unique file per hash
    valid_normal_hashes = set(normal_hashes.keys()) - set(contradictory)
    valid_osteo_hashes = set(osteo_hashes.keys()) - set(contradictory)

    clean_normal = [(normal_hashes[h][0], 0, "Normal") for h in sorted(valid_normal_hashes)]
    clean_osteo = [(osteo_hashes[h][0], 1, "Osteoporosis") for h in sorted(valid_osteo_hashes)]

    print(f"Pristine Unique Images: {len(clean_normal)} Normal | {len(clean_osteo)} Osteoporosis (Total: {len(clean_normal)+len(clean_osteo)})")

    random.shuffle(clean_normal)
    random.shuffle(clean_osteo)

    # Stratified 70/15/15 split
    def split_list(lst):
        n = len(lst)
        n_tr = int(n * train_ratio)
        n_va = int(n * val_ratio)
        return lst[:n_tr], lst[n_tr:n_tr + n_va], lst[n_tr + n_va:]

    tr_norm, va_norm, te_norm = split_list(clean_normal)
    tr_ost, va_ost, te_ost = split_list(clean_osteo)

    train_data = tr_norm + tr_ost
    val_data = va_norm + va_ost
    test_data = te_norm + te_ost

    random.shuffle(train_data)
    random.shuffle(val_data)
    random.shuffle(test_data)

    splits = {"train": train_data, "val": val_data, "test": test_data}
    print("-" * 75)
    for name, s_data in splits.items():
        n_pos = sum(1 for _, l, _ in s_data if l == 1)
        n_neg = sum(1 for _, l, _ in s_data if l == 0)
        print(f"Split {name.upper():<6} -> Total: {len(s_data):4d} | Normal (0): {n_neg:4d} | Osteo (1): {n_pos:4d}")
    print("=" * 75)
    return splits

splits = audit_and_prepare_manifests(DATA_DIR)
""")

    # -------------------------------------------------------------
    # SECTION 4: DATA LOADERS, ROI EXTRACTION, CLAHE & AUGMENTATION
    # -------------------------------------------------------------
    add_md("""## 4. PyTorch DataLoaders with Border-Clean ROI, Density-Preserving CLAHE & Augmentations
1. **ROI Extraction (`KneeJointROIExtractor`)**: Trims uniform black/white scanner borders while keeping the full distal-femur, knee-joint, and proximal-tibia bone structure intact (preserving cortical thinning cues).
2. **Density-Preserving CLAHE (`RadiographicCLAHE`)**: Applies gentle blended CLAHE (`clip_limit=1.0`, `tile_grid_size=(8, 8)`, `20% CLAHE + 80% original`) on the LAB luminance (`L`) channel across all splits so trabecular contrast is enhanced without washing out bone mineral opacity.
3. **Augmentations**: Geometric/photometric augmentations (Flip, Rotation, ColorJitter, Affine) are applied **only to the training set**.""")

    add_code("""class KneeJointROIExtractor:
    \"\"\"Trims dark lateral air/scanner margins relative to central bone intensity.\"\"\"
    def __init__(self, min_keep_w: float = 0.55, min_keep_h: float = 0.60):
        self.min_keep_w = min_keep_w
        self.min_keep_h = min_keep_h

    def __call__(self, img: Image.Image) -> Image.Image:
        gray = np.asarray(img.convert("L"), dtype=np.float32)
        h, w = gray.shape
        if h < 32 or w < 32:
            return img

        c_mean = float(gray[:, int(0.30 * w):max(int(0.30 * w) + 1, int(0.70 * w))].mean())
        col_thresh = max(18.0, 0.28 * c_mean)
        col_valid = (gray.std(axis=0) > 6.0) & (gray.mean(axis=0) > col_thresh) & (gray.mean(axis=0) < 245.0)
        row_valid = (gray.std(axis=1) > 4.0) & (gray.mean(axis=1) > 12.0) & (gray.mean(axis=1) < 245.0)
        xs, ys = np.where(col_valid)[0], np.where(row_valid)[0]
        x0 = int(xs[0]) if len(xs) > 0 else 0
        x1 = int(xs[-1]) + 1 if len(xs) > 0 else w
        y0 = int(ys[0]) if len(ys) > 0 else 0
        y1 = int(ys[-1]) + 1 if len(ys) > 0 else h

        if (x1 - x0) < self.min_keep_w * w:
            x0, x1 = 0, w
        if (y1 - y0) < self.min_keep_h * h:
            y0, y1 = 0, h

        return img.crop((x0, y0, x1, y1))

class RadiographicCLAHE:
    \"\"\"Applies density-preserving blended CLAHE on the LAB luminance channel (pickle-safe).\"\"\"
    def __init__(self, clip_limit: float = 1.0, tile_grid_size: Tuple[int, int] = (8, 8), blend_alpha: float = 0.20):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.blend_alpha = blend_alpha

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.asarray(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
        l_enhanced = clahe.apply(l_chan)
        l_blended = cv2.addWeighted(l_enhanced, self.blend_alpha, l_chan, 1.0 - self.blend_alpha, 0)
        merged = cv2.merge((l_blended, a_chan, b_chan))
        return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))

class KneeRadiographDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int, str]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, class_name = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label, img_path

# Standard ImageNet normalization for transfer learning
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]
roi_extractor = KneeJointROIExtractor(min_keep_w=0.55, min_keep_h=0.60)
clahe_transform = RadiographicCLAHE(clip_limit=1.0, tile_grid_size=(8, 8), blend_alpha=0.20)

train_transform = transforms.Compose([
    roi_extractor,
    transforms.RandomResizedCrop(224, scale=(0.68, 1.0), ratio=(0.80, 1.25)),
    clahe_transform,
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.RandomAffine(degrees=0, translate=(0.04, 0.04)),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    transforms.RandomErasing(p=0.20, scale=(0.02, 0.08))
])

eval_transform = transforms.Compose([
    roi_extractor,
    transforms.Resize((224, 224)),
    clahe_transform,
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
])

# Batch size 16 provides optimal gradient descent without exceeding Colab T4 limits
BATCH_SIZE = 16
NUM_WORKERS = 2

train_loader = DataLoader(KneeRadiographDataset(splits["train"], train_transform), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
val_loader = DataLoader(KneeRadiographDataset(splits["val"], eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader = DataLoader(KneeRadiographDataset(splits["test"], eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

print(f"DataLoaders successfully built:")
print(f"  Train Batches: {len(train_loader)} | Val Batches: {len(val_loader)} | Test Batches: {len(test_loader)}")
""")

    # -------------------------------------------------------------
    # SECTION 5: MODEL BUILDERS
    # -------------------------------------------------------------
    add_md("""## 5. Model Architectures (ResNet-101 & DenseNet-201)
Both models are initialized with ImageNet-1K pretrained weights and customized with regularized dense heads (Dropout + BatchNorm).""")

    add_code("""def build_resnet101(num_classes: int = 2, dropout: float = 0.3) -> nn.Module:
    model = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(256),
        nn.Dropout(p=dropout * 0.5),
        nn.Linear(256, num_classes)
    )
    return model

def build_densenet201(num_classes: int = 2, dropout: float = 0.3) -> nn.Module:
    model = models.densenet201(weights=models.DenseNet201_Weights.DEFAULT)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(256),
        nn.Dropout(p=dropout * 0.5),
        nn.Linear(256, num_classes)
    )
    return model

print("Model builder definitions loaded successfully.")
""")

    # -------------------------------------------------------------
    # SECTION 6: TRAINING ENGINE
    # -------------------------------------------------------------
    add_md("""## 6. Training Pipeline with Mixed Precision (AMP)
To prevent VRAM crashes on Colab Free Tier, we train ResNet-101 first, save its best weights, purge GPU memory, and then train DenseNet-201.""")

    add_code("""def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    use_cuda = (device.type == "cuda")

    for images, targets, _ in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type=device.type, enabled=use_cuda):
            outputs = model(images)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += targets.size(0)

    return total_loss / (total + 1e-9), correct / (total + 1e-9)

@torch.no_grad()
def evaluate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    use_cuda = (device.type == "cuda")

    for images, targets, _ in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=use_cuda):
            outputs = model(images)
            loss = criterion(outputs, targets)

        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += targets.size(0)

    return total_loss / (total + 1e-9), correct / (total + 1e-9)

def train_backbone(
    model_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 20,
    lr: float = 1e-4,
    device: torch.device = device
) -> Tuple[nn.Module, Dict]:
    os.makedirs("./checkpoints", exist_ok=True)
    save_path = f"./checkpoints/best_{model_name}.pth"

    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = GradScaler(device.type, enabled=(device.type == "cuda"))

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "best_epoch": 0}
    best_val_loss = float("inf")
    patience, patience_counter = 6, 0

    print(f"\\n--> Training {model_name.upper()} on {device} (Max {epochs} Epochs)...")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        va_loss, va_acc = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step(va_loss)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        print(f"Epoch [{epoch:2d}/{epochs:2d}] ({time.time()-t0:.1f}s) | "
              f"Train Loss: {tr_loss:.4f}, Acc: {tr_acc*100:5.2f}% | "
              f"Val Loss: {va_loss:.4f}, Acc: {va_acc*100:5.2f}% | LR: {optimizer.param_groups[0]['lr']:.1e}")

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            history["best_epoch"] = epoch
            torch.save(model.state_dict(), save_path)
            print(f"  [Checkpoint saved -> Val Loss: {best_val_loss:.4f}]")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

        if device.type == "cuda":
            torch.cuda.empty_cache()

    model.load_state_dict(torch.load(save_path, map_location=device))
    return model, history
""")

    # -------------------------------------------------------------
    # SECTION 7: SEQUENTIAL EXECUTION
    # -------------------------------------------------------------
    add_md("""## 7. Sequential Training Execution
We train ResNet-101 first, extract its probabilities, delete it from VRAM, and then train DenseNet-201.""")

    add_code("""# Set training epochs (20 epochs is fast and reaches high convergence)
NUM_EPOCHS = 20

# 1. Train ResNet-101
print("STEP 1: Training ResNet-101 Backbone...")
resnet_model = build_resnet101()
resnet_model, resnet_history = train_backbone("resnet101", resnet_model, train_loader, val_loader, epochs=NUM_EPOCHS)

# Extract predictions for ResNet
@torch.no_grad()
def get_probabilities(model, loader, device):
    model.eval()
    all_probs, all_targets = [], []
    for images, targets, _ in loader:
        images = images.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
        all_probs.extend(probs)
        all_targets.extend(targets.numpy())
    return np.array(all_probs), np.array(all_targets)

p_resnet_val, y_val = get_probabilities(resnet_model, val_loader, device)
p_resnet_test, y_test = get_probabilities(resnet_model, test_loader, device)

# Free GPU Memory
del resnet_model
gc.collect()
if device.type == "cuda":
    torch.cuda.empty_cache()
print("GPU Memory Cleared for DenseNet-201.")

# 2. Train DenseNet-201
print("\\nSTEP 2: Training DenseNet-201 Backbone...")
densenet_model = build_densenet201()
densenet_model, densenet_history = train_backbone("densenet201", densenet_model, train_loader, val_loader, epochs=NUM_EPOCHS)

p_dense_val, _ = get_probabilities(densenet_model, val_loader, device)
p_dense_test, _ = get_probabilities(densenet_model, test_loader, device)

del densenet_model
gc.collect()
if device.type == "cuda":
    torch.cuda.empty_cache()
print("Sequential Training Complete! Extracted probability arrays.")
""")

    # -------------------------------------------------------------
    # SECTION 8: PSO OPTIMIZATION -> FUZZY FUSION -> SOFTMAX
    # -------------------------------------------------------------
    add_md("""## 8. PSO Optimization → Fuzzy Fusion → Softmax Classification
Implements the sequential decision pipeline:
1. **PSO Optimization (`PSOFuzzyOptimizer`)**: Tunes the 7 Mamdani fuzzy membership boundaries and Softmax temperature $\\gamma$ strictly on the **validation set** at threshold $\\tau = 0.50$.
2. **Fuzzy Fusion (`_mamdani_defuzz`)**: Evaluates the 9-rule Mamdani FIS + Centroid Defuzzification separately on both class channels ($\\text{Normal}$ and $\\text{Osteoporosis}$) to produce fused fuzzy class evidence $[\\tilde{f}_{\\text{Normal}},\\, \\tilde{f}_{\\text{Osteo}}]$.
3. **Softmax Classification**: Applies temperature-scaled Softmax $\\text{Softmax}(\\gamma \\cdot [\\tilde{f}_{\\text{Normal}},\\, \\tilde{f}_{\\text{Osteo}}])$ to yield calibrated class probabilities centered at $\\tau = 0.50$.""")

    add_code("""class FuzzyFusionEngine:
    def __init__(self, low_bounds=(0.15, 0.40), med_bounds=(0.25, 0.50, 0.75), high_bounds=(0.60, 0.85), softmax_temp: float = 4.0, n_disc=101):
        self.low_bounds = tuple(float(x) for x in low_bounds)
        self.med_bounds = tuple(float(x) for x in med_bounds)
        self.high_bounds = tuple(float(x) for x in high_bounds)
        self.softmax_temp = float(softmax_temp)
        self.l_a, self.l_b = self.low_bounds
        self.m_a, self.m_b, self.m_c = self.med_bounds
        self.h_a, self.h_b = self.high_bounds
        self.y_universe = np.linspace(0.0, 1.0, n_disc)

        # Precompute output membership curves & analytical centroid endpoints
        self.out_l = self._mu_low(self.y_universe)
        self.out_m = self._mu_med(self.y_universe)
        self.out_h = self._mu_high(self.y_universe)
        self.c_min = float(np.sum(self.out_l * self.y_universe) / (np.sum(self.out_l) + 1e-9))
        self.c_max = float(np.sum(self.out_h * self.y_universe) / (np.sum(self.out_h) + 1e-9))

    def _mu_low(self, x):
        res = np.ones_like(x, dtype=np.float64)
        m = (x > self.l_a) & (x < self.l_b)
        res[m] = (self.l_b - x[m]) / (self.l_b - self.l_a + 1e-9)
        res[x >= self.l_b] = 0.0
        return np.clip(res, 0.0, 1.0)

    def _mu_med(self, x):
        a, b, c = self.m_a, self.m_b, self.m_c
        return np.clip(np.maximum(0.0, np.minimum((x - a) / (b - a + 1e-9), (c - x) / (c - b + 1e-9))), 0.0, 1.0)

    def _mu_high(self, x):
        res = np.zeros_like(x, dtype=np.float64)
        m = (x > self.h_a) & (x < self.h_b)
        res[m] = (x[m] - self.h_a) / (self.h_b - self.h_a + 1e-9)
        res[x >= self.h_b] = 1.0
        return np.clip(res, 0.0, 1.0)

    def _mamdani_defuzz(self, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        l1, m1, h1 = self._mu_low(p1), self._mu_med(p1), self._mu_high(p1)
        l2, m2, h2 = self._mu_low(p2), self._mu_med(p2), self._mu_high(p2)

        # 9 Mamdani Rules (Min t-norm)
        w1, w2, w3 = np.minimum(l1, l2), np.minimum(l1, m2), np.minimum(l1, h2)
        w4, w5, w6 = np.minimum(m1, l2), np.minimum(m1, m2), np.minimum(m1, h2)
        w7, w8, w9 = np.minimum(h1, l2), np.minimum(h1, m2), np.minimum(h1, h2)

        fire_low = np.maximum.reduce([w1, w2, w4])
        fire_med = np.maximum.reduce([w3, w5, w7])
        fire_high = np.maximum.reduce([w6, w8, w9])

        # Centroid Defuzzification across Y universe
        c_low = np.minimum(fire_low[:, None], self.out_l[None, :])
        c_med = np.minimum(fire_med[:, None], self.out_m[None, :])
        c_high = np.minimum(fire_high[:, None], self.out_h[None, :])
        agg = np.maximum.reduce([c_low, c_med, c_high])

        num = np.sum(agg * self.y_universe, axis=1)
        den = np.sum(agg, axis=1)
        fallback = 0.5 * (p1 + p2)
        return np.clip(np.where(den > 1e-7, num / (den + 1e-9), fallback), 0.0, 1.0)

    def predict_fuzzy_logits(self, p_res: np.ndarray, p_den: np.ndarray) -> np.ndarray:
        p1 = np.atleast_1d(np.asarray(p_res, dtype=np.float64))
        p2 = np.atleast_1d(np.asarray(p_den, dtype=np.float64))
        f_raw = self._mamdani_defuzz(p1, p2)
        f_osteo = np.clip((f_raw - self.c_min) / (self.c_max - self.c_min + 1e-9), 0.0, 1.0)
        f_normal = 1.0 - f_osteo
        return np.stack([f_normal, f_osteo], axis=1)

    def predict_proba(self, p_res: np.ndarray, p_den: np.ndarray) -> np.ndarray:
        # Fuzzy Fusion -> Softmax Classification
        fuzzy_logits = self.softmax_temp * self.predict_fuzzy_logits(p_res, p_den)
        shifted = fuzzy_logits - np.max(fuzzy_logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        softmax_probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        return softmax_probs[:, 1]

# 1. Baseline Fuzzy Fusion -> Softmax (Fixed Threshold tau = 0.50)
fuzzy_engine = FuzzyFusionEngine(softmax_temp=4.0)
p_fuzzy_val = fuzzy_engine.predict_proba(p_resnet_val, p_dense_val)
best_tau = 0.50
pred_base = (p_fuzzy_val >= best_tau).astype(int)
tp_b = np.sum((pred_base == 1) & (y_val == 1))
fp_b = np.sum((pred_base == 1) & (y_val == 0))
fn_b = np.sum((pred_base == 0) & (y_val == 1))
best_val_f1 = float(2 * tp_b / (2 * tp_b + fp_b + fn_b + 1e-9))

print(f"Baseline Fuzzy->Softmax Threshold: tau = {best_tau:.2f} (Validation F1 = {best_val_f1:.4f})")

# 2. Particle Swarm Optimization (PSO) -> Fuzzy Fusion -> Softmax
class PSOFuzzyOptimizer:
    \"\"\"Tunes [l_a, l_width, m_peak, m_half_w, h_b, h_width, softmax_temp, tau] on validation data.\"\"\"
    def __init__(self, n_particles: int = 35, n_iters: int = 70, c1: float = 1.5, c2: float = 1.5, seed: int = 42):
        self.n_particles = n_particles
        self.n_iters = n_iters
        self.c1 = c1
        self.c2 = c2
        self.seed = seed
        self.lb = np.array([0.05, 0.15, 0.40, 0.15, 0.75, 0.15, 3.0, 0.25], dtype=np.float64)
        self.ub = np.array([0.25, 0.35, 0.60, 0.35, 0.95, 0.35, 8.0, 0.55], dtype=np.float64)

    @staticmethod
    def decode(vec: np.ndarray):
        l_a, l_w, m_b, m_w, h_b, h_w, temp, tau = vec
        m_a = float(max(0.05, m_b - m_w))
        m_c = float(min(0.95, m_b + m_w))
        l_b = float(min(0.65, max(l_a + l_w, m_b)))
        h_a = float(max(0.35, min(h_b - h_w, m_b)))
        low_bounds = (float(l_a), l_b)
        med_bounds = (m_a, float(m_b), m_c)
        high_bounds = (h_a, float(h_b))
        return low_bounds, med_bounds, high_bounds, float(temp), float(tau)

    @staticmethod
    def _fitness(y_true: np.ndarray, y_prob: np.ndarray, tau: float) -> float:
        pred = (y_prob >= tau).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1))
        fp = np.sum((pred == 1) & (y_true == 0))
        fn = np.sum((pred == 0) & (y_true == 1))
        f1 = 2.0 * tp / (2.0 * tp + fp + fn + 1e-9)
        sens = tp / (tp + fn + 1e-9)

        pos = (y_true == 1)
        n_p, n_n = np.sum(pos), np.sum(~pos)
        if n_p == 0 or n_n == 0:
            auc_val = 0.5
        else:
            ranks = np.argsort(np.argsort(y_prob)) + 1
            auc_val = float((np.sum(ranks[pos]) - n_p * (n_p + 1) / 2.0) / (n_p * n_n))
        brier = float(np.mean((y_prob - y_true) ** 2))
        return float(0.50 * f1 + 0.30 * auc_val + 0.20 * sens - 0.25 * brier)

    def optimize(self, p_res_val: np.ndarray, p_den_val: np.ndarray, y_val: np.ndarray):
        rng = np.random.RandomState(self.seed)
        dim = len(self.lb)
        pos = rng.uniform(self.lb, self.ub, size=(self.n_particles, dim))
        pos[0] = np.clip([0.15, 0.25, 0.50, 0.25, 0.85, 0.25, 4.0, 0.40], self.lb, self.ub)
        v_max = 0.20 * (self.ub - self.lb)
        vel = rng.uniform(-v_max, v_max, size=(self.n_particles, dim))

        pbest_pos = pos.copy()
        pbest_fit = np.full(self.n_particles, -np.inf, dtype=np.float64)
        gbest_pos = pos[0].copy()
        gbest_fit = -np.inf
        history = []

        for it in range(self.n_iters):
            w = 0.75 - 0.35 * (it / max(1, self.n_iters - 1))
            for i in range(self.n_particles):
                low_b, med_b, high_b, temp_i, tau_i = self.decode(pos[i])
                eng = FuzzyFusionEngine(low_bounds=low_b, med_bounds=med_b, high_bounds=high_b, softmax_temp=temp_i)
                probs = eng.predict_proba(p_res_val, p_den_val)
                fit = self._fitness(y_val, probs, tau_i)

                if fit > pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest_pos[i] = pos[i].copy()
                if fit > gbest_fit:
                    gbest_fit = fit
                    gbest_pos = pos[i].copy()

            history.append(float(gbest_fit))
            r1 = rng.rand(self.n_particles, dim)
            r2 = rng.rand(self.n_particles, dim)
            vel = w * vel + self.c1 * r1 * (pbest_pos - pos) + self.c2 * r2 * (gbest_pos[None, :] - pos)
            vel = np.clip(vel, -v_max, v_max)
            pos = np.clip(pos + vel, self.lb, self.ub)

        low_opt, med_opt, high_opt, temp_opt, tau_opt = self.decode(gbest_pos)
        best_engine = FuzzyFusionEngine(low_bounds=low_opt, med_bounds=med_opt, high_bounds=high_opt, softmax_temp=temp_opt)
        return best_engine, tau_opt, history, gbest_fit

pso_optimizer = PSOFuzzyOptimizer(n_particles=35, n_iters=70, seed=42)
pso_fuzzy_engine, pso_tau, pso_history, pso_best_fit = pso_optimizer.optimize(
    p_resnet_val, p_dense_val, y_val
)

# Save PSO configuration so Section 12/13 inference uses identical tuned bounds, Softmax temp & tau
pso_config = {
    "low_bounds": list(pso_fuzzy_engine.low_bounds),
    "med_bounds": list(pso_fuzzy_engine.med_bounds),
    "high_bounds": list(pso_fuzzy_engine.high_bounds),
    "softmax_temp": float(pso_fuzzy_engine.softmax_temp),
    "tau": float(pso_tau),
    "val_fitness": float(pso_best_fit),
}
with open("./pso_fuzzy_config.json", "w") as f:
    json.dump(pso_config, f, indent=2)

print("=" * 75)
print("PSO -> FUZZY FUSION -> SOFTMAX OPTIMIZATION COMPLETE (Validation Only)")
print("=" * 75)
print(f"Best Val Fitness (0.5*F1 + 0.3*AUC + 0.2*Sens): {pso_best_fit:.4f}")
print(f"Optimized low_bounds:   {tuple(round(x, 3) for x in pso_fuzzy_engine.low_bounds)}")
print(f"Optimized med_bounds:   {tuple(round(x, 3) for x in pso_fuzzy_engine.med_bounds)}")
print(f"Optimized high_bounds:  {tuple(round(x, 3) for x in pso_fuzzy_engine.high_bounds)}")
print(f"Optimized Softmax Temp: gamma = {pso_fuzzy_engine.softmax_temp:.3f}")
print(f"Optimized Threshold:    tau = {pso_tau:.3f}")
print("Saved configuration to ./pso_fuzzy_config.json")
""")

    # -------------------------------------------------------------
    # SECTION 9: STATISTICAL EVALUATION ON TEST SET
    # -------------------------------------------------------------
    add_md("""## 9. Test Set Benchmarking & 95% Bootstrap Confidence Intervals
Evaluates ResNet-101, DenseNet-201, Simple Average, Weighted Average, and Fuzzy Fusion on the untouched holdout test set with **1,000 bootstrap resamples**.""")

    add_code("""def compute_test_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    acc = (tp + tn) / (tp + tn + fp + fn + 1e-9)
    sens = tp / (tp + fn + 1e-9)
    spec = tn / (tn + fp + 1e-9)
    prec = tp / (tp + fp + 1e-9)
    f1 = 2 * prec * sens / (prec + sens + 1e-9)

    # Rank-sum AUC
    pos = (y_true == 1)
    n_p, n_n = np.sum(pos), np.sum(~pos)
    if n_p == 0 or n_n == 0:
        auc = 0.5
    else:
        ranks = np.argsort(np.argsort(y_prob)) + 1
        auc = float((np.sum(ranks[pos]) - n_p * (n_p + 1) / 2.0) / (n_p * n_n))

    return {"accuracy": acc, "sensitivity": sens, "specificity": spec, "precision": prec, "f1_score": f1, "roc_auc": auc}

def bootstrap_ci(y_true, y_prob, threshold=0.5, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    metrics = {k: [] for k in ["accuracy", "sensitivity", "specificity", "precision", "f1_score", "roc_auc"]}
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = compute_test_metrics(y_true[idx], y_prob[idx], threshold)
        for k in metrics:
            metrics[k].append(m[k])
    return {k: (np.percentile(v, 2.5), np.percentile(v, 97.5)) for k, v in metrics.items()}

# Models to compare
p_avg_test = 0.5 * (p_resnet_test + p_dense_test)
p_fuzzy_test = fuzzy_engine.predict_proba(p_resnet_test, p_dense_test)
p_pso_fuzzy_test = pso_fuzzy_engine.predict_proba(p_resnet_test, p_dense_test)

benchmarks = {
    "ResNet-101": (p_resnet_test, 0.50),
    "DenseNet-201": (p_dense_test, 0.50),
    "Simple Average": (p_avg_test, 0.50),
    f"Fuzzy Fusion (tau={best_tau:.2f})": (p_fuzzy_test, best_tau),
    f"PSO-Fuzzy Fusion (tau={pso_tau:.2f})": (p_pso_fuzzy_test, pso_tau)
}

final_results = {}
print("=" * 116)
print(f"{'Model / Framework':<34} | {'Accuracy (95% CI)':<22} | {'Sensitivity (Recall)':<22} | {'Specificity':<15} | {'ROC-AUC (95% CI)':<20}")
print("=" * 116)

for name, (prob, th) in benchmarks.items():
    m = compute_test_metrics(y_test, prob, th)
    ci = bootstrap_ci(y_test, prob, th, n_boot=1000)
    final_results[name] = {"metrics": m, "ci": ci}

    acc_s = f"{m['accuracy']*100:5.2f}% [{ci['accuracy'][0]*100:4.1f}-{ci['accuracy'][1]*100:4.1f}]"
    sen_s = f"{m['sensitivity']*100:5.2f}% [{ci['sensitivity'][0]*100:4.1f}-{ci['sensitivity'][1]*100:4.1f}]"
    spe_s = f"{m['specificity']*100:5.2f}% [{ci['specificity'][0]*100:4.1f}-{ci['specificity'][1]*100:4.1f}]"
    auc_s = f"{m['roc_auc']:.4f} [{ci['roc_auc'][0]:.3f}-{ci['roc_auc'][1]:.3f}]"
    print(f"{name:<34} | {acc_s:<22} | {sen_s:<22} | {spe_s:<15} | {auc_s:<20}")

print("=" * 116)

# Save JSON results
with open("./benchmark_results.json", "w") as f:
    json.dump({k: {m_k: float(m_v) for m_k, m_v in v["metrics"].items()} for k, v in final_results.items()}, f, indent=2)
print("Saved final benchmark results to ./benchmark_results.json")
""")

    # -------------------------------------------------------------
    # SECTION 10: PUBLICATION FIGURES
    # -------------------------------------------------------------
    add_md("""## 10. Publication-Quality Diagnostic Plots
Generates the PSO Convergence Curve, PSO-Optimized Fuzzy Membership Curves, Confusion Matrix, and ROC Curves.""")

    add_code("""fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. PSO Convergence Curve
axes[0, 0].plot(range(1, len(pso_history) + 1), pso_history, color="#16a085", lw=2.2, marker="o", markersize=3)
axes[0, 0].set_title("PSO Swarm Convergence (Validation Fitness)", fontsize=12, fontweight="bold")
axes[0, 0].set_xlabel("Iteration")
axes[0, 0].set_ylabel("Best Fitness (F1 + AUC + Sens - Brier)")
axes[0, 0].grid(alpha=0.3)

# 2. PSO-Optimized Fuzzy Membership Functions Plot
y_vals = np.linspace(0, 1, 200)
axes[0, 1].plot(y_vals, pso_fuzzy_engine._mu_low(y_vals), label="Low (Normal)", color="#2b5c8f", lw=2)
axes[0, 1].plot(y_vals, pso_fuzzy_engine._mu_med(y_vals), label="Medium (Uncertain)", color="#d97724", lw=2, linestyle="--")
axes[0, 1].plot(y_vals, pso_fuzzy_engine._mu_high(y_vals), label="High (Osteo)", color="#c0392b", lw=2)
axes[0, 1].set_title("PSO-Optimized Fuzzy Membership Functions", fontsize=12, fontweight="bold")
axes[0, 1].set_xlabel("Predicted Probability P(Osteoporosis)")
axes[0, 1].set_ylabel("Degree of Membership mu(P)")
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.3)

# 3. Confusion Matrix for PSO-Fuzzy Fusion
from sklearn.metrics import confusion_matrix
y_pred_pso = (p_pso_fuzzy_test >= pso_tau).astype(int)
cm = confusion_matrix(y_test, y_pred_pso)
axes[1, 0].imshow(cm, cmap="Blues", interpolation="nearest")
axes[1, 0].set_title(f"PSO-Fuzzy Confusion Matrix (tau={pso_tau:.2f})", fontsize=12, fontweight="bold")
axes[1, 0].set_xticks([0, 1]); axes[1, 0].set_yticks([0, 1])
axes[1, 0].set_xticklabels(["Normal", "Osteo"]); axes[1, 0].set_yticklabels(["Normal", "Osteo"])
axes[1, 0].set_xlabel("Predicted Label"); axes[1, 0].set_ylabel("True Label")
for i in range(2):
    for j in range(2):
        axes[1, 0].text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=14, fontweight="bold")

# 4. ROC Curves Comparison
from sklearn.metrics import roc_curve, auc
for name, (prob, _) in benchmarks.items():
    fpr, tpr, _ = roc_curve(y_test, prob)
    axes[1, 1].plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc(fpr, tpr):.3f})")

axes[1, 1].plot([0, 1], [0, 1], color="grey", linestyle=":")
axes[1, 1].set_title("Test Set ROC Curves", fontsize=12, fontweight="bold")
axes[1, 1].set_xlabel("False Positive Rate (1 - Specificity)")
axes[1, 1].set_ylabel("True Positive Rate (Sensitivity)")
axes[1, 1].legend(loc="lower right", fontsize=8.5)
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("./publication_figures.png", dpi=300)
plt.show()
print("Figure saved as ./publication_figures.png (300 DPI publication quality)")
""")

    add_md("""### 10.1 Grad-CAM Visual Explainability (ResNet-101 vs DenseNet-201)
Generates post-hoc **Gradient-weighted Class Activation Maps (Grad-CAM)** on representative holdout test radiographs (2 Normal, 2 Osteoporosis) to verify both backbones attend to anatomical bone structures (trabecular bone and cortical margins) rather than background artifacts. Models are loaded sequentially to preserve Colab T4 VRAM.""")

    add_code("""class GradCAM:
    \"\"\"Lightweight pure-PyTorch Grad-CAM compatible with ResNet-101 and DenseNet-201.\"\"\"
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._fh = target_layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.activations = out.detach()
        out.register_hook(lambda g: setattr(self, "gradients", g.detach()))
        return out.clone()  # Protects `out` from downstream inplace ReLU in DenseNet-201

    def generate(self, x: torch.Tensor, class_idx: int = 1):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            inp = x.detach().clone().requires_grad_(True)
            logits = self.model(inp)
            prob = float(torch.softmax(logits, dim=1)[0, class_idx].item())
            logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        return cam_np, prob

    def close(self):
        self._fh.remove()

def overlay_gradcam(rgb_uint8: np.ndarray, cam_np: np.ndarray, alpha: float = 0.40) -> np.ndarray:
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_np), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return np.uint8((1.0 - alpha) * rgb_uint8 + alpha * heatmap)

# Select 2 Normal + 2 Osteoporosis samples from holdout test split
norm_samples = [s for s in splits["test"] if s[1] == 0][:2]
ost_samples = [s for s in splits["test"] if s[1] == 1][:2]
cam_samples = norm_samples + ost_samples

cam_inputs, cam_rgbs, cam_meta = [], [], []
for img_path, lbl, cls_name in cam_samples:
    pil_img = Image.open(img_path).convert("RGB")
    clahe_224 = clahe_transform(roi_extractor(pil_img).resize((224, 224)))
    cam_rgbs.append(np.asarray(clahe_224))
    cam_inputs.append(eval_transform(pil_img).unsqueeze(0).to(device))
    cam_meta.append((os.path.basename(img_path), cls_name))

# Sequential Grad-CAM extraction: ResNet-101 first, then DenseNet-201
res_cams, res_probs = [], []
_res_m = build_resnet101().to(device)
_res_m.load_state_dict(torch.load("./checkpoints/best_resnet101.pth", map_location=device))
_gcam_r = GradCAM(_res_m, _res_m.layer4[-1])
for x_in in cam_inputs:
    c_r, p_r = _gcam_r.generate(x_in, class_idx=1)
    res_cams.append(c_r); res_probs.append(p_r)
_gcam_r.close(); del _res_m; gc.collect()
if device.type == "cuda": torch.cuda.empty_cache()

den_cams, den_probs = [], []
_den_m = build_densenet201().to(device)
_den_m.load_state_dict(torch.load("./checkpoints/best_densenet201.pth", map_location=device))
_gcam_d = GradCAM(_den_m, _den_m.features.norm5)
for x_in in cam_inputs:
    c_d, p_d = _gcam_d.generate(x_in, class_idx=1)
    den_cams.append(c_d); den_probs.append(p_d)
_gcam_d.close(); del _den_m; gc.collect()
if device.type == "cuda": torch.cuda.empty_cache()

n_rows = len(cam_samples)
fig, axes = plt.subplots(n_rows, 3, figsize=(12, 3.6 * n_rows))
if n_rows == 1:
    axes = axes[None, :]

for idx in range(n_rows):
    fname, true_cls = cam_meta[idx]
    p_fuz_i = float(pso_fuzzy_engine.predict_proba(res_probs[idx], den_probs[idx])[0])

    axes[idx, 0].imshow(cam_rgbs[idx])
    axes[idx, 0].set_title(f"True: {true_cls}\\n({fname})", fontsize=10, fontweight="bold")
    axes[idx, 0].axis("off")

    axes[idx, 1].imshow(overlay_gradcam(cam_rgbs[idx], res_cams[idx]))
    axes[idx, 1].set_title(f"ResNet-101 Grad-CAM\\nP(Osteo) = {res_probs[idx]*100:.1f}%", fontsize=10)
    axes[idx, 1].axis("off")

    axes[idx, 2].imshow(overlay_gradcam(cam_rgbs[idx], den_cams[idx]))
    axes[idx, 2].set_title(f"DenseNet-201 Grad-CAM\\nP(Osteo)={den_probs[idx]*100:.1f}% | PSO-Fuzzy={p_fuz_i*100:.1f}%", fontsize=10)
    axes[idx, 2].axis("off")

plt.tight_layout()
plt.savefig("./gradcam_explainability.png", dpi=300)
plt.show()
print("Saved Grad-CAM visualization to ./gradcam_explainability.png (300 DPI)")
""")

    # -------------------------------------------------------------
    # SECTION 11: SAVE, PACKAGE & BACKUP EXPERIMENTAL ARTIFACTS
    # -------------------------------------------------------------
    add_md("""## 11. Export & Persist Experimental Artifacts (Kaggle Output / Google Drive)
Packages all checkpoints, PSO config, benchmark metrics, and 300 DPI figures into a single `.zip`:
- **On Kaggle:** Saved directly in `/kaggle/working/` (persists automatically when you click **Save Version → Save & Run All**, plus provides a clickable download link).
- **On Google Colab:** Automatically backs up to Google Drive and triggers a browser download.""")

    add_code("""import os
import sys

zip_name = "osteoporosis_experiment_artifacts.zip"
!zip -q -r "{zip_name}" checkpoints/ benchmark_results.json pso_fuzzy_config.json publication_figures.png gradcam_explainability.png
print(f"Artifacts successfully packaged at ./{zip_name}")

IS_KAGGLE = os.path.exists("/kaggle/input")
IS_COLAB = ("google.colab" in sys.modules) or os.path.exists("/content/sample_data")

if IS_KAGGLE:
    print("=" * 70)
    print("KAGGLE OUTPUT READY (/kaggle/working/):")
    print("   - checkpoints/best_resnet101.pth & checkpoints/best_densenet201.pth")
    print("   - pso_fuzzy_config.json & benchmark_results.json")
    print("   - publication_figures.png & gradcam_explainability.png")
    print(f"   - {zip_name}")
    print("Tip: Click 'Save Version -> Save & Run All' to save outputs permanently.")
    print("=" * 70)
    try:
        from IPython.display import FileLink, display
        display(FileLink(zip_name))
    except Exception:
        pass
elif IS_COLAB:
    try:
        from google.colab import drive, files
        drive.mount('/content/drive')
        DRIVE_MODEL_DIR = "/content/drive/MyDrive/Osteoporosis_Models"
        !mkdir -p "{DRIVE_MODEL_DIR}"
        !cp -r checkpoints/* "{DRIVE_MODEL_DIR}/"
        !cp benchmark_results.json "{DRIVE_MODEL_DIR}/" 2>/dev/null || true
        !cp pso_fuzzy_config.json "{DRIVE_MODEL_DIR}/" 2>/dev/null || true
        !cp publication_figures.png "{DRIVE_MODEL_DIR}/" 2>/dev/null || true
        !cp gradcam_explainability.png "{DRIVE_MODEL_DIR}/" 2>/dev/null || true
        print(f"✅ Models permanently saved to Google Drive: {DRIVE_MODEL_DIR}")
        files.download(zip_name)
    except Exception as e:
        print(f"Colab backup/download note: {e}")
""")

    # -------------------------------------------------------------
    # SECTION 12: FAST LOADER (KAGGLE & COLAB)
    # -------------------------------------------------------------
    add_md("""## 12. Fast Loader for Future Sessions (Skip Training in 2 Seconds!)
Reloads saved weights from `/kaggle/working/checkpoints`, `/kaggle/input/...` (if saved as a Kaggle Dataset), or Google Drive without retraining.""")

    add_code("""import os
import sys
import glob
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
try:
    import cv2
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "opencv-python-headless"])
    import cv2

IS_KAGGLE = os.path.exists("/kaggle/input")
IS_COLAB = ("google.colab" in sys.modules) or os.path.exists("/content/sample_data")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DRIVE_MODEL_DIR = "/content/drive/MyDrive/Osteoporosis_Models"

if IS_COLAB and not os.path.exists("/content/drive/MyDrive"):
    try:
        from google.colab import drive
        drive.mount('/content/drive')
    except Exception:
        pass

class KneeJointROIExtractor:
    def __init__(self, min_keep_w=0.55, min_keep_h=0.60):
        self.min_keep_w = min_keep_w
        self.min_keep_h = min_keep_h

    def __call__(self, img):
        gray = np.asarray(img.convert("L"), dtype=np.float32)
        h, w = gray.shape
        if h < 32 or w < 32:
            return img
        c_mean = float(gray[:, int(0.30 * w):max(int(0.30 * w) + 1, int(0.70 * w))].mean())
        col_thresh = max(18.0, 0.28 * c_mean)
        col_valid = (gray.std(axis=0) > 6.0) & (gray.mean(axis=0) > col_thresh) & (gray.mean(axis=0) < 245.0)
        row_valid = (gray.std(axis=1) > 4.0) & (gray.mean(axis=1) > 12.0) & (gray.mean(axis=1) < 245.0)
        xs, ys = np.where(col_valid)[0], np.where(row_valid)[0]
        x0, x1 = (int(xs[0]), int(xs[-1]) + 1) if len(xs) > 0 else (0, w)
        y0, y1 = (int(ys[0]), int(ys[-1]) + 1) if len(ys) > 0 else (0, h)
        if (x1 - x0) < self.min_keep_w * w: x0, x1 = 0, w
        if (y1 - y0) < self.min_keep_h * h: y0, y1 = 0, h
        return img.crop((x0, y0, x1, y1))

class RadiographicCLAHE:
    def __init__(self, clip_limit=1.0, tile_grid_size=(8, 8), blend_alpha=0.20):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.blend_alpha = blend_alpha

    def __call__(self, img):
        arr = np.asarray(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_enhanced = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size).apply(l_chan)
        l_blended = cv2.addWeighted(l_enhanced, self.blend_alpha, l_chan, 1.0 - self.blend_alpha, 0)
        return Image.fromarray(cv2.cvtColor(cv2.merge((l_blended, a_chan, b_chan)), cv2.COLOR_LAB2RGB))

# Preprocessing (ROI Extraction + CLAHE)
eval_transform = transforms.Compose([
    KneeJointROIExtractor(min_keep_w=0.55, min_keep_h=0.60),
    transforms.Resize((224, 224)),
    RadiographicCLAHE(clip_limit=1.0, tile_grid_size=(8, 8), blend_alpha=0.20),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def build_eval_resnet():
    m = models.resnet101(weights=None)
    m.fc = nn.Sequential(
        nn.Dropout(0.3), nn.Linear(m.fc.in_features, 256), nn.ReLU(),
        nn.BatchNorm1d(256), nn.Dropout(0.15), nn.Linear(256, 2)
    )
    return m

def build_eval_densenet():
    m = models.densenet201(weights=None)
    m.classifier = nn.Sequential(
        nn.Dropout(0.3), nn.Linear(m.classifier.in_features, 256), nn.ReLU(),
        nn.BatchNorm1d(256), nn.Dropout(0.15), nn.Linear(256, 2)
    )
    return m

# Auto-locate checkpoints across ./checkpoints, /kaggle/input, or Google Drive
resnet_model = build_eval_resnet().to(device)
densenet_model = build_eval_densenet().to(device)

res_candidates = ["./checkpoints/best_resnet101.pth", f"{DRIVE_MODEL_DIR}/best_resnet101.pth"]
den_candidates = ["./checkpoints/best_densenet201.pth", f"{DRIVE_MODEL_DIR}/best_densenet201.pth"]
if IS_KAGGLE:
    res_candidates.extend(sorted(glob.glob("/kaggle/input/**/best_resnet101.pth", recursive=True)))
    den_candidates.extend(sorted(glob.glob("/kaggle/input/**/best_densenet201.pth", recursive=True)))

res_ckpt = next((p for p in res_candidates if os.path.exists(p)), None)
den_ckpt = next((p for p in den_candidates if os.path.exists(p)), None)

if res_ckpt and den_ckpt:
    resnet_model.load_state_dict(torch.load(res_ckpt, map_location=device))
    densenet_model.load_state_dict(torch.load(den_ckpt, map_location=device))
    resnet_model.eval()
    densenet_model.eval()
    print("=" * 65)
    print("🎉 SUCCESS: Loaded trained models in 2 seconds!")
    print(f"   Loaded: {res_ckpt}")
    print(f"   Loaded: {den_ckpt}")
    print("=" * 65)
else:
    print("⚠️ Checkpoint files not found in ./checkpoints, /kaggle/input, or Google Drive. Run Sections 6–11 first.")
""")

    # -------------------------------------------------------------
    # SECTION 13: INTERACTIVE INFERENCE ON NEW IMAGES
    # -------------------------------------------------------------
    add_md("""## 13. Test With Your Own New Images (Kaggle & Colab Diagnostic Demo)
- **On Kaggle:** Either set `CUSTOM_IMAGE_PATHS = ["/kaggle/input/.../xray.jpg"]` below, upload images to `/kaggle/working/`, or leave empty to automatically demo on unseen `splits["test"]` radiographs.
- **On Colab:** Prompts a file upload button automatically.""")

    add_code("""import os
import io
import sys
import json
import glob
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
try:
    import cv2
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "opencv-python-headless"])
    import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models

IS_KAGGLE = os.path.exists("/kaggle/input")
IS_COLAB = ("google.colab" in sys.modules) or os.path.exists("/content/sample_data")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Optional for Kaggle/Local: paste any image path(s) here to test them directly
CUSTOM_IMAGE_PATHS = []

class KneeJointROIExtractor:
    def __init__(self, min_keep_w=0.55, min_keep_h=0.60):
        self.min_keep_w = min_keep_w
        self.min_keep_h = min_keep_h

    def __call__(self, img):
        gray = np.asarray(img.convert("L"), dtype=np.float32)
        h, w = gray.shape
        if h < 32 or w < 32:
            return img
        c_mean = float(gray[:, int(0.30 * w):max(int(0.30 * w) + 1, int(0.70 * w))].mean())
        col_thresh = max(18.0, 0.28 * c_mean)
        col_valid = (gray.std(axis=0) > 6.0) & (gray.mean(axis=0) > col_thresh) & (gray.mean(axis=0) < 245.0)
        row_valid = (gray.std(axis=1) > 4.0) & (gray.mean(axis=1) > 12.0) & (gray.mean(axis=1) < 245.0)
        xs, ys = np.where(col_valid)[0], np.where(row_valid)[0]
        x0, x1 = (int(xs[0]), int(xs[-1]) + 1) if len(xs) > 0 else (0, w)
        y0, y1 = (int(ys[0]), int(ys[-1]) + 1) if len(ys) > 0 else (0, h)
        if (x1 - x0) < self.min_keep_w * w: x0, x1 = 0, w
        if (y1 - y0) < self.min_keep_h * h: y0, y1 = 0, h
        return img.crop((x0, y0, x1, y1))

class RadiographicCLAHE:
    def __init__(self, clip_limit=1.0, tile_grid_size=(8, 8), blend_alpha=0.20):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.blend_alpha = blend_alpha

    def __call__(self, img):
        arr = np.asarray(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_enhanced = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size).apply(l_chan)
        l_blended = cv2.addWeighted(l_enhanced, self.blend_alpha, l_chan, 1.0 - self.blend_alpha, 0)
        return Image.fromarray(cv2.cvtColor(cv2.merge((l_blended, a_chan, b_chan)), cv2.COLOR_LAB2RGB))

# 1. Image Preprocessing (matches training ROI + CLAHE pipeline)
roi_op = KneeJointROIExtractor(min_keep_w=0.55, min_keep_h=0.60)
clahe_op = RadiographicCLAHE(clip_limit=1.0, tile_grid_size=(8, 8), blend_alpha=0.20)
eval_transform = transforms.Compose([
    roi_op,
    transforms.Resize((224, 224)),
    clahe_op,
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class StandaloneGradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self._fh = target_layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.activations = out.detach()
        out.register_hook(lambda g: setattr(self, "gradients", g.detach()))
        return out.clone()

    def generate(self, x, class_idx=1):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            inp = x.detach().clone().requires_grad_(True)
            logits = self.model(inp)
            prob = float(torch.softmax(logits, dim=1)[0, class_idx].item())
            logits[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()
        return (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8), prob

    def close(self):
        self._fh.remove()

def _overlay_cam(rgb_uint8, cam_np, alpha=0.40):
    hm = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam_np), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return np.uint8((1.0 - alpha) * rgb_uint8 + alpha * hm)

# 2. Re-create Model Architectures if not in memory
def _build_res():
    m = models.resnet101(weights=None)
    m.fc = nn.Sequential(
        nn.Dropout(0.3), nn.Linear(m.fc.in_features, 256), nn.ReLU(),
        nn.BatchNorm1d(256), nn.Dropout(0.15), nn.Linear(256, 2)
    )
    return m

def _build_dense():
    m = models.densenet201(weights=None)
    m.classifier = nn.Sequential(
        nn.Dropout(0.3), nn.Linear(m.classifier.in_features, 256), nn.ReLU(),
        nn.BatchNorm1d(256), nn.Dropout(0.15), nn.Linear(256, 2)
    )
    return m

# Auto-locate model checkpoints (local, /kaggle/input, or Google Drive)
if 'resnet_model' not in globals() or 'densenet_model' not in globals():
    res_candidates = ["./checkpoints/best_resnet101.pth", "/content/drive/MyDrive/Osteoporosis_Models/best_resnet101.pth"]
    den_candidates = ["./checkpoints/best_densenet201.pth", "/content/drive/MyDrive/Osteoporosis_Models/best_densenet201.pth"]
    if IS_KAGGLE:
        res_candidates.extend(sorted(glob.glob("/kaggle/input/**/best_resnet101.pth", recursive=True)))
        den_candidates.extend(sorted(glob.glob("/kaggle/input/**/best_densenet201.pth", recursive=True)))

    res_ckpt = next((p for p in res_candidates if os.path.exists(p)), None)
    den_ckpt = next((p for p in den_candidates if os.path.exists(p)), None)

    if (res_ckpt is None or den_ckpt is None) and IS_COLAB:
        try:
            from google.colab import drive
            drive.mount('/content/drive')
            res_ckpt = next((p for p in res_candidates if os.path.exists(p)), None)
            den_ckpt = next((p for p in den_candidates if os.path.exists(p)), None)
        except Exception:
            pass

    if res_ckpt and den_ckpt:
        print(f"Loading weights from:\\n  ResNet: {res_ckpt}\\n  DenseNet: {den_ckpt}")
        resnet_model = _build_res().to(device)
        densenet_model = _build_dense().to(device)
        resnet_model.load_state_dict(torch.load(res_ckpt, map_location=device))
        densenet_model.load_state_dict(torch.load(den_ckpt, map_location=device))
        resnet_model.eval()
        densenet_model.eval()
    else:
        raise FileNotFoundError(
            "❌ Model weights not found in './checkpoints/', '/kaggle/input/', or Google Drive!\\n"
            "Please run Sections 6–7 once so weights are created."
        )

# 3. PSO-Tuned Fuzzy Fusion -> Softmax Classifier
class StandaloneFuzzy:
    def __init__(self, low_bounds=(0.15, 0.40), med_bounds=(0.25, 0.50, 0.75), high_bounds=(0.60, 0.85), softmax_temp=4.0):
        self.l_a, self.l_b = low_bounds
        self.m_a, self.m_b, self.m_c = med_bounds
        self.h_a, self.h_b = high_bounds
        self.softmax_temp = float(softmax_temp)
        self.y = np.linspace(0.0, 1.0, 101)
        self.out_l = np.clip((self.l_b - self.y) / (self.l_b - self.l_a + 1e-9), 0.0, 1.0)
        self.out_l[self.y <= self.l_a] = 1.0; self.out_l[self.y >= self.l_b] = 0.0
        self.out_m = np.clip(np.maximum(0.0, np.minimum((self.y - self.m_a) / (self.m_b - self.m_a + 1e-9), (self.m_c - self.y) / (self.m_c - self.m_b + 1e-9))), 0.0, 1.0)
        self.out_h = np.clip((self.y - self.h_a) / (self.h_b - self.h_a + 1e-9), 0.0, 1.0)
        self.out_h[self.y >= self.h_b] = 1.0; self.out_h[self.y <= self.h_a] = 0.0
        self.c_min = float(np.sum(self.out_l * self.y) / (np.sum(self.out_l) + 1e-9))
        self.c_max = float(np.sum(self.out_h * self.y) / (np.sum(self.out_h) + 1e-9))

    def _mamdani(self, p1, p2):
        l1, m1, h1 = self._fuzz(p1)
        l2, m2, h2 = self._fuzz(p2)
        w = [min(l1,l2), min(l1,m2), min(l1,h2), min(m1,l2), min(m1,m2), min(m1,h2), min(h1,l2), min(h1,m2), min(h1,h2)]
        agg = np.maximum.reduce([
            np.minimum(max(w[0],w[1],w[3]), self.out_l),
            np.minimum(max(w[2],w[4],w[6]), self.out_m),
            np.minimum(max(w[5],w[7],w[8]), self.out_h)
        ])
        den = np.sum(agg)
        return float(np.sum(agg * self.y) / (den + 1e-9)) if den > 1e-7 else float(0.5*(p1+p2))

    def predict(self, p1, p2):
        f_raw = self._mamdani(p1, p2)
        f_ost = float(np.clip((f_raw - self.c_min) / (self.c_max - self.c_min + 1e-9), 0.0, 1.0))
        f_norm = 1.0 - f_ost
        logits = self.softmax_temp * np.array([f_norm, f_ost], dtype=np.float64)
        exp_l = np.exp(logits - np.max(logits))
        return float((exp_l / np.sum(exp_l))[1])

    def _fuzz(self, x):
        l = max(0.0, min(1.0, (self.l_b - x) / (self.l_b - self.l_a + 1e-9))) if x > self.l_a else 1.0
        if x >= self.l_b: l = 0.0
        m = max(0.0, min((x - self.m_a) / (self.m_b - self.m_a + 1e-9), (self.m_c - x) / (self.m_c - self.m_b + 1e-9)))
        h = max(0.0, min(1.0, (x - self.h_a) / (self.h_b - self.h_a + 1e-9))) if x < self.h_b else 1.0
        if x <= self.h_a: h = 0.0
        return l, m, h

cfg_candidates = ["./pso_fuzzy_config.json", "/content/drive/MyDrive/Osteoporosis_Models/pso_fuzzy_config.json"]
if IS_KAGGLE:
    cfg_candidates.extend(sorted(glob.glob("/kaggle/input/**/pso_fuzzy_config.json", recursive=True)))
pso_cfg_path = next((p for p in cfg_candidates if os.path.exists(p)), None)
if pso_cfg_path:
    with open(pso_cfg_path, "r") as f:
        _cfg = json.load(f)
    fuzzy_engine = StandaloneFuzzy(_cfg["low_bounds"], _cfg["med_bounds"], _cfg["high_bounds"], _cfg.get("softmax_temp", 4.0))
    best_tau = float(_cfg["tau"])
    print(f"Loaded PSO-tuned fuzzy->softmax config from {pso_cfg_path} (gamma={fuzzy_engine.softmax_temp:.2f}, tau={best_tau:.2f})")
else:
    fuzzy_engine = StandaloneFuzzy()
    best_tau = 0.50

# 4. Image Loader (Custom Paths -> Working Dir -> Colab Upload -> Unseen Test Preview)
images_to_run = []
for cp in CUSTOM_IMAGE_PATHS:
    if os.path.exists(cp):
        images_to_run.append((os.path.basename(cp), Image.open(cp).convert("RGB")))

if not images_to_run:
    panel_files = sorted(glob.glob("*.jpeg") + glob.glob("*.jpg") + glob.glob("*.png"))
    for pf in panel_files:
        if "figure" not in pf.lower() and "gradcam" not in pf.lower():
            images_to_run.append((pf, Image.open(pf).convert("RGB")))

if not images_to_run and IS_COLAB:
    try:
        from google.colab import files
        print("\\n📸 Click 'Choose Files' to upload a new Knee X-Ray:")
        uploaded = files.upload()
        for fname in uploaded.keys():
            images_to_run.append((fname, Image.open(io.BytesIO(uploaded[fname])).convert("RGB")))
    except Exception:
        pass

if not images_to_run and "splits" in globals() and splits.get("test"):
    print("No custom images provided; previewing 2 unseen samples from holdout test split (1 Normal, 1 Osteoporosis):")
    demo_n = next((s for s in splits["test"] if s[1] == 0), None)
    demo_o = next((s for s in splits["test"] if s[1] == 1), None)
    for sample in [s for s in (demo_n, demo_o) if s is not None]:
        images_to_run.append((f"{sample[2]}__{os.path.basename(sample[0])}", Image.open(sample[0]).convert("RGB")))

if not images_to_run:
    print("⚠️ No images found. Set CUSTOM_IMAGE_PATHS = ['/kaggle/input/.../img.jpg'] or upload an image to /kaggle/working/.")
else:
    gcam_res = StandaloneGradCAM(resnet_model, resnet_model.layer4[-1])
    gcam_den = StandaloneGradCAM(densenet_model, densenet_model.features.norm5)
    try:
        for filename, img in images_to_run:
            tensor = eval_transform(img).unsqueeze(0).to(device)
            cam_res, p_res = gcam_res.generate(tensor, class_idx=1)
            cam_den, p_den = gcam_den.generate(tensor, class_idx=1)
            clahe_rgb = np.asarray(clahe_op(roi_op(img).resize((224, 224))))

            p_fuz = fuzzy_engine.predict(p_res, p_den)
            diagnosis = "OSTEOPOROSIS" if p_fuz >= best_tau else "NORMAL"
            diag_color = "#c0392b" if diagnosis == "OSTEOPOROSIS" else "#27ae60"

            fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(20, 4.5))
            ax1.imshow(clahe_rgb)
            ax1.set_title(f"ROI + CLAHE Input\\n{filename}", fontsize=10, fontweight="bold")
            ax1.axis("off")

            ax2.imshow(_overlay_cam(clahe_rgb, cam_res))
            ax2.set_title(f"ResNet-101 Grad-CAM\\nP(Osteo)={p_res*100:.1f}%", fontsize=10, fontweight="bold")
            ax2.axis("off")

            ax3.imshow(_overlay_cam(clahe_rgb, cam_den))
            ax3.set_title(f"DenseNet-201 Grad-CAM\\nP(Osteo)={p_den*100:.1f}%", fontsize=10, fontweight="bold")
            ax3.axis("off")

            models_names = ["ResNet-101", "DenseNet-201", "PSO-Fuzzy"]
            scores = [p_res, p_den, p_fuz]
            bars = ax4.barh(models_names, scores, color=["#2980b9", "#8e44ad", diag_color], height=0.5)
            ax4.axvline(best_tau, color="black", linestyle="--", label=f"Threshold (tau={best_tau:.2f})")
            ax4.set_xlim(0, 1.0)
            ax4.set_xlabel("Osteoporosis Probability")
            ax4.set_title(f"Diagnosis: {diagnosis} ({p_fuz*100:.1f}%)", fontweight="bold", color=diag_color)
            ax4.legend(loc="lower right", fontsize=8.5)

            for bar in bars:
                w = bar.get_width()
                ax4.text(w + 0.02, bar.get_y() + bar.get_height()/2, f"{w*100:.1f}%", va="center", fontweight="bold")

            plt.tight_layout()
            plt.show()

            print("=" * 55)
            print(f"IMAGE:                  {filename}")
            print(f"FINAL CLINICAL OPINION: >> {diagnosis} <<")
            print(f"FUZZY CONFIDENCE:       {p_fuz*100:.2f}%")
            print("=" * 55)
    finally:
        gcam_res.close()
        gcam_den.close()
""")

    out_path = "Osteoporosis_Fuzzy_Fusion_Colab.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Successfully generated {out_path}")

    # Generate ResNet-152 + DenseNet-201 variant with identical pipeline
    import copy
    nb_152 = copy.deepcopy(nb)
    nb_152["metadata"]["colab"]["name"] = "Osteoporosis_ResNet152_DenseNet201_Fuzzy_Fusion_Colab.ipynb"
    replacements = [
        ("ResNet101", "ResNet152"),
        ("ResNet-101", "ResNet-152"),
        ("resnet101", "resnet152"),
        ('train_backbone("densenet201"', 'train_backbone("densenet201_r152"'),
        ("best_densenet201.pth", "best_densenet201_r152.pth"),
        ("pso_fuzzy_config.json", "pso_fuzzy_config_r152.json"),
        ("benchmark_results.json", "benchmark_results_r152.json"),
        ("publication_figures.png", "publication_figures_r152.png"),
        ("gradcam_explainability.png", "gradcam_explainability_r152.png"),
        ("Osteoporosis_Models", "Osteoporosis_Models_ResNet152"),
        ("osteoporosis_experiment_artifacts", "osteoporosis_resnet152_experiment_artifacts"),
    ]
    for cell in nb_152["cells"]:
        new_src = []
        for line in cell["source"]:
            for old, new in replacements:
                line = line.replace(old, new)
            new_src.append(line)
        cell["source"] = new_src

    out_152 = "Osteoporosis_ResNet152_DenseNet201_Fuzzy_Fusion_Colab.ipynb"
    with open(out_152, "w", encoding="utf-8") as f:
        json.dump(nb_152, f, indent=2)
    print(f"Successfully generated {out_152}")

    # Generate Kaggle-named copies (identical Kaggle-ready code)
    for src_nb, k_name in [
        (nb, "Osteoporosis_ResNet101_DenseNet201_Kaggle.ipynb"),
        (nb_152, "Osteoporosis_ResNet152_DenseNet201_Kaggle.ipynb"),
    ]:
        nb_k = copy.deepcopy(src_nb)
        nb_k["metadata"]["colab"]["name"] = k_name
        with open(k_name, "w", encoding="utf-8") as f:
            json.dump(nb_k, f, indent=2)
        print(f"Successfully generated {k_name}")

if __name__ == "__main__":
    build_colab_notebook()
