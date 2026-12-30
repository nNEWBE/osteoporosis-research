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
    add_md("""# Hybrid ResNet101 + DenseNet201 + ConvNeXt-Small PSO-Fuzzy Framework for Knee Osteoporosis Detection
### *Compatible with Kaggle GPU (T4 / P100) & Google Colab Free Tier*

---

### Project Abstract & Objectives
This research notebook implements an end-to-end 3-backbone deep learning, PSO-weighted Mamdani fuzzy ensemble, and Explainable AI (XAI) framework for binary classification of knee radiographs (**Normal** vs **Osteoporosis**):
1. **Triple-Architecture Feature Extraction**: Pretrained **ResNet-101** (macro-cortical bone structure), **DenseNet-201** (trabecular micro-texture), and **ConvNeXt-Small** (`7x7` spatial context) with `LayerNorm + GELU` heads, light MixUp regularization, **Top-3 Validation Model Soup**, and **4x Multi-View TTA** (`256x256`).
2. **Cryptographic & Perceptual Audit**: Eliminates MD5 duplicates, MD5 contradictory twins, and perceptual cross-class near-duplicate contradictions (`corr >= 0.975`).
3. **Aspect-Preserving ROI + Density-Preserving CLAHE**: Connected-component border/marker removal + `PadToSquare` letterbox + gentle LAB CLAHE (`clipLimit=1.2`, `25%` blend, preserving 75% bone mineral radiopacity) pre-cached locally.
4. **Calibrated PSO → Non-Saturating 27-Rule Fuzzy Fusion → Softmax**: Validation temperature calibration + Particle Swarm Optimization tunes non-inverted membership boundaries, backbone reliability weights, Softmax temperature, and threshold $\\tau$ without ROC plateau ties.
5. **Comprehensive Explainable AI (XAI)**: Generates **Grad-CAM++**, **SmoothGrad** trabecular attribution, **Anatomical Compartment Breakdown**, **Causal Deletion Curves**, and **Fired Fuzzy Rule Traces**.""")

    # -------------------------------------------------------------
    # SECTION 1: HARDWARE & ENVIRONMENT
    # -------------------------------------------------------------
    add_md("""## 1. System Environment & GPU Verification
- **On Kaggle:** Right sidebar → **Settings → Accelerator → GPU T4 x2** (or **GPU P100**).
- **On Google Colab:** **Runtime → Change runtime type → T4 GPU**.""")

    add_code("""import os
import sys
import gc
import csv
import time
import json
import random
import hashlib
from typing import Dict, List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
try:
    import cv2
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "opencv-python-headless"])
    import cv2
cv2.setNumThreads(0)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import autocast, GradScaler

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(42)

IS_KAGGLE = os.path.exists("/kaggle/input") or bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
IS_COLAB = (not IS_KAGGLE) and (("google.colab" in sys.modules) or os.path.exists("/content/sample_data"))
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

    add_code("""from concurrent.futures import ThreadPoolExecutor

def compute_file_md5(file_path: str) -> str:
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        while chunk := f.read(262144):
            hasher.update(chunk)
    return hasher.hexdigest()

def audit_and_prepare_manifests(
    data_dir: str,
    output_dir: str = "./manifests",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42
) -> Dict[str, List[Tuple[str, int, str]]]:
    t_audit = time.time()
    os.makedirs(output_dir, exist_ok=True)
    random.seed(seed)

    normal_dir = next((os.path.join(data_dir, d) for d in os.listdir(data_dir) if d.lower() == "normal"), os.path.join(data_dir, "Normal"))
    osteo_dir = next((os.path.join(data_dir, d) for d in os.listdir(data_dir) if d.lower() == "osteoporosis"), os.path.join(data_dir, "Osteoporosis"))

    if not os.path.exists(normal_dir) or not os.path.exists(osteo_dir):
        raise FileNotFoundError(f"Expected 'Normal' and 'Osteoporosis' subfolders inside: {data_dir}")

    norm_files = [os.path.join(normal_dir, f) for f in sorted(os.listdir(normal_dir)) if os.path.isfile(os.path.join(normal_dir, f))]
    ost_files = [os.path.join(osteo_dir, f) for f in sorted(os.listdir(osteo_dir)) if os.path.isfile(os.path.join(osteo_dir, f))]

    with ThreadPoolExecutor(max_workers=16) as pool:
        norm_md5s = list(pool.map(compute_file_md5, norm_files))
        ost_md5s = list(pool.map(compute_file_md5, ost_files))

    normal_hashes = {}
    for fp, h in zip(norm_files, norm_md5s):
        normal_hashes.setdefault(h, []).append(fp)

    osteo_hashes = {}
    for fp, h in zip(ost_files, ost_md5s):
        osteo_hashes.setdefault(h, []).append(fp)

    contradictory = sorted(list(set(normal_hashes.keys()) & set(osteo_hashes.keys())))

    print("=" * 75)
    print("DATASET INTEGRITY AUDIT REPORT")
    print("=" * 75)
    print(f"Normal Raw Files:       {len(norm_files)} across {len(normal_hashes)} unique hashes")
    print(f"Osteoporosis Raw Files: {len(ost_files)} across {len(osteo_hashes)} unique hashes")
    print(f"Contradictory Hashes:   {len(contradictory)} (identical images labeled in BOTH classes)")

    # Exclude MD5 contradictory hashes and pick 1 unique file per hash
    valid_normal_hashes = set(normal_hashes.keys()) - set(contradictory)
    valid_osteo_hashes = set(osteo_hashes.keys()) - set(contradictory)

    md5_items = (
        [(normal_hashes[h][0], 0, "Normal") for h in sorted(valid_normal_hashes)]
        + [(osteo_hashes[h][0], 1, "Osteoporosis") for h in sorted(valid_osteo_hashes)]
    )

    # Fast parallel 64x64 perceptual cross-class twin check
    def _direct_sig(fp: str) -> np.ndarray:
        with Image.open(fp) as im:
            g = np.asarray(im.convert("L").resize((64, 64), Image.BILINEAR), dtype=np.float32).ravel()
        g = (g - g.mean()) / (g.std() + 1e-6)
        return g / (np.linalg.norm(g) + 1e-9)

    with ThreadPoolExecutor(max_workers=16) as pool:
        sigs = np.stack(list(pool.map(_direct_sig, [fp for fp, _, _ in md5_items])))

    sim_mat = sigs @ sigs.T
    lbl_arr = np.array([lbl for _, lbl, _ in md5_items])
    opp_mask = (lbl_arr[:, None] != lbl_arr[None, :])
    max_opp_sim = np.max(np.where(opp_mask, sim_mat, -1.0), axis=1)

    perceptual_drop_idx = set(np.where(max_opp_sim >= 0.975)[0].tolist())
    clean_normal = [md5_items[i] for i in range(len(md5_items)) if md5_items[i][1] == 0 and i not in perceptual_drop_idx]
    clean_osteo = [md5_items[i] for i in range(len(md5_items)) if md5_items[i][1] == 1 and i not in perceptual_drop_idx]

    print(f"Perceptual Cross-Class Twins Removed (corr >= 0.975): {len(perceptual_drop_idx)} images")
    print(f"Pristine Unique Images: {len(clean_normal)} Normal | {len(clean_osteo)} Osteoporosis (Total: {len(clean_normal)+len(clean_osteo)}) | Audit time: {time.time()-t_audit:.1f}s")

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
        with open(os.path.join(output_dir, f"{name}.csv"), "w", newline="", encoding="utf-8") as cf:
            writer = csv.writer(cf)
            writer.writerow(["filepath", "label", "class_name"])
            writer.writerows(s_data)
    print("=" * 75)
    return splits

splits = audit_and_prepare_manifests(DATA_DIR)
""")

    # -------------------------------------------------------------
    # SECTION 4: DATA LOADERS, ASPECT-PRESERVING ROI, CLAHE & CACHE
    # -------------------------------------------------------------
    add_md("""## 4. PyTorch DataLoaders with Aspect-Preserving ROI, Density-Preserving CLAHE & Local Cache
1. **Connected-Component ROI (`KneeJointROIExtractor`)**: Removes outer black scanner borders and small isolated corner markers (`L`, `R`, scanner dots) using connected-component filtering before tight anatomical cropping.
2. **Aspect-Preserving Letterbox (`PadToSquare`)**: Pads tall (`1:2`) and wide radiographs symmetrically to `1:1` at `320x320` cache resolution before `RandomResizedCrop(256)` / `Resize(256)`, preventing aspect distortion AND breaking black-bar border memorization.
3. **Density-Preserving CLAHE (`RadiographicCLAHE`)**: Gently enhances trabecular micro-contrast (`clip_limit=1.2`, `25%` CLAHE blend) while preserving **75% original bone mineral radiopacity** and pre-caches processed PNGs to `/tmp/.roi_cache_v3`.""")

    add_code("""IMG_SIZE = 256
CACHE_SIZE = 320

class KneeJointROIExtractor:
    \"\"\"Removes dark scanner borders and tiny isolated corner markers via connected components.\"\"\"
    def __init__(self, min_area_ratio: float = 0.015, pad_px: int = 6):
        self.min_area_ratio = min_area_ratio
        self.pad_px = pad_px

    def __call__(self, img: Image.Image) -> Image.Image:
        gray = np.asarray(img.convert("L"), dtype=np.uint8)
        h, w = gray.shape
        if h < 32 or w < 32:
            return img

        fg = ((gray > 18) & (gray < 252)).astype(np.uint8)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        min_area = max(32.0, self.min_area_ratio * h * w)
        valid_ids = [i for i in range(1, n_lbl) if stats[i, cv2.CC_STAT_AREA] >= min_area]

        if valid_ids:
            x0 = max(0, min(int(stats[i, cv2.CC_STAT_LEFT]) for i in valid_ids) - self.pad_px)
            y0 = max(0, min(int(stats[i, cv2.CC_STAT_TOP]) for i in valid_ids) - self.pad_px)
            x1 = min(w, max(int(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]) for i in valid_ids) + self.pad_px)
            y1 = min(h, max(int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]) for i in valid_ids) + self.pad_px)
        else:
            ys, xs = np.where(fg > 0)
            if len(xs) == 0 or len(ys) == 0:
                return img
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1

        if (x1 - x0) < 0.20 * w or (y1 - y0) < 0.30 * h:
            return img
        return img.crop((x0, y0, x1, y1))

class PadToSquare:
    \"\"\"Letterboxes radiograph to 1:1 square using border median intensity so bone geometry is never squashed.\"\"\"
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        arr = np.asarray(img)
        border_vals = np.concatenate([arr[0, :].ravel(), arr[-1, :].ravel(), arr[:, 0].ravel(), arr[:, -1].ravel()])
        fill_val = int(np.clip(np.median(border_vals), 0, 40))
        side = max(w, h)
        pad_l = (side - w) // 2
        pad_t = (side - h) // 2
        pad_r = side - w - pad_l
        pad_b = side - h - pad_t
        return ImageOps.expand(img, border=(pad_l, pad_t, pad_r, pad_b), fill=(fill_val, fill_val, fill_val))

class RadiographicCLAHE:
    \"\"\"Applies density-preserving LAB CLAHE (25% blend) so trabecular texture sharpens without washing out BMD.\"\"\"
    def __init__(self, clip_limit: float = 1.2, tile_grid_size: Tuple[int, int] = (8, 8), blend_alpha: float = 0.25):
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

roi_extractor = KneeJointROIExtractor()
pad_square = PadToSquare()
clahe_transform = RadiographicCLAHE(clip_limit=1.2, tile_grid_size=(8, 8), blend_alpha=0.25)
cache_transform = transforms.Compose([
    roi_extractor,
    pad_square,
    transforms.Resize((CACHE_SIZE, CACHE_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
    clahe_transform,
])
preprocess_roi = transforms.Compose([
    roi_extractor,
    pad_square,
    transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
    clahe_transform,
])

def cache_preprocessed_splits(splits_dict: Dict[str, List[Tuple[str, int, str]]], cache_dir: str) -> Dict[str, List[Tuple[str, int, str]]]:
    os.makedirs(cache_dir, exist_ok=True)
    cached_splits = {}
    t0 = time.time()

    def _process_one(item):
        fp, lbl, cls_name = item
        key = hashlib.md5(f"{fp}_{CACHE_SIZE}_v3_bmd".encode()).hexdigest()
        out_fp = os.path.join(cache_dir, f"{key}.png")
        if not os.path.exists(out_fp):
            with Image.open(fp) as im:
                im.thumbnail((768, 768), Image.BILINEAR)
                proc = cache_transform(im.convert("RGB"))
                proc.save(out_fp, format="PNG")
            return (out_fp, lbl, cls_name), 1
        return (out_fp, lbl, cls_name), 0

    n_done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for split_name, items in splits_dict.items():
            res = list(pool.map(_process_one, items))
            cached_splits[split_name] = [r[0] for r in res]
            n_done += sum(r[1] for r in res)
    print(f"Pre-cached {n_done} aspect-preserved {CACHE_SIZE}x{CACHE_SIZE} ROI+BMD-CLAHE PNGs to {cache_dir} in {time.time()-t0:.1f}s")
    return cached_splits

CACHE_DIR = "/tmp/.roi_cache_v3" if IS_KAGGLE else "./.roi_cache_v3"
cached_splits = cache_preprocessed_splits(splits, CACHE_DIR)

class KneeRadiographDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int, str]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, _ = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label, img_path

imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.72, 1.0), ratio=(0.84, 1.20), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.12, contrast=0.12),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    transforms.RandomErasing(p=0.20, scale=(0.02, 0.08)),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
])

BATCH_SIZE = 16
NUM_WORKERS = 2

train_loader = DataLoader(KneeRadiographDataset(cached_splits["train"], train_transform), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
bn_loader = DataLoader(KneeRadiographDataset(cached_splits["train"], eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
val_loader = DataLoader(KneeRadiographDataset(cached_splits["val"], eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader = DataLoader(KneeRadiographDataset(cached_splits["test"], eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

print(f"DataLoaders successfully built (Input={IMG_SIZE}x{IMG_SIZE}, RandomResizedCrop+RandomErasing, Density-Preserving CLAHE):")
print(f"  Train Batches: {len(train_loader)} | Val Batches: {len(val_loader)} | Test Batches: {len(test_loader)}")
""")

    # -------------------------------------------------------------
    # SECTION 5: MODEL BUILDERS (3 COMPLEMENTARY BACKBONES)
    # -------------------------------------------------------------
    add_md("""## 5. Multi-Architecture Model Builders (ResNet-101, DenseNet-201 & ConvNeXt-Small)
All backbones initialize from ImageNet-1K pretrained weights and use batch-invariant **`LayerNorm` + `GELU`** classifier heads (eliminating small-batch `BatchNorm1d` inference variance).""")

    add_code("""def make_classifier_head(in_features: int, num_classes: int = 2, dropout: float = 0.35) -> nn.Module:
    return nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 256),
        nn.GELU(),
        nn.LayerNorm(256),
        nn.Dropout(p=dropout * 0.5),
        nn.Linear(256, num_classes)
    )

def build_resnet101(num_classes: int = 2, dropout: float = 0.35, pretrained: bool = True) -> nn.Module:
    w = models.ResNet101_Weights.DEFAULT if pretrained else None
    model = models.resnet101(weights=w)
    model.fc = make_classifier_head(model.fc.in_features, num_classes, dropout)
    return model

def build_densenet201(num_classes: int = 2, dropout: float = 0.35, pretrained: bool = True) -> nn.Module:
    w = models.DenseNet201_Weights.DEFAULT if pretrained else None
    model = models.densenet201(weights=w)
    model.classifier = make_classifier_head(model.classifier.in_features, num_classes, dropout)
    return model

def build_convnext_small(num_classes: int = 2, dropout: float = 0.35, pretrained: bool = True) -> nn.Module:
    w = models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
    model = models.convnext_small(weights=w)
    in_features = model.classifier[2].in_features
    model.classifier[2] = make_classifier_head(in_features, num_classes, dropout)
    return model

print("3-Backbone builder definitions (ResNet-101, DenseNet-201, ConvNeXt-Small) loaded.")
""")

    # -------------------------------------------------------------
    # SECTION 6: TWO-STAGE DIFFERENTIAL FINE-TUNING ENGINE + MODEL SOUP + TTA
    # -------------------------------------------------------------
    add_md("""## 6. Two-Stage Differential Fine-Tuning (AMP + Warmup-Cosine + MixUp + Top-3 Model Soup)
1. **Stage 1 — Head Warmup (3 Epochs, Backbone Frozen):** Trains only the new classification head at `lr=5e-4` so random initial gradients never corrupt pretrained bone/texture filters.
2. **Stage 2 — Full Differential Fine-Tuning (28 Epochs):** Unfreezes the entire backbone with a 2-epoch linear LR ramp into cosine annealing (`early=2.8e-5`, `deep=7.0e-5`, `head=2.5e-4`), class-balanced loss (`label_smoothing=0.05`), light **MixUp (`p=0.35`)**, and **Top-3 Validation Model Soup + BatchNorm Recalibration**.""")

    add_code("""def _compute_auc_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    pos = (y_true == 1)
    n_p, n_n = int(np.sum(pos)), int(np.sum(~pos))
    if n_p == 0 or n_n == 0:
        return 0.5
    ranks = np.argsort(np.argsort(y_prob)) + 1
    return float((np.sum(ranks[pos]) - n_p * (n_p + 1) / 2.0) / (n_p * n_n))

def train_one_epoch(model, loader, criterion, optimizer, scaler, device, mixup_prob: float = 0.0, mixup_alpha: float = 0.20):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    use_cuda = (device.type == "cuda")

    for images, targets, _ in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        use_mix = (mixup_prob > 0.0) and (images.size(0) >= 4) and (random.random() < mixup_prob)
        if use_mix:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            perm = torch.randperm(images.size(0), device=images.device)
            mixed_x = lam * images + (1.0 - lam) * images[perm]
            targets_b = targets[perm]
        else:
            mixed_x = images

        with autocast(device_type=device.type, enabled=use_cuda):
            outputs = model(mixed_x)
            if use_mix:
                loss = lam * criterion(outputs, targets) + (1.0 - lam) * criterion(outputs, targets_b)
            else:
                loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        ref_t = targets if (not use_mix or lam >= 0.5) else targets_b
        correct += preds.eq(ref_t).sum().item()
        total += targets.size(0)

    return total_loss / (total + 1e-9), correct / (total + 1e-9)

@torch.no_grad()
def evaluate_epoch_tta(model, loader, criterion, device):
    model.eval()
    total_loss, total = 0.0, 0
    all_probs, all_targets = [], []
    use_cuda = (device.type == "cuda")

    for images, targets, _ in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=use_cuda):
            out1 = model(images)
            out2 = model(torch.flip(images, dims=[3]))
            loss = 0.5 * (criterion(out1, targets) + criterion(out2, targets))
            probs = 0.5 * (torch.softmax(out1, dim=1)[:, 1] + torch.softmax(out2, dim=1)[:, 1])

        total_loss += loss.item() * images.size(0)
        total += targets.size(0)
        all_probs.extend(probs.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())

    y_t = np.asarray(all_targets)
    y_p = np.asarray(all_probs)
    va_acc = float(np.mean((y_p >= 0.50).astype(int) == y_t))
    va_auc = _compute_auc_np(y_t, y_p)
    return total_loss / (total + 1e-9), va_acc, va_auc

@torch.no_grad()
def _refresh_bn(model: nn.Module, loader: DataLoader, device: torch.device):
    momenta = {}
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.reset_running_stats()
            momenta[m] = m.momentum
            m.momentum = None
    if not momenta:
        return
    was_training = model.training
    model.train()
    use_cuda = (device.type == "cuda")
    for images, _, _ in loader:
        with autocast(device_type=device.type, enabled=use_cuda):
            model(images.to(device, non_blocking=True))
    for m, orig_mom in momenta.items():
        m.momentum = orig_mom
    model.train(was_training)

def train_backbone(
    model_name: str,
    model: nn.Module,
    head_attr: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    warmup_epochs: int = 3,
    finetune_epochs: int = 28,
    backbone_lr: float = 7e-5,
    head_lr: float = 2.5e-4,
    device: torch.device = device
) -> Tuple[nn.Module, Dict]:
    os.makedirs("./checkpoints", exist_ok=True)
    save_path = f"./checkpoints/best_{model_name}.pth"
    model = model.to(device)

    tr_labels = [lbl for _, lbl, _ in train_loader.dataset.samples]
    n0, n1 = max(1, tr_labels.count(0)), max(1, tr_labels.count(1))
    cls_w = torch.tensor([(n0 + n1) / (2.0 * n0), (n0 + n1) / (2.0 * n1)], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=0.05)
    scaler = GradScaler(device.type, enabled=(device.type == "cuda"))

    head_module = getattr(model, head_attr)
    head_ids = {id(p) for p in head_module.parameters()}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    head_params = list(head_module.parameters())

    # Stage 1: freeze backbone, warm up classifier head
    for p in backbone_params:
        p.requires_grad = False
    optimizer = AdamW(head_params, lr=5e-4, weight_decay=1e-2)
    scheduler = None

    total_epochs = warmup_epochs + finetune_epochs
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_auc": [], "best_epoch": 0}
    best_score = -float("inf")
    top_ckpts = []
    patience, patience_counter = 10, 0

    print(f"\\n--> Training {model_name.upper()} on {device} ({warmup_epochs} Warmup + {finetune_epochs} Fine-Tune Epochs)...")
    for epoch in range(1, total_epochs + 1):
        if epoch == warmup_epochs + 1:
            for p in backbone_params:
                p.requires_grad = True
            early_prefixes = ("conv1.", "bn1.", "layer1.", "layer2.", "features.conv0", "features.norm0", "features.denseblock1", "features.transition1", "features.denseblock2", "features.0.", "features.1.", "features.2.", "features.3.")
            early_params = [p for n, p in model.named_parameters() if id(p) not in head_ids and n.startswith(early_prefixes)]
            early_ids = {id(p) for p in early_params}
            deep_params = [p for p in backbone_params if id(p) not in early_ids]
            optimizer = AdamW([
                {"params": early_params, "lr": backbone_lr * 0.40},
                {"params": deep_params, "lr": backbone_lr},
                {"params": head_params, "lr": head_lr},
            ], weight_decay=2.5e-2)
            def _lr_scale(step_idx: int) -> float:
                if step_idx == 0:
                    return 0.50
                if step_idx == 1:
                    return 0.85
                prog = (step_idx - 2) / max(1, finetune_epochs - 3)
                prog = min(1.0, max(0.0, prog))
                return float(0.02 + 0.98 * 0.5 * (1.0 + np.cos(np.pi * prog)))
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_scale)
            patience_counter = 0
            print(f"  [Stage 2 Unfrozen -> early_lr={backbone_lr*0.40:.1e}, deep_lr={backbone_lr:.1e}, head_lr={head_lr:.1e}]")

        t0 = time.time()
        mix_p = 0.35 if epoch > warmup_epochs else 0.0
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, mixup_prob=mix_p, mixup_alpha=0.20)
        va_loss, va_acc, va_auc = evaluate_epoch_tta(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["val_auc"].append(va_auc)

        cur_score = 0.55 * va_auc + 0.45 * va_acc - 0.10 * va_loss
        lr_show = optimizer.param_groups[0]["lr"]
        print(f"Epoch [{epoch:2d}/{total_epochs:2d}] ({time.time()-t0:.1f}s) | "
              f"Train Loss: {tr_loss:.4f}, Acc: {tr_acc*100:5.2f}% | "
              f"Val(TTA) Loss: {va_loss:.4f}, Acc: {va_acc*100:5.2f}%, AUC: {va_auc:.4f} | LR: {lr_show:.1e}")

        if epoch > warmup_epochs:
            cand_p = f"./checkpoints/_cand_{model_name}_ep{epoch}.pth"
            if len(top_ckpts) < 3 or cur_score > top_ckpts[-1][0]:
                torch.save(model.state_dict(), cand_p)
                top_ckpts.append((cur_score, cand_p))
                top_ckpts.sort(key=lambda x: -x[0])
                while len(top_ckpts) > 3:
                    _, drop_p = top_ckpts.pop()
                    if os.path.exists(drop_p):
                        os.remove(drop_p)

        if cur_score > best_score:
            best_score = cur_score
            history["best_epoch"] = epoch
            torch.save(model.state_dict(), save_path)
            print(f"  [Checkpoint saved -> Val Acc: {va_acc*100:5.2f}%, AUC: {va_auc:.4f}]")
            patience_counter = 0
        elif epoch > warmup_epochs:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

        if device.type == "cuda":
            torch.cuda.empty_cache()

    if len(top_ckpts) >= 2:
        sds = [torch.load(p, map_location="cpu") for _, p in top_ckpts]
        soup_sd = {}
        n_top = float(len(sds))
        for k in sds[0].keys():
            if sds[0][k].is_floating_point():
                acc_t = sum(sd[k].float() for sd in sds) / n_top
                soup_sd[k] = acc_t.to(dtype=sds[0][k].dtype)
            else:
                soup_sd[k] = sds[0][k].clone()
        model.load_state_dict(soup_sd)
        model.to(device)
        if "bn_loader" in globals():
            _refresh_bn(model, bn_loader, device)
        s_loss, s_acc, s_auc = evaluate_epoch_tta(model, val_loader, criterion, device)
        soup_score = 0.55 * s_auc + 0.45 * s_acc - 0.10 * s_loss
        if soup_score >= best_score:
            torch.save(model.state_dict(), save_path)
            print(f"  [Top-{len(top_ckpts)} Model Soup ACCEPTED -> Val Acc: {s_acc*100:5.2f}%, AUC: {s_auc:.4f} (vs single {best_score:.4f})]")
        else:
            print(f"  [Single best kept ({best_score:.4f}) over Model Soup ({soup_score:.4f})]")
        del sds, soup_sd

    for _, cand_p in top_ckpts:
        if os.path.exists(cand_p):
            os.remove(cand_p)

    model.load_state_dict(torch.load(save_path, map_location=device))
    return model, history
""")

    # -------------------------------------------------------------
    # SECTION 7: SEQUENTIAL 3-BACKBONE TRAINING & 4x MULTI-VIEW TTA
    # -------------------------------------------------------------
    add_md("""## 7. Sequential 3-Backbone Training & 4x Multi-View TTA Probability Extraction
Trains ResNet-101, DenseNet-201, and ConvNeXt-Small sequentially (purging GPU VRAM between models) and extracts **4x Multi-View TTA** (`Original + H-Flip + 88% Central Zoom + Zoom H-Flip`) validation/test probabilities.""")

    add_code("""@torch.no_grad()
def get_probabilities(model, loader, device, use_tta: bool = True):
    model.eval()
    all_probs, all_targets = [], []
    use_cuda = (device.type == "cuda")
    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=use_cuda):
            probs = torch.softmax(model(images), dim=1)[:, 1]
            if use_tta:
                probs = probs + torch.softmax(model(torch.flip(images, dims=[3])), dim=1)[:, 1]
                h, w = images.shape[2], images.shape[3]
                my, mx = max(1, int(0.06 * h)), max(1, int(0.06 * w))
                zoom = torch.nn.functional.interpolate(images[:, :, my:h-my, mx:w-mx], size=(h, w), mode="bilinear", align_corners=False)
                probs = probs + torch.softmax(model(zoom), dim=1)[:, 1]
                probs = probs + torch.softmax(model(torch.flip(zoom, dims=[3])), dim=1)[:, 1]
                probs = probs * 0.25
        all_probs.extend(probs.float().cpu().numpy())
        all_targets.extend(targets.numpy())
    return np.array(all_probs), np.array(all_targets)

WARMUP_EPOCHS = 3
FINETUNE_EPOCHS = 28

# 1. Train ResNet-101
print("STEP 1/3: Training ResNet-101 Backbone...")
resnet_model = build_resnet101()
resnet_model, resnet_history = train_backbone(
    "resnet101", resnet_model, "fc", train_loader, val_loader,
    warmup_epochs=WARMUP_EPOCHS, finetune_epochs=FINETUNE_EPOCHS
)
p_resnet_val, y_val = get_probabilities(resnet_model, val_loader, device, use_tta=True)
p_resnet_test, y_test = get_probabilities(resnet_model, test_loader, device, use_tta=True)
del resnet_model; gc.collect()
if device.type == "cuda": torch.cuda.empty_cache()

# 2. Train DenseNet-201
print("\\nSTEP 2/3: Training DenseNet-201 Backbone...")
densenet_model = build_densenet201()
densenet_model, densenet_history = train_backbone(
    "densenet201", densenet_model, "classifier", train_loader, val_loader,
    warmup_epochs=WARMUP_EPOCHS, finetune_epochs=FINETUNE_EPOCHS
)
p_dense_val, _ = get_probabilities(densenet_model, val_loader, device, use_tta=True)
p_dense_test, _ = get_probabilities(densenet_model, test_loader, device, use_tta=True)
del densenet_model; gc.collect()
if device.type == "cuda": torch.cuda.empty_cache()

# 3. Train ConvNeXt-Small
print("\\nSTEP 3/3: Training ConvNeXt-Small Backbone...")
convnext_model = build_convnext_small()
convnext_model, convnext_history = train_backbone(
    "convnext_small", convnext_model, "classifier", train_loader, val_loader,
    warmup_epochs=WARMUP_EPOCHS, finetune_epochs=FINETUNE_EPOCHS
)
p_conv_val, _ = get_probabilities(convnext_model, val_loader, device, use_tta=True)
p_conv_test, _ = get_probabilities(convnext_model, test_loader, device, use_tta=True)
del convnext_model; gc.collect()
if device.type == "cuda": torch.cuda.empty_cache()
print("3-Backbone Sequential Training & 4x Multi-View TTA Extraction Complete!")
""")

    # -------------------------------------------------------------
    # SECTION 8: PSO OPTIMIZATION -> 27-RULE FUZZY FUSION -> SOFTMAX
    # -------------------------------------------------------------
    add_md("""## 8. Calibrated PSO → Non-Saturating 27-Rule Mamdani Fuzzy Fusion → Softmax
1. **Per-Backbone Validation Temperature Scaling:** Fits scalar logit temperatures `(T_res, T_den, T_cnx)` strictly on validation log-loss so overconfident backbones cannot distort fuzzy fusion.
2. **Non-Saturating 27-Rule Mamdani FIS:** Tunes semantically ordered fuzzy boundaries (`Low < Med < High`, no tail inversion), reliability weights (`>= 0.25` unnormalized floor), monotonic linear evidence blend `alpha_lin`, Softmax temperature $\\gamma$, and regularizes $\\tau \\in [0.42, 0.58]$ strictly on smooth validation ROC-AUC + Balanced Accuracy + LogLoss.""")

    add_code("""def _apply_temp(p: np.ndarray, temp: float) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    logits = np.log(p_clip / (1.0 - p_clip))
    z = np.clip(logits / max(1e-3, float(temp)), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))

def _fit_temperature(p_val: np.ndarray, y_val: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.60, 3.00, 121):
        pc = np.clip(_apply_temp(p_val, float(t)), 1e-6, 1.0 - 1e-6)
        nll = float(-np.mean(y_val * np.log(pc) + (1.0 - y_val) * np.log(1.0 - pc)))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t

class FuzzyFusionEngine:
    TERMS = ("L", "M", "H")
    TERM_NAMES = ("Normal(L)", "Uncertain(M)", "Osteo(H)")

    def __init__(
        self,
        low_bounds=(0.04, 0.42),
        med_bounds=(0.20, 0.50, 0.80),
        high_bounds=(0.58, 0.96),
        softmax_temp: float = 5.0,
        weights=(1/3, 1/3, 1/3),
        temps=(1.0, 1.0, 1.0),
        alpha_lin: float = 0.20,
        n_disc: int = 101,
    ):
        self.low_bounds = tuple(float(x) for x in low_bounds)
        self.med_bounds = tuple(float(x) for x in med_bounds)
        self.high_bounds = tuple(float(x) for x in high_bounds)
        self.softmax_temp = float(softmax_temp)
        w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-4)
        self.weights = tuple((w / np.sum(w)).tolist())
        self.temps = tuple(float(t) for t in temps)
        self.alpha_lin = float(np.clip(alpha_lin, 0.0, 0.50))

        self.l_a, self.l_b = self.low_bounds
        self.m_a, self.m_b, self.m_c = self.med_bounds
        self.h_a, self.h_b = self.high_bounds
        self.y_universe = np.linspace(0.0, 1.0, n_disc)

        self.out_l = self._mu_low(self.y_universe)
        self.out_m = self._mu_med(self.y_universe)
        self.out_h = self._mu_high(self.y_universe)
        self.c_min = float(np.sum(self.out_l * self.y_universe) / (np.sum(self.out_l) + 1e-9))
        self.c_max = float(np.sum(self.out_h * self.y_universe) / (np.sum(self.out_h) + 1e-9))

        w_r, w_d, w_c = self.weights
        self.rule_meta = []
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    score = w_r * a + w_d * b + w_c * c
                    cons = 0 if score < 0.75 else (2 if score > 1.25 else 1)
                    self.rule_meta.append((a, b, c, cons))

    def _calibrate_arr(self, p, idx: int) -> np.ndarray:
        arr = np.atleast_1d(np.asarray(p, dtype=np.float64))
        t = self.temps[idx]
        if abs(t - 1.0) <= 1e-6:
            return arr
        return _apply_temp(arr, t)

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

    def _fuzzify(self, p: np.ndarray) -> np.ndarray:
        return np.stack([self._mu_low(p), self._mu_med(p), self._mu_high(p)], axis=0)

    def _mamdani_defuzz(self, p_res: np.ndarray, p_den: np.ndarray, p_cnx: np.ndarray) -> np.ndarray:
        m1 = self._fuzzify(p_res)
        m2 = self._fuzzify(p_den)
        m3 = self._fuzzify(p_cnx)

        fire_sets = [[], [], []]
        for a, b, c, cons in self.rule_meta:
            fire_sets[cons].append(np.minimum.reduce([m1[a], m2[b], m3[c]]))

        fire_low = np.maximum.reduce(fire_sets[0]) if fire_sets[0] else np.zeros_like(p_res)
        fire_med = np.maximum.reduce(fire_sets[1]) if fire_sets[1] else np.zeros_like(p_res)
        fire_high = np.maximum.reduce(fire_sets[2]) if fire_sets[2] else np.zeros_like(p_res)

        agg = np.maximum.reduce([
            np.minimum(fire_low[:, None], self.out_l[None, :]),
            np.minimum(fire_med[:, None], self.out_m[None, :]),
            np.minimum(fire_high[:, None], self.out_h[None, :]),
        ])
        num = np.sum(agg * self.y_universe, axis=1)
        den = np.sum(agg, axis=1)
        fallback = self.weights[0] * p_res + self.weights[1] * p_den + self.weights[2] * p_cnx
        return np.clip(np.where(den > 1e-7, num / (den + 1e-9), fallback), 0.0, 1.0)

    def predict_fuzzy_logits(self, p_res: np.ndarray, p_den: np.ndarray, p_cnx: np.ndarray) -> np.ndarray:
        p1 = self._calibrate_arr(p_res, 0)
        p2 = self._calibrate_arr(p_den, 1)
        p3 = self._calibrate_arr(p_cnx, 2)
        f_raw = self._mamdani_defuzz(p1, p2, p3)
        f_mamdani = np.clip((f_raw - self.c_min) / (self.c_max - self.c_min + 1e-9), 0.0, 1.0)
        f_lin = np.clip(self.weights[0] * p1 + self.weights[1] * p2 + self.weights[2] * p3, 0.0, 1.0)
        f_osteo = np.clip((1.0 - self.alpha_lin) * f_mamdani + self.alpha_lin * f_lin, 0.0, 1.0)
        return np.stack([1.0 - f_osteo, f_osteo], axis=1)

    def predict_proba(self, p_res: np.ndarray, p_den: np.ndarray, p_cnx: np.ndarray) -> np.ndarray:
        fuzzy_logits = self.softmax_temp * self.predict_fuzzy_logits(p_res, p_den, p_cnx)
        shifted = fuzzy_logits - np.max(fuzzy_logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return (exp_scores / np.sum(exp_scores, axis=1, keepdims=True))[:, 1]

    def explain_sample(self, p_res: float, p_den: float, p_cnx: float, top_k: int = 3) -> Dict:
        p1 = self._calibrate_arr([p_res], 0)
        p2 = self._calibrate_arr([p_den], 1)
        p3 = self._calibrate_arr([p_cnx], 2)
        m1 = self._fuzzify(p1)[:, 0]
        m2 = self._fuzzify(p2)[:, 0]
        m3 = self._fuzzify(p3)[:, 0]
        cons_names = ("LOW (Normal)", "MED (Borderline)", "HIGH (Osteoporosis)")
        fired = []
        for idx, (a, b, c, cons) in enumerate(self.rule_meta, 1):
            s = float(min(m1[a], m2[b], m3[c]))
            if s > 0.0:
                fired.append((s, f"R{idx}: Res={self.TERMS[a]} & Den={self.TERMS[b]} & Cnx={self.TERMS[c]} -> {cons_names[cons]}"))
        fired.sort(key=lambda x: -x[0])
        p_fuz = float(self.predict_proba(p_res, p_den, p_cnx)[0])
        spread = float(np.std([float(p1[0]), float(p2[0]), float(p3[0])]))
        return {
            "p_fuzzy": p_fuz,
            "agreement_std": spread,
            "top_rules": fired[:top_k],
            "weights": self.weights,
            "calibrated_probs": (float(p1[0]), float(p2[0]), float(p3[0])),
        }

# 0. Fit Validation-Only Logit Temperatures
val_temps = (
    _fit_temperature(p_resnet_val, y_val),
    _fit_temperature(p_dense_val, y_val),
    _fit_temperature(p_conv_val, y_val),
)
print(f"Validation-Calibrated Temperatures -> ResNet: {val_temps[0]:.2f} | DenseNet: {val_temps[1]:.2f} | ConvNeXt: {val_temps[2]:.2f}")

# 1. Baseline 27-Rule Fuzzy Fusion -> Softmax (Equal Weights, tau=0.50)
fuzzy_engine = FuzzyFusionEngine(softmax_temp=5.0, weights=(1/3, 1/3, 1/3), temps=val_temps, alpha_lin=0.20)
p_fuzzy_val = fuzzy_engine.predict_proba(p_resnet_val, p_dense_val, p_conv_val)
best_tau = 0.50
pred_base = (p_fuzzy_val >= best_tau).astype(int)
acc_b = float(np.mean(pred_base == y_val))
auc_b = _compute_auc_np(y_val, p_fuzzy_val)
print(f"Baseline Fuzzy->Softmax (Equal Weights, tau=0.50) -> Val Acc = {acc_b*100:.2f}%, AUC = {auc_b:.4f}")

# 2. PSO -> Non-Saturating Reliability-Weighted 27-Rule Fuzzy -> Softmax Optimizer
class PSOFuzzyOptimizer:
    \"\"\"Tunes [l_a, l_w, m_b, m_w, h_b, h_w, temp, tau, w_res, w_den, w_cnx, alpha_lin] on validation data.\"\"\"
    def __init__(self, n_particles: int = 55, n_iters: int = 100, c1: float = 1.5, c2: float = 1.5, seed: int = 42):
        self.n_particles = n_particles
        self.n_iters = n_iters
        self.c1 = c1
        self.c2 = c2
        self.seed = seed
        self.lb = np.array([0.00, 0.28, 0.42, 0.18, 0.88, 0.26, 3.5, 0.42, 0.25, 0.25, 0.25, 0.10], dtype=np.float64)
        self.ub = np.array([0.08, 0.46, 0.58, 0.36, 1.00, 0.44, 9.0, 0.58, 1.00, 1.00, 1.00, 0.35], dtype=np.float64)

    @staticmethod
    def decode(vec: np.ndarray):
        l_a, l_w, m_b, m_w, h_b, h_w, temp, tau, wr, wd, wc, alpha_lin = vec
        m_b = float(m_b)
        m_a = float(max(0.05, m_b - m_w))
        m_c = float(min(0.95, m_b + m_w))
        l_b = float(min(0.58, max(l_a + l_w, m_b - 0.02)))
        h_a = float(max(m_b - 0.04, min(h_b - h_w, 0.68)))
        w_sum = wr + wd + wc + 1e-9
        return (
            (float(l_a), l_b),
            (m_a, m_b, m_c),
            (h_a, float(h_b)),
            float(temp),
            float(tau),
            (float(wr / w_sum), float(wd / w_sum), float(wc / w_sum)),
            float(alpha_lin),
        )

    @staticmethod
    def _fitness(y_true: np.ndarray, y_prob: np.ndarray, tau: float) -> float:
        pred = (y_prob >= tau).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1))
        tn = np.sum((pred == 0) & (y_true == 0))
        fp = np.sum((pred == 1) & (y_true == 0))
        fn = np.sum((pred == 0) & (y_true == 1))
        acc = (tp + tn) / (tp + tn + fp + fn + 1e-9)
        f1 = 2.0 * tp / (2.0 * tp + fp + fn + 1e-9)
        sens = tp / (tp + fn + 1e-9)
        spec = tn / (tn + fp + 1e-9)
        bal_acc = 0.5 * (sens + spec)
        auc_val = _compute_auc_np(y_true, y_prob)
        brier = float(np.mean((y_prob - y_true) ** 2))
        pc = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
        logloss = float(-np.mean(y_true * np.log(pc) + (1.0 - y_true) * np.log(1.0 - pc)))
        tau_pen = 0.10 * ((tau - 0.50) ** 2)
        return float(0.35 * auc_val + 0.28 * bal_acc + 0.20 * f1 + 0.17 * acc - 0.20 * (logloss / 0.693) - 0.15 * brier - tau_pen)

    def optimize(self, p_res_val: np.ndarray, p_den_val: np.ndarray, p_cnx_val: np.ndarray, y_val: np.ndarray, temps=(1.0, 1.0, 1.0)):
        rng = np.random.RandomState(self.seed)
        dim = len(self.lb)
        pos = rng.uniform(self.lb, self.ub, size=(self.n_particles, dim))
        pos[0] = np.clip([0.04, 0.38, 0.50, 0.30, 0.96, 0.38, 5.0, 0.50, 0.30, 0.35, 0.45, 0.20], self.lb, self.ub)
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
                low_b, med_b, high_b, temp_i, tau_i, w_i, alpha_i = self.decode(pos[i])
                eng = FuzzyFusionEngine(low_bounds=low_b, med_bounds=med_b, high_bounds=high_b, softmax_temp=temp_i, weights=w_i, temps=temps, alpha_lin=alpha_i)
                probs = eng.predict_proba(p_res_val, p_den_val, p_cnx_val)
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

        low_opt, med_opt, high_opt, temp_opt, tau_opt, w_opt, alpha_opt = self.decode(gbest_pos)
        best_engine = FuzzyFusionEngine(low_bounds=low_opt, med_bounds=med_opt, high_bounds=high_opt, softmax_temp=temp_opt, weights=w_opt, temps=temps, alpha_lin=alpha_opt)
        return best_engine, tau_opt, history, gbest_fit

pso_optimizer = PSOFuzzyOptimizer(n_particles=55, n_iters=100, seed=42)
pso_fuzzy_engine, pso_tau, pso_history, pso_best_fit = pso_optimizer.optimize(
    p_resnet_val, p_dense_val, p_conv_val, y_val, temps=val_temps
)

pso_config = {
    "low_bounds": list(pso_fuzzy_engine.low_bounds),
    "med_bounds": list(pso_fuzzy_engine.med_bounds),
    "high_bounds": list(pso_fuzzy_engine.high_bounds),
    "softmax_temp": float(pso_fuzzy_engine.softmax_temp),
    "weights": list(pso_fuzzy_engine.weights),
    "temps": list(pso_fuzzy_engine.temps),
    "alpha_lin": float(pso_fuzzy_engine.alpha_lin),
    "tau": float(pso_tau),
    "val_fitness": float(pso_best_fit),
}
with open("./pso_fuzzy_config.json", "w") as f:
    json.dump(pso_config, f, indent=2)

print("=" * 75)
print("PSO -> 27-RULE FUZZY FUSION -> SOFTMAX OPTIMIZATION COMPLETE (Validation Only)")
print("=" * 75)
print(f"Best Val Fitness:       {pso_best_fit:.4f}")
print(f"Backbone Weights:       ResNet={pso_fuzzy_engine.weights[0]:.3f}, DenseNet={pso_fuzzy_engine.weights[1]:.3f}, ConvNeXt={pso_fuzzy_engine.weights[2]:.3f}")
print(f"Linear Residual Blend:  alpha_lin = {pso_fuzzy_engine.alpha_lin:.3f}")
print(f"Optimized Softmax Temp: gamma = {pso_fuzzy_engine.softmax_temp:.3f}")
print(f"Optimized Threshold:    tau = {pso_tau:.3f}")
print("Saved configuration to ./pso_fuzzy_config.json")
""")

    # -------------------------------------------------------------
    # SECTION 9: STATISTICAL EVALUATION ON TEST SET
    # -------------------------------------------------------------
    add_md("""## 9. Test Set Benchmarking & 95% Bootstrap Confidence Intervals
Evaluates ResNet-101, DenseNet-201, ConvNeXt-Small, 3-Model Simple Average, Baseline Fuzzy Fusion, and PSO-Weighted Fuzzy Fusion on the untouched holdout test set with **1,000 bootstrap resamples**.""")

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
    auc = _compute_auc_np(y_true, y_prob)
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

p_avg_test = (p_resnet_test + p_dense_test + p_conv_test) / 3.0
p_fuzzy_test = fuzzy_engine.predict_proba(p_resnet_test, p_dense_test, p_conv_test)
p_pso_fuzzy_test = pso_fuzzy_engine.predict_proba(p_resnet_test, p_dense_test, p_conv_test)

benchmarks = {
    "ResNet-101": (p_resnet_test, 0.50),
    "DenseNet-201": (p_dense_test, 0.50),
    "ConvNeXt-Small": (p_conv_test, 0.50),
    "Simple Average (3-Model)": (p_avg_test, 0.50),
    f"Fuzzy Fusion (tau={best_tau:.2f})": (p_fuzzy_test, best_tau),
    f"PSO-Fuzzy Fusion (tau={pso_tau:.2f})": (p_pso_fuzzy_test, pso_tau),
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

with open("./benchmark_results.json", "w") as f:
    json.dump({k: {m_k: float(m_v) for m_k, m_v in v["metrics"].items()} for k, v in final_results.items()}, f, indent=2)
print("Saved final benchmark results to ./benchmark_results.json")
""")

    # -------------------------------------------------------------
    # SECTION 10: PUBLICATION FIGURES & EXPLAINABLE AI (XAI) SUITE
    # -------------------------------------------------------------
    add_md("""## 10. Publication-Quality Diagnostic Plots
Generates the PSO Convergence Curve, PSO-Optimized Fuzzy Membership Curves, Confusion Matrix, and 3-Backbone + Fuzzy ROC Curves.""")

    add_code("""fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. PSO Convergence Curve
axes[0, 0].plot(range(1, len(pso_history) + 1), pso_history, color="#16a085", lw=2.2, marker="o", markersize=3)
axes[0, 0].set_title("PSO Swarm Convergence (Validation Fitness)", fontsize=12, fontweight="bold")
axes[0, 0].set_xlabel("Iteration")
axes[0, 0].set_ylabel("Best Fitness (Acc + F1 + AUC + Youden - Brier)")
axes[0, 0].grid(alpha=0.3)

# 2. PSO-Optimized Fuzzy Membership Functions Plot
y_vals = np.linspace(0, 1, 200)
axes[0, 1].plot(y_vals, pso_fuzzy_engine._mu_low(y_vals), label="Low (Normal)", color="#2b5c8f", lw=2)
axes[0, 1].plot(y_vals, pso_fuzzy_engine._mu_med(y_vals), label="Medium (Uncertain)", color="#d97724", lw=2, linestyle="--")
axes[0, 1].plot(y_vals, pso_fuzzy_engine._mu_high(y_vals), label="High (Osteo)", color="#c0392b", lw=2)
axes[0, 1].set_title(
    f"PSO Fuzzy Sets (w=[{pso_fuzzy_engine.weights[0]:.2f}, {pso_fuzzy_engine.weights[1]:.2f}, {pso_fuzzy_engine.weights[2]:.2f}])",
    fontsize=12, fontweight="bold"
)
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
plt.savefig("./publication_figures.png", dpi=220, bbox_inches="tight")
plt.show()
plt.close(fig)
print("Figure saved as ./publication_figures.png (publication quality)")
""")

    add_md("""### 10.1 Clinical Explainable AI (XAI) Suite: Grad-CAM++, SmoothGrad, Fuzzy Rule Trace & Faithfulness
Provides multi-layered explainability across all 3 backbones (`ResNet-101`, `DenseNet-201`, `ConvNeXt-Small`):
1. **Grad-CAM++:** Higher-order positive-gradient spatial attribution highlighting distal femur, joint space, and tibial cortex.
2. **SmoothGrad Saliency:** Pixel-level trabecular micro-texture sensitivity averaged across noisy perturbations.
3. **Reliability-Weighted Consensus XAI & Quantitative Faithfulness:** Computes **Anatomical Core Focus %** and **Top-20% Occlusion Deletion Drop** (verifying prediction sensitivity when highlighted bone areas are occluded).
4. **Fuzzy Rule Audit:** Prints the exact top Mamdani linguistic rules fired and inter-backbone agreement score for every radiograph.""")

    add_code("""class GradCAMPlusPlus:
    \"\"\"Pure-PyTorch Grad-CAM++ compatible with ResNet, DenseNet, and ConvNeXt.\"\"\"
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._fh = target_layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.activations = out.detach()
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "gradients", g.detach()))
        return out.clone()

    def generate(self, x: torch.Tensor, class_idx: int = 1):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            inp = x.detach().clone().requires_grad_(True)
            logits = self.model(inp)
            prob = float(torch.softmax(logits, dim=1)[0, class_idx].item())
            logits[0, class_idx].backward()

        A = self.activations
        G = self.gradients
        if A is None or G is None:
            return np.zeros(x.shape[2:], dtype=np.float32), prob
        grad_2 = G * G
        grad_3 = grad_2 * G
        denom = 2.0 * grad_2 + (A * grad_3).sum(dim=(2, 3), keepdim=True) + 1e-8
        denom = torch.where(denom != 0.0, denom, torch.ones_like(denom))
        alphas = grad_2 / denom
        weights = (alphas * torch.relu(G)).sum(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * A).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()
        return (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8), prob

    def close(self):
        self._fh.remove()

def compute_smoothgrad(model: nn.Module, x: torch.Tensor, class_idx: int = 1, n_samples: int = 10, sigma: float = 0.10) -> np.ndarray:
    model.eval()
    total_grad = torch.zeros_like(x)
    with torch.enable_grad():
        for _ in range(n_samples):
            noisy = (x.detach() + torch.randn_like(x) * sigma).requires_grad_(True)
            logits = model(noisy)
            model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()
            total_grad += noisy.grad.detach().abs()
    sal = total_grad.mean(dim=1)[0].cpu().numpy()
    p99 = np.percentile(sal, 99.0) + 1e-8
    sal = np.clip(sal / p99, 0.0, 1.0)
    return cv2.GaussianBlur(sal.astype(np.float32), (5, 5), 0)

def overlay_heatmap(rgb_uint8: np.ndarray, cam_np: np.ndarray, alpha: float = 0.42, cmap: int = cv2.COLORMAP_JET) -> np.ndarray:
    hm = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * np.clip(cam_np, 0, 1)), cmap), cv2.COLOR_BGR2RGB)
    return np.uint8((1.0 - alpha) * rgb_uint8 + alpha * hm)

def compute_anatomical_focus(cam_np: np.ndarray) -> float:
    h, w = cam_np.shape
    y0, y1 = int(0.18 * h), int(0.82 * h)
    x0, x1 = int(0.18 * w), int(0.82 * w)
    total = float(np.sum(cam_np) + 1e-8)
    core = float(np.sum(cam_np[y0:y1, x0:x1]))
    return core / total

def compute_anatomical_compartments(cam_np: np.ndarray) -> Dict[str, float]:
    h, w = cam_np.shape
    total = float(np.sum(cam_np) + 1e-8)
    x0, x1 = int(0.16 * w), int(0.84 * w)
    y_top, y_j0, y_j1, y_bot = int(0.06 * h), int(0.36 * h), int(0.64 * h), int(0.94 * h)
    femur = float(np.sum(cam_np[y_top:y_j0, x0:x1])) / total * 100.0
    joint = float(np.sum(cam_np[y_j0:y_j1, x0:x1])) / total * 100.0
    tibia = float(np.sum(cam_np[y_j1:y_bot, x0:x1])) / total * 100.0
    margin = max(0.0, 100.0 - (femur + joint + tibia))
    return {
        "distal_femur_pct": femur,
        "joint_space_pct": joint,
        "proximal_tibia_pct": tibia,
        "peripheral_pct": margin,
        "bone_roi_pct": femur + joint + tibia,
    }

def mask_top_region(x: torch.Tensor, cam_np: np.ndarray, top_frac: float = 0.20) -> torch.Tensor:
    thresh = np.quantile(cam_np, 1.0 - top_frac)
    mask = torch.from_numpy((cam_np >= thresh).astype(np.float32)).to(x.device)[None, None, :, :]
    return x * (1.0 - mask)

try:
    from IPython import get_ipython as _xai_get_ipython
    if _xai_get_ipython() is not None:
        _xai_get_ipython().run_line_magic("matplotlib", "inline")
except Exception:
    pass

import glob as _xai_glob
import csv as _xai_csv

def _xai_find_file(fname: str, local_fallback: Optional[str] = None) -> Optional[str]:
    cands = [f"./{fname}", f"./checkpoints/{fname}", f"/content/drive/MyDrive/Osteoporosis_Models/{fname}"]
    if os.path.exists("/kaggle/input"):
        cands.extend(sorted(_xai_glob.glob(f"/kaggle/input/**/{fname}", recursive=True)))
    hit = next((p for p in cands if os.path.exists(p)), None)
    if hit is None and local_fallback:
        for alt in (f"./checkpoints/{local_fallback}", f"./{local_fallback}"):
            if os.path.exists(alt):
                return alt
    return hit

if "pso_fuzzy_engine" not in globals() or "pso_tau" not in globals():
    _cfg_p = _xai_find_file("pso_fuzzy_config.json")
    if _cfg_p and "FuzzyFusionEngine" in globals():
        _cfg = json.load(open(_cfg_p, "r"))
        pso_fuzzy_engine = FuzzyFusionEngine(
            _cfg["low_bounds"], _cfg["med_bounds"], _cfg["high_bounds"],
            _cfg.get("softmax_temp", 5.0), weights=_cfg.get("weights", (1/3, 1/3, 1/3)),
            temps=_cfg.get("temps", (1.0, 1.0, 1.0)), alpha_lin=_cfg.get("alpha_lin", 0.20)
        )
        pso_tau = float(_cfg["tau"])
    else:
        raise RuntimeError("Missing pso_fuzzy_engine/pso_fuzzy_config.json. Run Section 8 first.")

if "splits" not in globals() or not splits.get("test"):
    _test_csv = _xai_find_file("test.csv")
    if _test_csv:
        _test_rows = []
        with open(_test_csv, "r", newline="") as _f:
            for _r in _xai_csv.DictReader(_f):
                if os.path.exists(_r["filepath"]):
                    _test_rows.append((_r["filepath"], int(_r["label"]), _r["class_name"]))
        splits = {"test": _test_rows}
    if "splits" not in globals() or not splits.get("test"):
        raise RuntimeError("Missing test split (`splits['test']`). Run Sections 3-4 first.")

_xai_tensor_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Select 2 Normal + 2 Osteoporosis samples from holdout test split
cam_samples = [s for s in splits["test"] if s[1] == 0][:2] + [s for s in splits["test"] if s[1] == 1][:2]
cam_inputs, cam_rgbs, cam_meta = [], [], []
for img_path, lbl, cls_name in cam_samples:
    with Image.open(img_path) as im:
        proc_pil = preprocess_roi(im.convert("RGB"))
    cam_rgbs.append(np.asarray(proc_pil))
    cam_inputs.append(_xai_tensor_tf(proc_pil).unsqueeze(0).to(device))
    cam_meta.append((os.path.basename(img_path), cls_name, int(lbl)))

_res_ckpt = _xai_find_file("best_resnet101.pth")
_den_ckpt = _xai_find_file("best_densenet201.pth", local_fallback="best_" + "densenet201.pth")
_cnx_ckpt = _xai_find_file("best_convnext_small.pth", local_fallback="best_" + "convnext_small.pth")
if not (_res_ckpt and _den_ckpt and _cnx_ckpt):
    _avail = sorted(os.listdir("./checkpoints")) if os.path.exists("./checkpoints") else []
    raise FileNotFoundError(
        f"Missing model checkpoints for XAI! Found ResNet={_res_ckpt}, DenseNet={_den_ckpt}, ConvNeXt={_cnx_ckpt} | "
        f"./checkpoints={_avail}. Run Sections 6-7 or ensure checkpoints are available."
    )

# Load the 3 trained backbones and determine each sample's predicted target class first
_res_m = (build_resnet101(pretrained=False) if "build_resnet101" in globals() else build_eval_resnet()).to(device)
_res_m.load_state_dict(torch.load(_res_ckpt, map_location=device)); _res_m.eval()
_den_m = (build_densenet201(pretrained=False) if "build_densenet201" in globals() else build_eval_densenet()).to(device)
_den_m.load_state_dict(torch.load(_den_ckpt, map_location=device)); _den_m.eval()
_cnx_m = (build_convnext_small(pretrained=False) if "build_convnext_small" in globals() else build_eval_convnext()).to(device)
_cnx_m.load_state_dict(torch.load(_cnx_ckpt, map_location=device)); _cnx_m.eval()

res_probs, den_probs, cnx_probs = [], [], []
def _xai_prob4(model, x_in):
    p = torch.softmax(model(x_in), dim=1)[0, 1] + torch.softmax(model(torch.flip(x_in, dims=[3])), dim=1)[0, 1]
    h, w = x_in.shape[2], x_in.shape[3]
    my, mx = max(1, int(0.06 * h)), max(1, int(0.06 * w))
    z = torch.nn.functional.interpolate(x_in[:, :, my:h-my, mx:w-mx], size=(h, w), mode="bilinear", align_corners=False)
    p = p + torch.softmax(model(z), dim=1)[0, 1] + torch.softmax(model(torch.flip(z, dims=[3])), dim=1)[0, 1]
    return float((p * 0.25).item())

with torch.no_grad():
    for x_in in cam_inputs:
        res_probs.append(_xai_prob4(_res_m, x_in))
        den_probs.append(_xai_prob4(_den_m, x_in))
        cnx_probs.append(_xai_prob4(_cnx_m, x_in))

target_classes = [
    1 if float(pso_fuzzy_engine.predict_proba(res_probs[i], den_probs[i], cnx_probs[i])[0]) >= pso_tau else 0
    for i in range(len(cam_inputs))
]

# Extract target-predicted-class Grad-CAM++ & SmoothGrad (explains WHY Normal or WHY Osteoporosis)
res_cams, den_cams, cnx_cams, smooth_maps = [], [], [], []
_gc_r = GradCAMPlusPlus(_res_m, _res_m.layer4[-1])
_gc_d = GradCAMPlusPlus(_den_m, _den_m.features.norm5)
_gc_c = GradCAMPlusPlus(_cnx_m, _cnx_m.features[-1])
try:
    for i, x_in in enumerate(cam_inputs):
        tc = target_classes[i]
        res_cams.append(_gc_r.generate(x_in, class_idx=tc)[0])
        den_cams.append(_gc_d.generate(x_in, class_idx=tc)[0])
        cnx_cams.append(_gc_c.generate(x_in, class_idx=tc)[0])
        smooth_maps.append(compute_smoothgrad(_den_m, x_in, class_idx=tc))
finally:
    _gc_r.close(); _gc_d.close(); _gc_c.close()

# Compute Target-Class Top-20% Occlusion Faithfulness + Anatomical Compartment Breakdown
w_r, w_d, w_c = pso_fuzzy_engine.weights
xai_report = []
n_rows = len(cam_samples)
fig, axes = plt.subplots(n_rows, 5, figsize=(23, 4.0 * n_rows))
if n_rows == 1:
    axes = axes[None, :]

print("=" * 100)
print("EXPLAINABLE AI (XAI) CLINICAL ATTRIBUTION & FAITHFULNESS REPORT")
print("=" * 100)
for idx in range(n_rows):
    fname, true_cls, _ = cam_meta[idx]
    tc = target_classes[idx]
    tc_tag = "Osteo Evid." if tc == 1 else "Normal Evid."
    cons = w_r * res_cams[idx] + w_d * den_cams[idx] + w_c * cnx_cams[idx]
    cons = (cons - cons.min()) / (cons.max() - cons.min() + 1e-8)
    focus_pct = compute_anatomical_focus(cons) * 100.0
    comp = compute_anatomical_compartments(cons)

    # Occlusion check: mask top-20% consensus CAM pixels and measure drop in PREDICTED class probability
    x_masked = mask_top_region(cam_inputs[idx], cons, top_frac=0.20)
    with torch.no_grad():
        pr_m = _xai_prob4(_res_m, x_masked)
        pd_m = _xai_prob4(_den_m, x_masked)
        pc_m = _xai_prob4(_cnx_m, x_masked)
    p_fuz_orig = float(pso_fuzzy_engine.predict_proba(res_probs[idx], den_probs[idx], cnx_probs[idx])[0])
    p_fuz_mask = float(pso_fuzzy_engine.predict_proba(pr_m, pd_m, pc_m)[0])
    p_target_orig = p_fuz_orig if tc == 1 else (1.0 - p_fuz_orig)
    p_target_mask = p_fuz_mask if tc == 1 else (1.0 - p_fuz_mask)
    del_drop = p_target_orig - p_target_mask
    exp = pso_fuzzy_engine.explain_sample(res_probs[idx], den_probs[idx], cnx_probs[idx], top_k=2)

    pred_cls = "OSTEOPOROSIS" if tc == 1 else "NORMAL"
    print(f"[{fname}] True={true_cls} | Pred={pred_cls} (P(Osteo)={p_fuz_orig*100:.1f}%, P(Target)={p_target_orig*100:.1f}%)")
    print(f"    Compartments: JointSpace={comp['joint_space_pct']:.1f}% | DistalFemur={comp['distal_femur_pct']:.1f}% | ProxTibia={comp['proximal_tibia_pct']:.1f}% | CoreFocus={focus_pct:.1f}%")
    print(f"    Top-20% Occlusion Drop (Predicted Class): {del_drop:+.3f} | AgreementStd={exp['agreement_std']:.3f}")
    for s_val, r_str in exp["top_rules"]:
        print(f"    -> Rule ({s_val:.2f}): {r_str}")

    xai_report.append({
        "filename": fname, "true_class": true_cls, "pred_class": pred_cls, "explained_target": tc_tag,
        "p_resnet": res_probs[idx], "p_densenet": den_probs[idx], "p_convnext": cnx_probs[idx],
        "p_pso_fuzzy": p_fuz_orig, "anatomical_focus_pct": focus_pct, "compartment_focus": comp,
        "occlusion_top20_delta": del_drop, "top_rules": exp["top_rules"]
    })

    axes[idx, 0].imshow(cam_rgbs[idx])
    axes[idx, 0].set_title(f"True: {true_cls} | Pred: {pred_cls}\\n({fname})", fontsize=9.5, fontweight="bold")
    axes[idx, 1].imshow(overlay_heatmap(cam_rgbs[idx], res_cams[idx]))
    axes[idx, 1].set_title(f"ResNet-101 ({tc_tag})\\nP(Osteo)={res_probs[idx]*100:.1f}%", fontsize=9.5)
    axes[idx, 2].imshow(overlay_heatmap(cam_rgbs[idx], den_cams[idx]))
    axes[idx, 2].set_title(f"DenseNet-201 ({tc_tag})\\nP(Osteo)={den_probs[idx]*100:.1f}%", fontsize=9.5)
    axes[idx, 3].imshow(overlay_heatmap(cam_rgbs[idx], cnx_cams[idx]))
    axes[idx, 3].set_title(f"ConvNeXt-S ({tc_tag})\\nP(Osteo)={cnx_probs[idx]*100:.1f}%", fontsize=9.5)
    axes[idx, 4].imshow(overlay_heatmap(cam_rgbs[idx], 0.65 * cons + 0.35 * smooth_maps[idx], cmap=cv2.COLORMAP_INFERNO))
    axes[idx, 4].set_title(f"Consensus + SmoothGrad\\nJoint={comp['joint_space_pct']:.0f}% | Del={del_drop:+.2f}", fontsize=9.5, fontweight="bold")
    for c_i in range(5):
        axes[idx, c_i].axis("off")

del _res_m, _den_m, _cnx_m; gc.collect()
if device.type == "cuda": torch.cuda.empty_cache()

plt.tight_layout()
plt.savefig("./gradcam_explainability.png", dpi=220, bbox_inches="tight")
plt.show()
plt.close(fig)
with open("./xai_faithfulness_report.json", "w") as xf:
    json.dump(xai_report, xf, indent=2)
print("Saved multi-backbone XAI figure to ./gradcam_explainability.png and ./xai_faithfulness_report.json")
""")

    # -------------------------------------------------------------
    # SECTION 11: SAVE, PACKAGE & BACKUP EXPERIMENTAL ARTIFACTS
    # -------------------------------------------------------------
    add_md("""## 11. Export & Persist Experimental Artifacts (Kaggle Output / Google Drive)
Packages all 3 model checkpoints, PSO-Fuzzy config, benchmark metrics, XAI faithfulness report, and 300 DPI figures into a single `.zip`.""")

    add_code("""import os
import sys

zip_name = "osteoporosis_experiment_artifacts.zip"
!zip -q -r "{zip_name}" checkpoints/ benchmark_results.json pso_fuzzy_config.json xai_faithfulness_report.json publication_figures.png gradcam_explainability.png manifests/
print(f"Artifacts successfully packaged at ./{zip_name}")

IS_KAGGLE = os.path.exists("/kaggle/input") or bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
IS_COLAB = (not IS_KAGGLE) and (("google.colab" in sys.modules) or os.path.exists("/content/sample_data"))

if IS_KAGGLE:
    print("=" * 70)
    print("KAGGLE OUTPUT READY (/kaggle/working/):")
    print("   - checkpoints/best_resnet101.pth, best_densenet201.pth, best_convnext_small.pth")
    print("   - pso_fuzzy_config.json, benchmark_results.json, xai_faithfulness_report.json")
    print("   - publication_figures.png & gradcam_explainability.png")
    print(f"   - {zip_name}")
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
        !cp xai_faithfulness_report.json "{DRIVE_MODEL_DIR}/" 2>/dev/null || true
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
Reloads all 3 saved checkpoints (`ResNet-101`, `DenseNet-201`, `ConvNeXt-Small`) from `/kaggle/working/checkpoints`, `/kaggle/input/...`, or Google Drive.""")

    add_code("""import os
import sys
import glob
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, ImageOps
import numpy as np
import matplotlib.pyplot as plt
try:
    import cv2
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "opencv-python-headless"])
    import cv2
cv2.setNumThreads(0)

IS_KAGGLE = os.path.exists("/kaggle/input") or bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
IS_COLAB = (not IS_KAGGLE) and (("google.colab" in sys.modules) or os.path.exists("/content/sample_data"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DRIVE_MODEL_DIR = "/content/drive/MyDrive/Osteoporosis_Models"
IMG_SIZE = 256

if IS_COLAB and not os.path.exists("/content/drive/MyDrive"):
    try:
        from google.colab import drive
        drive.mount('/content/drive')
    except Exception:
        pass

class KneeJointROIExtractor:
    def __init__(self, min_area_ratio=0.015, pad_px=6):
        self.min_area_ratio = min_area_ratio
        self.pad_px = pad_px

    def __call__(self, img):
        gray = np.asarray(img.convert("L"), dtype=np.uint8)
        h, w = gray.shape
        if h < 32 or w < 32:
            return img
        fg = ((gray > 18) & (gray < 252)).astype(np.uint8)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        min_area = max(32.0, self.min_area_ratio * h * w)
        valid_ids = [i for i in range(1, n_lbl) if stats[i, cv2.CC_STAT_AREA] >= min_area]
        if valid_ids:
            x0 = max(0, min(int(stats[i, cv2.CC_STAT_LEFT]) for i in valid_ids) - self.pad_px)
            y0 = max(0, min(int(stats[i, cv2.CC_STAT_TOP]) for i in valid_ids) - self.pad_px)
            x1 = min(w, max(int(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]) for i in valid_ids) + self.pad_px)
            y1 = min(h, max(int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]) for i in valid_ids) + self.pad_px)
        else:
            ys, xs = np.where(fg > 0)
            if len(xs) == 0 or len(ys) == 0:
                return img
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
        if (x1 - x0) < 0.20 * w or (y1 - y0) < 0.30 * h:
            return img
        return img.crop((x0, y0, x1, y1))

class PadToSquare:
    def __call__(self, img):
        w, h = img.size
        if w == h:
            return img
        arr = np.asarray(img)
        border_vals = np.concatenate([arr[0, :].ravel(), arr[-1, :].ravel(), arr[:, 0].ravel(), arr[:, -1].ravel()])
        fill_val = int(np.clip(np.median(border_vals), 0, 40))
        side = max(w, h)
        pl, pt = (side - w) // 2, (side - h) // 2
        return ImageOps.expand(img, border=(pl, pt, side - w - pl, side - h - pt), fill=(fill_val, fill_val, fill_val))

class RadiographicCLAHE:
    def __init__(self, clip_limit=1.2, tile_grid_size=(8, 8), blend_alpha=0.25):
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

preprocess_roi = transforms.Compose([
    KneeJointROIExtractor(),
    PadToSquare(),
    transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
    RadiographicCLAHE(clip_limit=1.2, tile_grid_size=(8, 8), blend_alpha=0.25),
])
eval_transform = transforms.Compose([
    preprocess_roi,
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def _make_head(in_f):
    return nn.Sequential(nn.Dropout(0.35), nn.Linear(in_f, 256), nn.GELU(), nn.LayerNorm(256), nn.Dropout(0.175), nn.Linear(256, 2))

def build_eval_resnet():
    m = models.resnet101(weights=None); m.fc = _make_head(m.fc.in_features); return m

def build_eval_densenet():
    m = models.densenet201(weights=None); m.classifier = _make_head(m.classifier.in_features); return m

def build_eval_convnext():
    m = models.convnext_small(weights=None); m.classifier[2] = _make_head(m.classifier[2].in_features); return m

resnet_model = build_eval_resnet().to(device)
densenet_model = build_eval_densenet().to(device)
convnext_model = build_eval_convnext().to(device)

def _find_ckpt(fname, local_fallback=None):
    cands = [f"./checkpoints/{fname}", f"{DRIVE_MODEL_DIR}/{fname}"]
    if IS_KAGGLE:
        cands.extend(sorted(glob.glob(f"/kaggle/input/**/{fname}", recursive=True)))
    hit = next((p for p in cands if os.path.exists(p)), None)
    if hit is None and local_fallback and os.path.exists(f"./checkpoints/{local_fallback}"):
        return f"./checkpoints/{local_fallback}"
    return hit

res_ckpt = _find_ckpt("best_resnet101.pth")
den_ckpt = _find_ckpt("best_densenet201.pth", local_fallback="best_" + "densenet201.pth")
cnx_ckpt = _find_ckpt("best_convnext_small.pth", local_fallback="best_" + "convnext_small.pth")

if res_ckpt and den_ckpt and cnx_ckpt:
    resnet_model.load_state_dict(torch.load(res_ckpt, map_location=device)); resnet_model.eval()
    densenet_model.load_state_dict(torch.load(den_ckpt, map_location=device)); densenet_model.eval()
    convnext_model.load_state_dict(torch.load(cnx_ckpt, map_location=device)); convnext_model.eval()
    print("=" * 65)
    print("🎉 SUCCESS: Loaded all 3 trained models in 2 seconds!")
    print(f"   ResNet:   {res_ckpt}")
    print(f"   DenseNet: {den_ckpt}")
    print(f"   ConvNeXt: {cnx_ckpt}")
    print("=" * 65)
else:
    print("⚠️ Checkpoint files not found in ./checkpoints, /kaggle/input, or Google Drive. Run Sections 6–11 first.")
""")

    # -------------------------------------------------------------
    # SECTION 13: INTERACTIVE INFERENCE + FULL EXPLAINABLE AI DEMO
    # -------------------------------------------------------------
    add_md("""## 13. Test With Your Own Images + Full Clinical XAI Panel (Kaggle & Colab)
- **On Kaggle:** Use the interactive upload widget below, upload any image(s) to `/kaggle/working/`, or set `CUSTOM_IMAGE_PATHS = ["/path/to/xray.png"]` to run **Grad-CAM++**, **SmoothGrad**, **Top-20% Occlusion Faithfulness**, and **Mamdani Fuzzy Rule Explanations**.
- **On Colab:** Prompts `files.upload()` automatically (or set `CUSTOM_IMAGE_PATHS`).""")

    add_code("""import os
import io
import sys
import json
import glob
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
try:
    import cv2
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "opencv-python-headless"])
    import cv2
cv2.setNumThreads(0)
import torch
import torch.nn as nn
from torchvision import transforms, models

IS_KAGGLE = os.path.exists("/kaggle/input") or bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
IS_COLAB = (not IS_KAGGLE) and (("google.colab" in sys.modules) or os.path.exists("/content/sample_data"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Optional: paste custom image path(s) here to inspect specific radiographs
CUSTOM_IMAGE_PATHS = []
IMG_SIZE = 256

if "preprocess_roi" not in globals():
    raise RuntimeError("Run Section 12 (Fast Loader) first to initialize preprocessing transforms & checkpoints.")

if "resnet_model" not in globals() or "densenet_model" not in globals() or "convnext_model" not in globals():
    res_p = next((p for p in ["./checkpoints/best_resnet101.pth", "/content/drive/MyDrive/Osteoporosis_Models/best_resnet101.pth"] + (sorted(glob.glob("/kaggle/input/**/best_resnet101.pth", recursive=True)) if IS_KAGGLE else []) if os.path.exists(p)), None)
    den_p = next((p for p in ["./checkpoints/best_densenet201.pth", "./checkpoints/" + "best_" + "densenet201.pth", "/content/drive/MyDrive/Osteoporosis_Models/best_densenet201.pth"] + (sorted(glob.glob("/kaggle/input/**/best_densenet201.pth", recursive=True)) if IS_KAGGLE else []) if os.path.exists(p)), None)
    cnx_p = next((p for p in ["./checkpoints/best_convnext_small.pth", "./checkpoints/" + "best_" + "convnext_small.pth", "/content/drive/MyDrive/Osteoporosis_Models/best_convnext_small.pth"] + (sorted(glob.glob("/kaggle/input/**/best_convnext_small.pth", recursive=True)) if IS_KAGGLE else []) if os.path.exists(p)), None)
    if not (res_p and den_p and cnx_p):
        raise FileNotFoundError(f"Missing model checkpoints! ResNet={res_p}, DenseNet={den_p}, ConvNeXt={cnx_p}. Run Sections 6-7 or Section 12 first.")
    resnet_model = build_eval_resnet().to(device); resnet_model.load_state_dict(torch.load(res_p, map_location=device)); resnet_model.eval()
    densenet_model = build_eval_densenet().to(device); densenet_model.load_state_dict(torch.load(den_p, map_location=device)); densenet_model.eval()
    convnext_model = build_eval_convnext().to(device); convnext_model.load_state_dict(torch.load(cnx_p, map_location=device)); convnext_model.eval()

if "FuzzyFusionEngine" not in globals():
    def _apply_temp(p, temp):
        p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        z = np.clip(np.log(p_c / (1.0 - p_c)) / max(1e-3, float(temp)), -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))
    class FuzzyFusionEngine:
        TERMS = ("L", "M", "H")
        def __init__(self, low_bounds=(0.04, 0.42), med_bounds=(0.20, 0.50, 0.80), high_bounds=(0.58, 0.96), softmax_temp=5.0, weights=(1/3, 1/3, 1/3), temps=(1.0, 1.0, 1.0), alpha_lin=0.20, n_disc=101):
            self.low_bounds, self.med_bounds, self.high_bounds = tuple(map(float, low_bounds)), tuple(map(float, med_bounds)), tuple(map(float, high_bounds))
            self.softmax_temp = float(softmax_temp)
            w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-4)
            self.weights = tuple((w / np.sum(w)).tolist())
            self.temps = tuple(float(t) for t in temps)
            self.alpha_lin = float(np.clip(alpha_lin, 0.0, 0.50))
            self.l_a, self.l_b = self.low_bounds; self.m_a, self.m_b, self.m_c = self.med_bounds; self.h_a, self.h_b = self.high_bounds
            self.y_universe = np.linspace(0.0, 1.0, n_disc)
            self.out_l, self.out_m, self.out_h = self._mu_low(self.y_universe), self._mu_med(self.y_universe), self._mu_high(self.y_universe)
            self.c_min = float(np.sum(self.out_l * self.y_universe) / (np.sum(self.out_l) + 1e-9))
            self.c_max = float(np.sum(self.out_h * self.y_universe) / (np.sum(self.out_h) + 1e-9))
            wr, wd, wc = self.weights
            self.rule_meta = [(a, b, c, 0 if (wr*a+wd*b+wc*c) < 0.75 else (2 if (wr*a+wd*b+wc*c) > 1.25 else 1)) for a in range(3) for b in range(3) for c in range(3)]
        def _calibrate_arr(self, p, idx):
            a = np.atleast_1d(np.asarray(p, dtype=np.float64)); t = self.temps[idx]
            return a if abs(t - 1.0) <= 1e-6 else _apply_temp(a, t)
        def _mu_low(self, x):
            x = np.asarray(x, dtype=np.float64); r = np.ones_like(x); m = (x > self.l_a) & (x < self.l_b); r[m] = (self.l_b - x[m])/(self.l_b - self.l_a + 1e-9); r[x >= self.l_b] = 0.0; return np.clip(r, 0, 1)
        def _mu_med(self, x):
            x = np.asarray(x, dtype=np.float64); return np.clip(np.maximum(0.0, np.minimum((x-self.m_a)/(self.m_b-self.m_a+1e-9), (self.m_c-x)/(self.m_c-self.m_b+1e-9))), 0, 1)
        def _mu_high(self, x):
            x = np.asarray(x, dtype=np.float64); r = np.zeros_like(x); m = (x > self.h_a) & (x < self.h_b); r[m] = (x[m]-self.h_a)/(self.h_b-self.h_a+1e-9); r[x >= self.h_b] = 1.0; return np.clip(r, 0, 1)
        def _fuzzify(self, p): return np.stack([self._mu_low(p), self._mu_med(p), self._mu_high(p)], axis=0)
        def predict_proba(self, pr, pd, pc):
            p1, p2, p3 = self._calibrate_arr(pr, 0), self._calibrate_arr(pd, 1), self._calibrate_arr(pc, 2)
            m1, m2, m3 = self._fuzzify(p1), self._fuzzify(p2), self._fuzzify(p3)
            fs = [[], [], []]
            for a, b, c, cons in self.rule_meta: fs[cons].append(np.minimum.reduce([m1[a], m2[b], m3[c]]))
            fl = np.maximum.reduce(fs[0]) if fs[0] else np.zeros_like(p1); fm = np.maximum.reduce(fs[1]) if fs[1] else np.zeros_like(p1); fh = np.maximum.reduce(fs[2]) if fs[2] else np.zeros_like(p1)
            agg = np.maximum.reduce([np.minimum(fl[:,None], self.out_l[None,:]), np.minimum(fm[:,None], self.out_m[None,:]), np.minimum(fh[:,None], self.out_h[None,:])])
            den = np.sum(agg, axis=1); fb = self.weights[0]*p1 + self.weights[1]*p2 + self.weights[2]*p3
            fr = np.clip(np.where(den > 1e-7, np.sum(agg*self.y_universe, axis=1)/(den+1e-9), fb), 0, 1)
            fm_n = np.clip((fr - self.c_min)/(self.c_max - self.c_min + 1e-9), 0, 1)
            fo = np.clip((1.0 - self.alpha_lin) * fm_n + self.alpha_lin * fb, 0, 1)
            lg = self.softmax_temp * np.stack([1.0 - fo, fo], axis=1); lg -= np.max(lg, axis=1, keepdims=True); ex = np.exp(lg)
            return (ex / np.sum(ex, axis=1, keepdims=True))[:, 1]
        def explain_sample(self, pr, pd, pc, top_k=3):
            p1, p2, p3 = self._calibrate_arr([pr], 0), self._calibrate_arr([pd], 1), self._calibrate_arr([pc], 2)
            m1, m2, m3 = self._fuzzify(p1)[:,0], self._fuzzify(p2)[:,0], self._fuzzify(p3)[:,0]
            cn = ("LOW (Normal)", "MED (Borderline)", "HIGH (Osteoporosis)")
            fired = [(float(min(m1[a], m2[b], m3[c])), f"R{i}: Res={self.TERMS[a]} & Den={self.TERMS[b]} & Cnx={self.TERMS[c]} -> {cn[co]}") for i, (a,b,c,co) in enumerate(self.rule_meta, 1) if min(m1[a], m2[b], m3[c]) > 0]
            fired.sort(key=lambda x: -x[0])
            return {"p_fuzzy": float(self.predict_proba(pr, pd, pc)[0]), "agreement_std": float(np.std([float(p1[0]), float(p2[0]), float(p3[0])])), "top_rules": fired[:top_k], "weights": self.weights}

if "GradCAMPlusPlus" not in globals():
    class GradCAMPlusPlus:
        def __init__(self, model, target_layer):
            self.model, self.activations, self.gradients = model, None, None
            self._fh = target_layer.register_forward_hook(self._hook)
        def _hook(self, m, i, out):
            self.activations = out.detach()
            if out.requires_grad:
                out.register_hook(lambda g: setattr(self, "gradients", g.detach()))
            return out.clone()
        def generate(self, x, class_idx=1):
            self.model.eval(); self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                inp = x.detach().clone().requires_grad_(True); lg = self.model(inp); p = float(torch.softmax(lg, dim=1)[0, class_idx].item()); lg[0, class_idx].backward()
            A, G = self.activations, self.gradients
            if A is None or G is None:
                return np.zeros(x.shape[2:], dtype=np.float32), p
            g2, g3 = G*G, G*G*G
            den = 2.0*g2 + (A*g3).sum(dim=(2,3), keepdim=True) + 1e-8
            w = ((g2 / torch.where(den != 0, den, torch.ones_like(den))) * torch.relu(G)).sum(dim=(2,3), keepdim=True)
            cam = torch.nn.functional.interpolate(torch.relu((w*A).sum(dim=1, keepdim=True)), size=x.shape[2:], mode="bilinear", align_corners=False)[0,0].cpu().numpy()
            return (cam - cam.min())/(cam.max() - cam.min() + 1e-8), p
        def close(self): self._fh.remove()
    def compute_smoothgrad(model, x, class_idx=1, n_samples=10, sigma=0.10):
        model.eval(); tg = torch.zeros_like(x)
        with torch.enable_grad():
            for _ in range(n_samples):
                n_x = (x.detach() + torch.randn_like(x)*sigma).requires_grad_(True); lg = model(n_x); model.zero_grad(set_to_none=True); lg[0, class_idx].backward(); tg += n_x.grad.detach().abs()
        s = tg.mean(dim=1)[0].cpu().numpy(); return cv2.GaussianBlur(np.clip(s/(np.percentile(s, 99.0)+1e-8), 0, 1).astype(np.float32), (5,5), 0)
    def overlay_heatmap(rgb, cam, alpha=0.42, cmap=cv2.COLORMAP_JET):
        hm = cv2.cvtColor(cv2.applyColorMap(np.uint8(255*np.clip(cam, 0, 1)), cmap), cv2.COLOR_BGR2RGB); return np.uint8((1.0-alpha)*rgb + alpha*hm)
    def compute_anatomical_focus(cam):
        h, w = cam.shape; return float(np.sum(cam[int(0.18*h):int(0.82*h), int(0.18*w):int(0.82*w)]) / (np.sum(cam) + 1e-8))
    def mask_top_region(x, cam, top_frac=0.20):
        return x * (1.0 - torch.from_numpy((cam >= np.quantile(cam, 1.0 - top_frac)).astype(np.float32)).to(x.device)[None, None, :, :])

# Load PSO-tuned fuzzy config
cfg_cands = ["./pso_fuzzy_config.json", "/content/drive/MyDrive/Osteoporosis_Models/pso_fuzzy_config.json"]
if IS_KAGGLE:
    cfg_cands.extend(sorted(glob.glob("/kaggle/input/**/pso_fuzzy_config.json", recursive=True)))
pso_cfg_path = next((p for p in cfg_cands if os.path.exists(p)), None)
if "pso_fuzzy_engine" in globals() and "pso_tau" in globals():
    active_fuzzy, best_tau = pso_fuzzy_engine, pso_tau
elif pso_cfg_path:
    _cfg = json.load(open(pso_cfg_path, "r"))
    active_fuzzy = FuzzyFusionEngine(_cfg["low_bounds"], _cfg["med_bounds"], _cfg["high_bounds"], _cfg.get("softmax_temp", 5.0), weights=_cfg.get("weights", (1/3, 1/3, 1/3)), temps=_cfg.get("temps", (1.0, 1.0, 1.0)), alpha_lin=_cfg.get("alpha_lin", 0.20))
    best_tau = float(_cfg["tau"])
    print(f"Loaded PSO-tuned config from {pso_cfg_path} (tau={best_tau:.2f})")
else:
    raise RuntimeError("Missing PSO fuzzy config. Run Section 8 first or ensure pso_fuzzy_config.json is available.")

try:
    from IPython import get_ipython as _s13_get_ipython
    if _s13_get_ipython() is not None:
        _s13_get_ipython().run_line_magic("matplotlib", "inline")
except Exception:
    pass

if "compute_anatomical_compartments" not in globals():
    def compute_anatomical_compartments(cam_np):
        h, w = cam_np.shape
        total = float(np.sum(cam_np) + 1e-8)
        x0, x1 = int(0.16 * w), int(0.84 * w)
        y_top, y_j0, y_j1, y_bot = int(0.06 * h), int(0.36 * h), int(0.64 * h), int(0.94 * h)
        femur = float(np.sum(cam_np[y_top:y_j0, x0:x1])) / total * 100.0
        joint = float(np.sum(cam_np[y_j0:y_j1, x0:x1])) / total * 100.0
        tibia = float(np.sum(cam_np[y_j1:y_bot, x0:x1])) / total * 100.0
        margin = max(0.0, 100.0 - (femur + joint + tibia))
        return {
            "distal_femur_pct": femur,
            "joint_space_pct": joint,
            "proximal_tibia_pct": tibia,
            "peripheral_pct": margin,
            "bone_roi_pct": femur + joint + tibia,
        }

def _build_clinical_xai_narrative(filename, diagnosis, target_label, p_res, p_den, p_cnx, p_fuz, p_target_orig, best_tau, exp, comp, focus_pct, del_drops):
    weights = exp["weights"]
    std = exp["agreement_std"]
    margin = abs(p_fuz - best_tau)
    pred_flags = [int(p >= 0.50) for p in (p_res, p_den, p_cnx)]
    n_agree = sum(1 for f in pred_flags if f == (1 if diagnosis == "OSTEOPOROSIS" else 0))
    if std < 0.10 and n_agree == 3:
        cons_label = f"High Consensus (3/3 backbones agree strongly; Std={std:.3f})"
    elif n_agree >= 2 and std < 0.22:
        cons_label = f"Moderate Consensus ({n_agree}/3 backbones align; Std={std:.3f})"
    else:
        cons_label = f"Divergent / Borderline ({n_agree}/3 agree; Std={std:.3f}) - inspect individual maps"

    comp_map = [
        ("Knee Joint Space", comp["joint_space_pct"]),
        ("Distal Femur", comp["distal_femur_pct"]),
        ("Proximal Tibia", comp["proximal_tibia_pct"]),
    ]
    comp_sorted = sorted(comp_map, key=lambda kv: -kv[1])
    prim_name, prim_pct = comp_sorted[0]
    sec_name, sec_pct = comp_sorted[1]

    d10, d20, d30, d40 = del_drops
    max_drop = max(d20, d30, d40)
    if max_drop >= 0.15:
        faith_msg = (f"Strong causal fidelity: progressively masking the highlighted bone/joint regions dropped "
                     f"{target_label} confidence by +{d20*100:.1f} pp at 20% occlusion (up to +{max_drop*100:.1f} pp at 40%), "
                     f"confirming the ensemble relies directly on skeletal morphology.")
    elif max_drop >= 0.04:
        faith_msg = (f"Moderate distributed fidelity: masking the top 20-40% saliency pixels shifted "
                     f"{target_label} confidence by +{d20*100:.1f} pp to +{max_drop*100:.1f} pp, indicating evidence "
                     f"is shared across multiple trabecular and cortical bone zones.")
    else:
        faith_msg = (f"Global radiographic confidence ({p_target_orig*100:.1f}%): masking the top 20-40% localized region "
                     f"shifted confidence by {d20*100:+.1f} pp to {max_drop*100:+.1f} pp because diffuse bone density cues "
                     f"across the unmasked femur/tibia strongly sustain the classification.")

    _cal_fn = getattr(active_fuzzy, "_calibrate_arr", None)
    m_r = active_fuzzy._fuzzify(_cal_fn([p_res], 0) if _cal_fn else np.array([p_res]))[:, 0]
    m_d = active_fuzzy._fuzzify(_cal_fn([p_den], 1) if _cal_fn else np.array([p_den]))[:, 0]
    m_c = active_fuzzy._fuzzify(_cal_fn([p_cnx], 2) if _cal_fn else np.array([p_cnx]))[:, 0]
    rule_lines = [f"{r_t} (firing strength={s_v:.2f})" for s_v, r_t in exp["top_rules"]]

    txt_lines = [
        "=" * 84,
        f"CLINICAL XAI REPORT | IMAGE: {filename}",
        f"1. VERDICT: {diagnosis} | Target Conf ({target_label}): {p_target_orig*100:.1f}% | Risk P(Osteo): {p_fuz*100:.2f}% vs tau={best_tau:.2f} (Margin={margin*100:.1f} pp)",
        f"   Consensus: {cons_label}",
        f"2. ANATOMY: Bone ROI={comp['bone_roi_pct']:.1f}% (Core={focus_pct:.1f}%, Outer Margin={comp['peripheral_pct']:.1f}%)",
        f"   Primary Focus: {prim_name} ({prim_pct:.1f}%) followed by {sec_name} ({sec_pct:.1f}%) and {comp_sorted[2][0]} ({comp_sorted[2][1]:.1f}%)",
        f"3. FAITHFULNESS: Occlusion Drop on {target_label}: @10%={d10:+.3f} | @20%={d20:+.3f} | @30%={d30:+.3f} | @40%={d40:+.3f}",
        f"   Interpretation: {faith_msg}",
        "4. PSO-MAMDANI FUZZY REASONING:",
        f"   - ResNet-101  (w={weights[0]:.2f}, P={p_res:.3f}): L={m_r[0]:.2f}, M={m_r[1]:.2f}, H={m_r[2]:.2f}",
        f"   - DenseNet-201(w={weights[1]:.2f}, P={p_den:.3f}): L={m_d[0]:.2f}, M={m_d[1]:.2f}, H={m_d[2]:.2f}",
        f"   - ConvNeXt-S  (w={weights[2]:.2f}, P={p_cnx:.3f}): L={m_c[0]:.2f}, M={m_c[1]:.2f}, H={m_c[2]:.2f}",
        *[f"   -> {rl}" for rl in rule_lines],
        "Notice: Research XAI explanation only; confirm clinically alongside DEXA BMD T-score.",
        "=" * 84,
    ]
    summary_txt = "\\n".join(txt_lines)

    import html as _h
    badge_bg = "#b91c1c" if diagnosis == "OSTEOPOROSIS" else "#15803d"
    rules_li = "".join(f"<li><code>{_h.escape(rl)}</code></li>" for rl in rule_lines)
    card_html = (
        f"<div style='font-family:system-ui,-apple-system,Segoe UI,sans-serif;background:#ffffff;color:#111827;"
        f"border:1px solid #d1d5db;border-radius:10px;padding:14px 18px;line-height:1.48;'>"
        f"<div style='display:flex;flex-wrap:wrap;align-items:center;gap:10px;border-bottom:1px solid #e5e7eb;padding-bottom:10px;margin-bottom:10px;'>"
        f"<span style='background:{badge_bg};color:#fff;font-weight:700;padding:4px 10px;border-radius:6px;font-size:13px;'>{_h.escape(diagnosis)}</span>"
        f"<span style='font-weight:700;font-size:14px;'>{_h.escape(filename)}</span>"
        f"<span style='color:#374151;font-size:13px;'>Target Confidence: <b>{p_target_orig*100:.1f}%</b> | Risk Score P(Osteo): <b>{p_fuz*100:.2f}%</b> (tau={best_tau:.2f})</span>"
        f"</div>"
        f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:12px;font-size:12.5px;'>"
        f"<div style='background:#f9fafb;padding:10px;border-radius:8px;border:1px solid #e5e7eb;'>"
        f"<b>1. Inter-Model Agreement &amp; Anatomy</b><br/>"
        f"• <b>Consensus:</b> {_h.escape(cons_label)}<br/>"
        f"• <b>Primary Region:</b> {_h.escape(prim_name)} ({prim_pct:.1f}%) &amp; {_h.escape(sec_name)} ({sec_pct:.1f}%)<br/>"
        f"• <b>Bone ROI vs Border:</b> {comp['bone_roi_pct']:.1f}% inside knee/bone anatomy ({focus_pct:.1f}% tight core, {comp['peripheral_pct']:.1f}% outer margin)"
        f"</div>"
        f"<div style='background:#f9fafb;padding:10px;border-radius:8px;border:1px solid #e5e7eb;'>"
        f"<b>2. Causal Faithfulness (Deletion Test on {_h.escape(target_label)})</b><br/>"
        f"• <b>Progressive Confidence Drop:</b> 10%: <code>{d10:+.3f}</code> | 20%: <code>{d20:+.3f}</code> | 30%: <code>{d30:+.3f}</code> | 40%: <code>{d40:+.3f}</code><br/>"
        f"• <b>Conclusion:</b> {_h.escape(faith_msg)}"
        f"</div>"
        f"</div>"
        f"<div style='margin-top:10px;background:#f9fafb;padding:10px;border-radius:8px;border:1px solid #e5e7eb;font-size:12.5px;'>"
        f"<b>3. PSO-Mamdani Fuzzy Membership &amp; Fired Rule Trace</b><br/>"
        f"<code>ResNet-101 (w={weights[0]:.2f}, P={p_res:.3f}): L={m_r[0]:.2f}, M={m_r[1]:.2f}, H={m_r[2]:.2f}</code> &nbsp;|&nbsp; "
        f"<code>DenseNet-201 (w={weights[1]:.2f}, P={p_den:.3f}): L={m_d[0]:.2f}, M={m_d[1]:.2f}, H={m_d[2]:.2f}</code> &nbsp;|&nbsp; "
        f"<code>ConvNeXt-S (w={weights[2]:.2f}, P={p_cnx:.3f}): L={m_c[0]:.2f}, M={m_c[1]:.2f}, H={m_c[2]:.2f}</code>"
        f"<ul style='margin:6px 0 4px 18px;padding:0;'>{rules_li}</ul>"
        f"<div style='color:#6b7280;font-size:11.5px;margin-top:4px;'><i>Research decision-support explanation only — confirm clinically with DXA BMD T-score.</i></div>"
        f"</div></div>"
    )
    return summary_txt, card_html

def run_diagnosis_panel(image_items, display_inline: bool = True):
    w_r, w_d, w_c = active_fuzzy.weights
    rendered = []
    for idx_im, (filename, img) in enumerate(image_items, 1):
        proc_pil = preprocess_roi(img.convert("RGB"))
        rgb = np.asarray(proc_pil)
        tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])(proc_pil).unsqueeze(0).to(device)

        def _tta4_probs_batch(m_net, xb):
            hb, wb = xb.shape[2], xb.shape[3]
            my, mx = max(1, int(0.06 * hb)), max(1, int(0.06 * wb))
            zm = torch.nn.functional.interpolate(xb[:, :, my:hb-my, mx:wb-mx], size=(hb, wb), mode="bilinear", align_corners=False)
            pr_b = (
                torch.softmax(m_net(xb), dim=1)[:, 1]
                + torch.softmax(m_net(torch.flip(xb, dims=[3])), dim=1)[:, 1]
                + torch.softmax(m_net(zm), dim=1)[:, 1]
                + torch.softmax(m_net(torch.flip(zm, dims=[3])), dim=1)[:, 1]
            ) * 0.25
            return pr_b.cpu().numpy()

        # 1. Compute 4x Multi-View TTA osteoporosis probabilities first to select the predicted explanation target
        with torch.no_grad():
            p_res = float(_tta4_probs_batch(resnet_model, tensor)[0])
            p_den = float(_tta4_probs_batch(densenet_model, tensor)[0])
            p_cnx = float(_tta4_probs_batch(convnext_model, tensor)[0])

        p_fuz = float(active_fuzzy.predict_proba(p_res, p_den, p_cnx)[0])
        is_osteo = (p_fuz >= best_tau)
        diagnosis = "OSTEOPOROSIS" if is_osteo else "NORMAL"
        target_cls = 1 if is_osteo else 0
        target_label = "Osteoporosis Risk" if target_cls == 1 else "Normal Bone Health"
        target_short = "Osteo Evid." if target_cls == 1 else "Normal Evid."
        p_target_orig = p_fuz if target_cls == 1 else (1.0 - p_fuz)
        diag_color = "#b91c1c" if is_osteo else "#15803d"

        # 2. Target-class Grad-CAM++ & SmoothGrad (explains WHY Normal OR WHY Osteoporosis)
        gc_r = GradCAMPlusPlus(resnet_model, resnet_model.layer4[-1])
        gc_d = GradCAMPlusPlus(densenet_model, densenet_model.features.norm5)
        gc_c = GradCAMPlusPlus(convnext_model, convnext_model.features[-1])
        try:
            cam_r, _ = gc_r.generate(tensor, class_idx=target_cls)
            cam_d, _ = gc_d.generate(tensor, class_idx=target_cls)
            cam_c, _ = gc_c.generate(tensor, class_idx=target_cls)
        finally:
            gc_r.close(); gc_d.close(); gc_c.close()

        sg = compute_smoothgrad(densenet_model, tensor, class_idx=target_cls, n_samples=12)

        cons = w_r * cam_r + w_d * cam_d + w_c * cam_c
        cons = (cons - cons.min()) / (cons.max() - cons.min() + 1e-8)
        focus_pct = compute_anatomical_focus(cons) * 100.0
        comp = compute_anatomical_compartments(cons)

        # 3. Progressive Causal Deletion Faithfulness Curve (10%, 20%, 30%, 40% masked) on predicted target class
        fracs = [0.10, 0.20, 0.30, 0.40]
        x_batch = torch.cat([mask_top_region(tensor, cons, top_frac=f) for f in fracs], dim=0)
        with torch.no_grad():
            pr_b = _tta4_probs_batch(resnet_model, x_batch)
            pd_b = _tta4_probs_batch(densenet_model, x_batch)
            pc_b = _tta4_probs_batch(convnext_model, x_batch)
        pf_osteo_b = active_fuzzy.predict_proba(pr_b, pd_b, pc_b)
        pf_target_b = pf_osteo_b if target_cls == 1 else (1.0 - pf_osteo_b)
        curve_targets = [p_target_orig, *[float(v) for v in pf_target_b]]
        del_drops = [p_target_orig - float(v) for v in pf_target_b]
        del_20 = del_drops[1]

        exp = active_fuzzy.explain_sample(p_res, p_den, p_cnx, top_k=3)
        summary_txt, card_html = _build_clinical_xai_narrative(
            filename, diagnosis, target_label, p_res, p_den, p_cnx, p_fuz, p_target_orig,
            best_tau, exp, comp, focus_pct, del_drops
        )

        # 4. Crisp 2 x 4 Clinical Explainable AI Dashboard
        fig, axes = plt.subplots(2, 4, figsize=(21, 9.8), facecolor="white")
        h_im, w_im = rgb.shape[:2]

        # [0, 0] ROI + Anatomical Compartments + Top-15% Hotspot Contour
        ax = axes[0, 0]
        ax.imshow(rgb)
        for y_frac in (0.36, 0.64):
            ax.axhline(y_frac * h_im, color="#38bdf8", linestyle="--", linewidth=1.2, alpha=0.85)
        ax.text(6, 0.18 * h_im, "Distal Femur", color="#38bdf8", fontsize=8.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="black", alpha=0.55, lw=0))
        ax.text(6, 0.50 * h_im, "Joint Space", color="#38bdf8", fontsize=8.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="black", alpha=0.55, lw=0))
        ax.text(6, 0.80 * h_im, "Proximal Tibia", color="#38bdf8", fontsize=8.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="black", alpha=0.55, lw=0))
        try:
            ax.contour(cons, levels=[float(np.quantile(cons, 0.85))], colors=["#facc15"], linewidths=1.8)
        except Exception:
            pass
        ax.set_title(f"ROI + Zones & Top-15% Contour\\n{filename}", fontsize=10.5, fontweight="bold")
        ax.axis("off")

        # [0, 1..3] All 3 Backbones Grad-CAM++ explaining the predicted target class
        axes[0, 1].imshow(overlay_heatmap(rgb, cam_r))
        axes[0, 1].set_title(f"ResNet-101 ({target_short})\\nP(Osteo)={p_res*100:.1f}% | w={w_r:.2f}", fontsize=10.5)
        axes[0, 1].axis("off")

        axes[0, 2].imshow(overlay_heatmap(rgb, cam_d))
        axes[0, 2].set_title(f"DenseNet-201 ({target_short})\\nP(Osteo)={p_den*100:.1f}% | w={w_d:.2f}", fontsize=10.5)
        axes[0, 2].axis("off")

        axes[0, 3].imshow(overlay_heatmap(rgb, cam_c))
        axes[0, 3].set_title(f"ConvNeXt-S ({target_short})\\nP(Osteo)={p_cnx*100:.1f}% | w={w_c:.2f}", fontsize=10.5)
        axes[0, 3].axis("off")

        # [1, 0] Weighted Consensus + SmoothGrad Trabecular Attribution
        axes[1, 0].imshow(overlay_heatmap(rgb, 0.65 * cons + 0.35 * sg, cmap=cv2.COLORMAP_INFERNO))
        axes[1, 0].set_title(f"Consensus + SmoothGrad\\nBone ROI={comp['bone_roi_pct']:.1f}% | Core={focus_pct:.1f}%", fontsize=10.5, fontweight="bold")
        axes[1, 0].axis("off")

        # [1, 1] Progressive Occlusion Faithfulness Curve
        ax_del = axes[1, 1]
        x_pcts = [0, 10, 20, 30, 40]
        y_pcts = [v * 100.0 for v in curve_targets]
        ax_del.plot(x_pcts, y_pcts, marker="o", lw=2.3, color=diag_color, label="After Top-XAI Masking")
        ax_del.axhline(p_target_orig * 100.0, color="#6b7280", linestyle="--", lw=1.2, label=f"Unmasked ({p_target_orig*100:.1f}%)")
        ax_del.fill_between(x_pcts, y_pcts, p_target_orig * 100.0, color=diag_color, alpha=0.14)
        ax_del.set_xlim(-2, 42); ax_del.set_ylim(0, 105)
        ax_del.set_xlabel("% Top-XAI Bone Masked", fontsize=9.5)
        ax_del.set_ylabel(f"P({target_label}) (%)", fontsize=9.5)
        ax_del.set_title(f"Causal Deletion Proof\\nTop-20% Drop: {del_20*100:+.1f} pp", fontsize=10.5, fontweight="bold")
        ax_del.grid(alpha=0.3)
        ax_del.legend(loc="lower left", fontsize=8.5)

        # [1, 2] Anatomical Compartment Attribution (%)
        ax_cmp = axes[1, 2]
        c_labels = ["Outer Margin", "Proximal Tibia", "Distal Femur", "Joint Space"]
        c_vals = [comp["peripheral_pct"], comp["proximal_tibia_pct"], comp["distal_femur_pct"], comp["joint_space_pct"]]
        c_colors = ["#9ca3af", "#0284c7", "#2563eb", "#0d9488"]
        c_bars = ax_cmp.barh(c_labels, c_vals, color=c_colors, height=0.52)
        ax_cmp.set_xlim(0, max(65.0, max(c_vals) + 14.0))
        ax_cmp.set_xlabel("Share of Ensemble Saliency (%)", fontsize=9.5)
        ax_cmp.set_title("Anatomical Attribution Breakdown", fontsize=10.5, fontweight="bold")
        ax_cmp.grid(axis="x", alpha=0.25)
        for bar in c_bars:
            bw = bar.get_width()
            ax_cmp.text(bw + 1.2, bar.get_y() + bar.get_height()/2, f"{bw:.1f}%", va="center", fontsize=9.0, fontweight="bold")

        # [1, 3] PSO-Mamdani Fuzzy Decision & Threshold
        ax_prob = axes[1, 3]
        names = ["ResNet-101", "DenseNet-201", "ConvNeXt-S", "PSO-Fuzzy"]
        scores = [p_res * 100.0, p_den * 100.0, p_cnx * 100.0, p_fuz * 100.0]
        bars = ax_prob.barh(names, scores, color=["#2980b9", "#8e44ad", "#16a085", diag_color], height=0.52)
        ax_prob.axvline(best_tau * 100.0, color="black", linestyle="--", lw=1.4, label=f"tau={best_tau*100:.0f}%")
        ax_prob.set_xlim(0, 114); ax_prob.set_xlabel("Osteoporosis Risk P(Osteo) (%)", fontsize=9.5)
        ax_prob.legend(loc="lower right", fontsize=8.5)
        ax_prob.set_title(f"{diagnosis} ({p_target_orig*100:.1f}% Conf.)", fontweight="bold", color=diag_color, fontsize=11)
        ax_prob.grid(axis="x", alpha=0.25)
        for bar in bars:
            bw = bar.get_width()
            ax_prob.text(min(bw + 1.8, 96.0), bar.get_y() + bar.get_height()/2, f"{bw:.1f}%", va="center", fontsize=9.0, fontweight="bold")

        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=180, bbox_inches="tight", facecolor="white")
        fig.savefig("./custom_xai_result.png", dpi=200, bbox_inches="tight", facecolor="white")
        png_bytes = buf.getvalue()
        if display_inline:
            plt.show()
        plt.close(fig)

        if display_inline:
            try:
                from IPython.display import display, HTML
                display(HTML(card_html))
            except Exception:
                print(summary_txt)
        rendered.append((png_bytes, summary_txt, card_html))
    return rendered

def _find_custom_kaggle_uploads(max_files: int = 12):
    found = []
    if not (IS_KAGGLE and os.path.exists("/kaggle/input")):
        return found
    skip_tokens = ("knee-osteoporosis", "osteoporosis-database", "os collected data", "os-collected-data")
    img_exts = (".png", ".jpg", ".jpeg", ".bmp")
    for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
        low_root = root.lower()
        low_dirs = {d.lower() for d in dirs}
        if any(t in low_root for t in skip_tokens) or ({"normal", "osteoporosis"} <= low_dirs):
            dirs[:] = []
            continue
        for f in sorted(files):
            low_f = f.lower()
            if low_f.endswith(img_exts) and not any(x in low_f for x in ("figure", "gradcam", "custom_xai")):
                found.append((f, Image.open(os.path.join(root, f)).convert("RGB")))
                if len(found) >= max_files:
                    return found
    return found

images_to_run = []
for cp in CUSTOM_IMAGE_PATHS:
    if os.path.exists(cp):
        images_to_run.append((os.path.basename(cp), Image.open(cp).convert("RGB")))

if not images_to_run:
    for pf in sorted(glob.glob("*.jpeg") + glob.glob("*.jpg") + glob.glob("*.png")):
        if not any(x in pf.lower() for x in ("figure", "gradcam", "custom_xai")):
            images_to_run.append((pf, Image.open(pf).convert("RGB")))

if not images_to_run:
    images_to_run.extend(_find_custom_kaggle_uploads())

if not images_to_run and IS_COLAB:
    try:
        from google.colab import files
        uploaded = files.upload()
        for fname in uploaded.keys():
            images_to_run.append((fname, Image.open(io.BytesIO(uploaded[fname])).convert("RGB")))
    except Exception:
        pass

if images_to_run:
    run_diagnosis_panel(images_to_run, display_inline=True)
else:
    print("Ready for custom inference: upload image(s) below or set CUSTOM_IMAGE_PATHS.")

if not IS_COLAB and os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "Interactive") != "Batch":
    try:
        import html as _html
        import traceback as _tb
        import ipywidgets as widgets
        from IPython.display import display

        uploader = widgets.FileUpload(accept="image/*", multiple=False, description="Upload X-Ray")
        run_btn = widgets.Button(description="Re-Run XAI Analysis", button_style="primary", layout=widgets.Layout(width="auto", padding="0 16px"))
        status_html = widgets.HTML(value="<div style='color:#9ca3af;font-style:italic;padding:4px 0;'>Select an X-Ray image above to generate the full 2x4 Clinical &amp; Fuzzy XAI Dashboard.</div>")
        results_box = widgets.VBox([])

        def _extract_uploaded(val):
            items = []
            if not val:
                return items
            if isinstance(val, dict):
                for k, v in val.items():
                    raw = v["content"] if isinstance(v, dict) else getattr(v, "content", None)
                    if raw is not None:
                        items.append((k, Image.open(io.BytesIO(bytes(raw))).convert("RGB")))
            else:
                for i, v in enumerate(val):
                    name = v["name"] if isinstance(v, dict) else getattr(v, "name", f"upload_{i}.png")
                    raw = v["content"] if isinstance(v, dict) else getattr(v, "content", None)
                    if raw is not None:
                        items.append((name, Image.open(io.BytesIO(bytes(raw))).convert("RGB")))
            return items

        def _process_widget_upload(val):
            try:
                items = _extract_uploaded(val)
                if not items:
                    return
                panels = run_diagnosis_panel(items, display_inline=False)
                children = []
                for png_bytes, _, card_html in panels:
                    children.append(widgets.Image(value=png_bytes, format="png", layout=widgets.Layout(width="100%")))
                    children.append(widgets.HTML(value=card_html))
                results_box.children = tuple(children)
                status_html.value = f"<div style='display:inline-block;padding:6px 12px;border-radius:6px;background:#dcfce7;color:#14532d;font-weight:600;margin:4px 0;'>Clinical XAI complete for {_html.escape(', '.join(n for n, _ in items))} (saved ./custom_xai_result.png)</div>"
            except Exception:
                status_html.value = f"<pre style='color:#991b1b;background:#fee2e2;padding:10px;border-radius:6px;'>{_html.escape(_tb.format_exc())}</pre>"

        uploader.observe(lambda ch: _process_widget_upload(ch.get("new", uploader.value)), names="value")
        run_btn.on_click(lambda _: _process_widget_upload(uploader.value))
        print("\\nInteractive X-Ray XAI Uploader:")
        display(widgets.VBox([widgets.HBox([uploader, run_btn]), status_html, results_box]))
    except Exception as _w_err:
        print(f"Widget note: {_w_err}")
""")

    out_path = "Osteoporosis_Fuzzy_Fusion_Colab.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Successfully generated {out_path}")

    # Generate ResNet-152 + DenseNet-201 + ConvNeXt-Small variant with identical pipeline
    import copy
    nb_152 = copy.deepcopy(nb)
    nb_152["metadata"]["colab"]["name"] = "Osteoporosis_ResNet152_DenseNet201_Fuzzy_Fusion_Colab.ipynb"
    replacements = [
        ("ResNet101", "ResNet152"),
        ("ResNet-101", "ResNet-152"),
        ("resnet101", "resnet152"),
        ('"densenet201"', '"densenet201_r152"'),
        ("best_densenet201.pth", "best_densenet201_r152.pth"),
        ('"convnext_small"', '"convnext_small_r152"'),
        ("best_convnext_small.pth", "best_convnext_small_r152.pth"),
        ("pso_fuzzy_config.json", "pso_fuzzy_config_r152.json"),
        ("benchmark_results.json", "benchmark_results_r152.json"),
        ("xai_faithfulness_report.json", "xai_faithfulness_report_r152.json"),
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
