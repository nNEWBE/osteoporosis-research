# 07. Pipeline Overview and Code Summary

This document provides a fast, high-level summary of the clinical motivation, end-to-end architecture, and code sections contained in [`Osteoporosis_Fuzzy_Fusion_Colab.ipynb`](file:///c:/Users/Shuvo%20Debnath/VsCode/Research%20Projects/Fardin%20Osteoporosis/Osteoporosis_Fuzzy_Fusion_Colab.ipynb).

---

## 🏥 1. The Big Picture: What Problem Are We Solving?

- **The Disease**: Osteoporosis causes bones to lose density and turn brittle, leading to severe fragility fractures (e.g., hip and spine breaks).
- **The Problem**: Standard bone density scans (**DXA**) are expensive and rarely available in smaller clinics or rural areas.
- **The Solution**: Plain knee X-rays are routinely taken for minor aches and joint pain. If AI can screen knee X-rays for signs of bone thinning, patients can be flagged early at **near-zero extra cost**.
- **The Method**: We train two state-of-the-art vision models (**ResNet-101** and **DenseNet-201**) and fuse their opinions using **Fuzzy Logic** (a 9-rule medical expert system).

---

## 🔄 2. End-to-End Execution Flow

```text
  [ Raw Knee Radiographs Archive ]
                 │
                 ▼
  [ 1. Auto-Extraction & Discovery ]
                 │
                 ▼
  [ 2. Cryptographic MD5 Audit ] ─── Purges 50.4% duplicates & 24 contradictory files
                 │
                 ▼
  [ 3. Clean 731-Image Cohort ] ──── Stratified 70% Train (510), 15% Val (109), 15% Test (112)
                 │
                 ▼
  [ 4. PyTorch DataLoaders ] ─────── Knee ROI Extraction + CLAHE (all splits) + Train-only augmentations
                 │
                 ▼
  [ 5. Sequential Model Training ] ── Uses FP16 Mixed Precision (AMP) to prevent VRAM crashes
       ├── Train ResNet-101 (20 epochs) ──> Save weights & predictions ──> Purge GPU memory
       └── Train DenseNet-201 (20 epochs) > Save weights & predictions ──> Purge GPU memory
                 │
                 ▼
  [ 6. PSO -> Fuzzy Fusion -> Softmax ] ── Runs 35-particle PSO on val set (bounds + temp γ + τ)
                 │                         9-rule Mamdani FIS + Centroid on Osteoporosis channel
                 │                         Softmax(γ·[1 - f_Osteo, f_Osteo]) at tuned τ*
                 │
                 ▼
  [ 7. Test Set Benchmarking ] ───── Evaluates 5 models on 112 unseen images
                 │                   1,000 Bootstrap 95% Confidence Intervals
                 │                   Compares ResNet, DenseNet, Avg, Fuzzy, and PSO-Fuzzy
                 │
                 ▼
  [ 8. Permanent Drive Backup & Interactive Demo ]
       ├── Saves .pth weights & pso_fuzzy_config.json to Google Drive
       └── Upload any new Knee X-ray (auto-applies CLAHE + PSO-tuned fuzzy engine)
```

---

## 💻 3. Step-by-Step Code Walkthrough

### Section 1: GPU & Environment Setup
- **Goal**: Verify hardware acceleration.
- **Code**: Checks `torch.cuda.is_available()`. On Google Colab, this detects the **NVIDIA Tesla T4 GPU** (with ~15 GB VRAM).
- **Why it matters**: Training deep networks on a CPU takes hours; on a GPU with Tensor Cores, it finishes in **under 7 minutes**.

### Section 2: Dataset Auto-Detection & Extraction
- **Goal**: Eliminate file path errors.
- **Code**: `glob.glob("*.zip")` finds whatever zip file you uploaded (e.g., `OS Collected Data.zip`) and unzips it. A recursive function `locate_dataset_dir()` searches all nested folders to find where the `Normal` and `Osteoporosis` folders are located.

### Section 3: Cryptographic Dataset Audit (Zero-Leakage Guarantee)
- **Goal**: Prevent fake high accuracy caused by bad data.
- **The Problem**: Raw public datasets often have duplicates. In this raw cohort of 1,573 files:
  - **794 files (50.5%)** were duplicate copies of each other.
  - **24 identical image files** were accidentally placed in *both* `Normal` and `Osteoporosis` folders!
- **The Fix**: The code computes the MD5 cryptographic checksum (digital fingerprint) of every image:
  - Deletes all 24 contradictory hashes.
  - Keeps only 1 unique image per duplicate hash.
  - Leaves **731 pristine images** (360 Normal, 371 Osteoporosis).
- **The Split**: Stratified **70% Train** (510 images), **15% Validation** (109 images), and **15% Test** (112 images). Because test images are physically unique hashes, there is **zero data leakage**.

### Section 4: PyTorch DataLoaders, CLAHE Contrast Enhancement & Augmentations
- **Goal**: Standardize radiograph contrast and feed images into the GPU in batches while preventing overfitting.
- **CLAHE (`RadiographicCLAHE`)**: After resizing to $224 \times 224$, deterministic **Contrast Limited Adaptive Histogram Equalization** (`clip_limit=2.0`, `tile_grid_size=(8, 8)`) is applied to the LAB luminance (`L`) channel across **train, validation, test, and inference** to highlight trabecular bone texture without over-amplifying noise.
- **Augmentations (`train_transform`)**:
  - Random flips (left vs right knee), rotations ($\pm 10^\circ$), color jitter (slight X-ray exposure differences), and affine translations.
- **Validation/Test (`eval_transform`)**:
  - Resized to $224 \times 224$, enhanced deterministically with `RadiographicCLAHE`, and normalized using standard ImageNet mean and standard deviation. No random distortions are applied here.
- **DataLoader**: Sets `batch_size=16` and `pin_memory=True` for fast GPU transfer.

### Section 5: Model Architectures (ResNet-101 & DenseNet-201)
- **Goal**: Extract complementary bone features using Transfer Learning.
  - **ResNet-101**: 101 layers with residual shortcut connections. Excels at detecting macro-architectural bone outlines, joint narrowing, and cortical wall thinning.
  - **DenseNet-201**: 201 layers where every layer connects to every subsequent layer. Reuses fine-grained feature maps to capture subtle trabecular micro-texture (bone marrow pore changes).
- **Custom Classification Head**:
  - Replaces ImageNet's 1000-class output with:
    $$\text{Dropout}(0.3) \to \text{Linear}(256) \to \text{ReLU} \to \text{BatchNorm1d}(256) \to \text{Dropout}(0.15) \to \text{Linear}(2)$$
  - **Dropout** randomly disables neurons during training to prevent memorization.
  - **BatchNorm** stabilizes training and accelerates convergence.

### Section 6 & 7: Training Engine with Mixed Precision (AMP) & Sequential Execution
- **Colab Free Tier Zero-Crash Trick**:
  - If both ResNet-101 (44.5M params) and DenseNet-201 (20M params) are loaded into memory simultaneously, Colab crashes with a `CUDA Out of Memory` error.
- **Our Solution**:
  1. Train **ResNet-101** first for 20 epochs.
  2. Extract and store its validation and test probabilities.
  3. Run `del resnet_model; gc.collect(); torch.cuda.empty_cache()` to completely clear VRAM.
  4. Train **DenseNet-201** for 20 epochs and store its predictions.
- **Automatic Mixed Precision (AMP)**: Uses `torch.amp.autocast` and `GradScaler` to calculate math in 16-bit half-precision (FP16). This cuts VRAM usage by 50% and speeds up training by 2.5x.
- **Gradient Clipping**: `clip_grad_norm_` keeps gradients $\le 1.0$ so weights don't explode to `NaN`.
- **Early Stopping & LR Scheduler**: Reduces learning rate if validation loss plateaus for 2 epochs; stops training early if no progress for 6 epochs.

### Section 8: Vectorized Fuzzy Logic Engine & PSO Optimization
- **Why Not Simple Averaging?**:
  - If ResNet predicts $0.85$ (Osteoporosis) and DenseNet predicts $0.15$ (Normal), simple averaging gives $0.50$ (uncertain).
  - In healthcare, an uncertain case should never be ignored—it must be flagged so a patient doesn't suffer an untreated fracture.
- **How Fuzzy Logic + PSO Works**:
  1. **Fuzzification**: Converts raw probabilities into degrees of membership across 3 linguistic terms: `Low (Normal)`, `Medium (Uncertain)`, and `High (Osteoporosis)`.
  2. **9 Mamdani Rules**: Evaluates expert rules such as:
     - *IF ResNet is High AND DenseNet is High $\to$ Output is HIGH.*
     - *IF ResNet is High AND DenseNet is Medium $\to$ Output is HIGH.*
     - *IF ResNet is Low AND DenseNet is High $\to$ Output is MEDIUM (Conflict).*
  3. **Centroid Defuzzification (COG)**: Computes the Center of Gravity across the output universe $[0, 1]$ to produce a single final score $P_{\text{final}}$.
  4. **PSO Optimization (`PSOFuzzyOptimizer`)**: Runs a 30-particle swarm over 60 iterations strictly on the **validation set** to optimize the 7 membership boundary parameters at fixed decision threshold $\tau = 0.50$ by maximizing $0.60 \cdot \text{F1}_{\text{val}} + 0.40 \cdot \text{ROC-AUC}_{\text{val}}$, saving the tuned configuration to `pso_fuzzy_config.json`.

### Section 9: Test Benchmarking & 1,000-Fold Bootstrap Confidence Intervals
- **Baseline Reference (pre-CLAHE/PSO run on 112 untouched test images)**:
  - **Fuzzy Fusion ($\tau=0.30$)**: **94.74% Sensitivity (Recall)** 🏆, 87.50% Accuracy, 0.9451 ROC-AUC.
  - **DenseNet-201 alone**: 92.98% Sensitivity, 88.39% Accuracy, **0.9700 ROC-AUC**.
  - **Simple Average**: 91.23% Sensitivity, 88.39% Accuracy.
  - **ResNet-101 alone**: 85.96% Sensitivity, 84.82% Accuracy.
- **Updated Notebook Benchmark**: Compares all **5 frameworks** (`ResNet-101`, `DenseNet-201`, `Simple Average`, `Fuzzy Fusion`, and `PSO-Fuzzy Fusion`) on the holdout test set.
- **Bootstrap 95% Confidence Intervals**: Resamples the test set 1,000 times to calculate the 2.5th and 97.5th percentiles.

### Sections 10 – 13: Figures, Grad-CAM Explainability, Google Drive Backup & Interactive Demo
- **Section 10**: Generates a 300 DPI 2×2 publication figure (`publication_figures.png`) with the **PSO Convergence Curve**, **PSO-Optimized Fuzzy Membership Functions**, **PSO-Fuzzy Confusion Matrix**, and **Test Set ROC Curves**, followed by **Section 10.1 (Grad-CAM)** which sequentially loads ResNet-101 and DenseNet-201 to render bone-attention heatmaps (`gradcam_explainability.png`) on test radiographs.
- **Section 11**: Copies checkpoints (`best_resnet101.pth`, `best_densenet201.pth`), `pso_fuzzy_config.json`, `benchmark_results.json`, `publication_figures.png`, and `gradcam_explainability.png` into `/content/drive/MyDrive/Osteoporosis_Models` and packages them into `osteoporosis_experiment_artifacts.zip`.
- **Section 12**: Fast loader cell that applies `RadiographicCLAHE` in `eval_transform` and reloads the saved models directly from Google Drive in **2 seconds**, skipping training.
- **Section 13**: Upload any new knee X-ray directly via an interactive button. The notebook applies `RadiographicCLAHE`, runs both backbones, loads `pso_fuzzy_config.json` (if present), displays side-by-side **ResNet-101 & DenseNet-201 Grad-CAM heatmaps** plus a fuzzy confidence bar chart, and prints `OSTEOPOROSIS` or `NORMAL`.

---

## 📚 Detailed Documentation Reference

All details, equations, and code explanations are organized inside the `docs/` folder:
- [06_beginner_notebook_code_walkthrough.md](file:///c:/Users/Shuvo%20Debnath/VsCode/Research%20Projects/Fardin%20Osteoporosis/docs/06_beginner_notebook_code_walkthrough.md): The full beginner's line-by-line guide with glossary and troubleshooting tips.
- [01_methodology_and_pipeline.md](file:///c:/Users/Shuvo%20Debnath/VsCode/Research%20Projects/Fardin%20Osteoporosis/docs/01_methodology_and_pipeline.md): Mathematical formulations for Mamdani FIS, membership curves, and backbones.
- [02_google_colab_guide.md](file:///c:/Users/Shuvo%20Debnath/VsCode/Research%20Projects/Fardin%20Osteoporosis/docs/02_google_colab_guide.md): Colab Free Tier hardware allocation and VRAM survival guide.
- [03_limitations_and_clinical_aspects.md](file:///c:/Users/Shuvo%20Debnath/VsCode/Research%20Projects/Fardin%20Osteoporosis/docs/03_limitations_and_clinical_aspects.md): Clinical scope, DXA comparison, and audit findings.
- [04_evaluation_and_metrics.md](file:///c:/Users/Shuvo%20Debnath/VsCode/Research%20Projects/Fardin%20Osteoporosis/docs/04_evaluation_and_metrics.md): Deep dive into diagnostic metrics and bootstrapping.
- [system_requirements_and_experimental_setup.md](file:///c:/Users/Shuvo%20Debnath/VsCode/Research%20Projects/Fardin%20Osteoporosis/docs/system_requirements_and_experimental_setup.md): Exact hardware specifications and benchmark numbers.
