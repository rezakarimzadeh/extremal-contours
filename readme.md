# Extremal Contours: Gradient-driven Contours for Compact Visual Attribution

> Training-free, geometry-aware explanations for vision models using smooth, tunable **Fourier-parameterized contours** optimized with an extremal preserve/delete objective.  
> Produces compact, interpretable, and simply-connected attribution masks — no post-processing required.

[![Paper](https://img.shields.io/badge/Paper-PDF-blue)](https://arxiv.org/pdf/2511.01411)
[![Python](https://img.shields.io/badge/Python-3.9%2B-informational)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)]()

---

## Highlights

- **Compact & interpretable**: single, smooth, simply-connected contour (star-convex via truncated Fourier series)
- **Training-free**: optimizes a small set of contour parameters directly using model gradients
- **Extremal objective**: preserve/delete optimization ensures high-fidelity and compact masks
- **Spectral regularization**: smooths the contour by penalizing high-frequency oscillations
- **Robust**: stable across initializations and hyperparameter settings
- **Strong results**: outperforms or matches Grad-CAM++, Integrated Gradients, and Smooth Mask on localization and compactness metrics

---

## Method Overview

The mask is represented as a **star-convex contour** around a learnable center `c`.  
The boundary radius is a truncated Fourier series with `K` complex coefficients, making the shape differentiable and compact.

Pixels are softly inside or outside via a logistic boundary.  
We optimize a loss combining:

1. **Extremal fidelity** (preserve/delete contrast)
2. **Adaptive area** penalty (enforces succinctness)
3. **Spectral** smoothness regularizer

This leads to faithful, interpretable, and topology-controlled masks.

![](./images/xai_comparison_grid_dino.png)

> Comparison of explanation methods on ImageNet validation images for the DINO model. While gradient-based maps (e.g., Gradient SHAP, Integrated Gradients, Grad-CAM++) and dense perturbation masks (Smooth Mask) typically produce diffuse or sometimes fragmented attributions, our parameterization yields a single smooth, simply connected contour (Extremal Contour) that encloses the object of interest, highlighting a different representational paradigm for explainability.
---

## Quickstart

```bash
# Create and activate environment
conda create -n myenv python=3.10 pip -y
conda activate myenv

# Install dependencies
pip install -r requirements.txt
```

### Run from the command line
```bash
python3 main.py \
  --model_name vit_small_patch16_224.dino \
  --image_path ./images/ILSVRC2012_val_00000217.JPEG \
  --save_dir ./xai_results
```

### Args

  **--model_name (str)**: backbone used to extract logits/embeddings
  (e.g., vit_small_patch16_224.dino, resnet50, etc.)

  **--image_path** (str): path to the input RGB image

  **--save_dir** (str): where results will be written (created if missing)

## Outputs

For an input like `images/ILSVRC2012_val_00000217.JPEG` and `--save_dir ./xai_results`, you’ll get:

```xai_results/
└─ ILSVRC2012_val_00000217/
   ├─ original_img.png
   ├─ initial_extremal_contour.png
   ├─ final_extremal_contour.png
   ├─ overlay.png                
```

> initial_extremal_contour.png — mask after initialization

> final_extremal_contour.png — optimized binary mask

> overlay.png — visualization overlay 

> original_img.png — normalized original image preview

## Citation

If you use or build upon this work, please cite:

```bibtex
@article{karimzadeh2025extremalcontours,
  title   = {Extremal Contours: Gradient-driven contours for compact visual attribution},
  author  = {Reza Karimzadeh1, Albert Alonso1, Frans Zdyb, Julius B. Kirkegaard, and Bulat Ibragimov},
  journal = {arXiv preprint arXiv:2511.01411},
  year    = {2025},
  url     = {https://arxiv.org/pdf/2511.01411}
}