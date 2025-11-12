import torch
import timm
import numpy as np
from PIL import Image
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt 
import matplotlib.patches as patches
from pathlib import Path


class ImagePreparer:
    """
    Prepares a PIL image for a specific timm model:
      - Resize (short side -> short_side) with bicubic
      - Center crop/pad to target
      - Convert to tensor [0,1]
      - Normalize using timm's mean/std for the given model
      - Return BCHW on the chosen device
    """
    def __init__(self, model_name: str, short_side: int = 256, target: int = 224, device: str = None):
        self.model_name = model_name
        self.short_side = short_side
        self.target = target
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Resolve model-specific normalization from timm
        cfg = timm.data.resolve_data_config({}, model=model_name)
        mean = cfg.get("mean", (0.485, 0.456, 0.406))
        std  = cfg.get("std",  (0.229, 0.224, 0.225))
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std  = torch.tensor(std,  dtype=torch.float32)

    def _resize_crop_pad_to_target(self, pil_img: Image.Image) -> torch.Tensor:
        # Ensure RGB
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        w, h = pil_img.size
        scale = self.short_side / min(h, w)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))

        # Bicubic (supports old/new PIL)
        try:
            pil_img = pil_img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        except AttributeError:
            pil_img = pil_img.resize((new_w, new_h), Image.BICUBIC)

        t = TF.to_tensor(pil_img)  # CxHxW in [0,1]

        # Pad to at least target
        pad_h = max(0, self.target - t.shape[1])
        pad_w = max(0, self.target - t.shape[2])
        if pad_h > 0 or pad_w > 0:
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            t = F.pad(t, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.0)

        # Center-crop down to target (if larger)
        if t.shape[1] > self.target or t.shape[2] > self.target:
            t = TF.center_crop(t, [self.target, self.target])

        return t  # CxHxW, [0,1]

    def __call__(self, pil_img: Image.Image) -> torch.Tensor:
        """
        Returns a normalized tensor ready for the model: shape [1, 3, target, target] on self.device.
        """
        t = self._resize_crop_pad_to_target(pil_img)              # CxHxW
        x = (t - self.mean[:, None, None]) / self.std[:, None, None]
        return x.unsqueeze(0).to(self.device, dtype=torch.float32)  # 1xCxHxW
    

def save_img(x, path: str):
    """
    Save an image to `path`. Accepts:
      - NumPy array or torch.Tensor
      - HxW, HxWx1 (grayscale), HxWx3 (RGB), HxWx4 (RGBA)
      - float/bool/int dtypes
    """
    # to numpy (CPU) first
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()

    # remove exotic dtypes/subarrays; ensure contiguous
    x = np.array(x)                      # flattens subdtype => plain ndarray
    x = np.ascontiguousarray(x)

    # squeeze trailing singleton channel if present
    if x.ndim == 3 and x.shape[2] == 1:
        x = x.squeeze(2)

    # normalize/cast
    if x.dtype == np.bool_:
        x = x.astype(np.uint8) * 255
    elif np.issubdtype(x.dtype, np.floating):
        x_min, x_max = float(np.nanmin(x)), float(np.nanmax(x))
        if x_max > x_min:
            x = (x - x_min) / (x_max - x_min)
        else:
            x = np.zeros_like(x)  # constant image
        x = (x * 255.0).clip(0, 255).astype(np.uint8)
    elif not np.issubdtype(x.dtype, np.uint8):
        x = x.astype(np.uint8)

    # choose mode and save
    if x.ndim == 2:
        img = Image.fromarray(x, mode='L')
    elif x.ndim == 3 and x.shape[2] == 3:
        img = Image.fromarray(x, mode='RGB')
    elif x.ndim == 3 and x.shape[2] == 4:
        img = Image.fromarray(x, mode='RGBA')
    else:
        raise ValueError(f"Unsupported shape {x.shape}; expected HxW, HxWx1/3/4.")

    img.save(path)

def plot_save_results(img, extremal_contours_output, save_path=None):
    fig, axes = plt.subplots(1, 3, figsize=(12, 12))
    axes[0].imshow(img, extent=[-1, 1, 1, -1])
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(img, extent=[-1, 1, 1, -1])
    initial_polygon = patches.Polygon(extremal_contours_output['initial_knots'], closed=True, fill=True, color="red", label="Initial", alpha=0.2)
    axes[1].add_patch(initial_polygon)
    axes[1].plot(extremal_contours_output['initial_params']['center'][0].item(), extremal_contours_output['initial_params']['center'][1].item(), 'ro', markersize=10)
    axes[1].set_title(f"Initial Contour")
    axes[1].axis("off")

    axes[2].imshow(img, extent=[-1, 1, 1, -1])
    final_polygon = patches.Polygon(extremal_contours_output['final_knots'], closed=True, fill=True, color="blue", label="Optimized", alpha=0.4)
    axes[2].add_patch(final_polygon)
    axes[2].plot(extremal_contours_output['final_params']['center'][0].item(), extremal_contours_output['final_params']['center'][1].item(), 'bo', markersize=10)
    axes[2].set_title("Final Contour")
    axes[2].axis("off")
    axes[2].set(xlim=(-1, 1), ylim=(1, -1))

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(Path.joinpath(save_path, "overlay.png"), bbox_inches="tight")
    plt.show()


def linspace_compat(start, end, steps, *, device=None, dtype=None, endpoint=True):
    if endpoint:
        return torch.linspace(start, end, steps, device=device, dtype=dtype)
    else:
        x = torch.linspace(start, end, steps + 1, device=device, dtype=dtype)
        return x[:-1]

def gaussian_kernel2d(kernel_size, sigma, device, dtype):
    ax = torch.arange(kernel_size, device=device, dtype=dtype) - (kernel_size - 1) / 2
    xx, yy = torch.meshgrid(ax, ax, indexing='ij')
    kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    return kernel

def gaussian_blur_torch(img_1chw, sigma=2.0, kernel_size=11):
    device = img_1chw.device
    dtype = img_1chw.dtype
    C = img_1chw.shape[1]
    k = gaussian_kernel2d(kernel_size, sigma, device, dtype)
    weight = k.view(1, 1, kernel_size, kernel_size).repeat(C, 1, 1, 1)
    x = F.conv2d(img_1chw, weight, padding=kernel_size // 2, groups=C)
    return x # 1xCxHxW

def cosine_scheduler(init=30.0, end=120.0, steps=5000):
    def f(step):
        t = np.clip(step / steps, 0.0, 1.0)
        return init + 0.5 * (end - init) * (1.0 - np.cos(np.pi * t))
    return f