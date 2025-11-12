import numpy as np
from PIL import Image
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import linspace_compat, gaussian_blur_torch, cosine_scheduler


R_MIN = 0.1
R_MAX = 1.0
NUM_POINTS = 200


def r_fourier(coeffs, theta):
    K = (coeffs.numel() - 1) // 2
    device, dtype = coeffs.device, coeffs.dtype
    r0 = torch.sigmoid(coeffs[0] + 2.0) * (R_MAX - R_MIN) + R_MIN
    scale = 0.25 * (R_MAX - R_MIN)
    a_r = coeffs[1:K + 1] * scale
    a_i = coeffs[K + 1:] * scale

    k = torch.arange(1, K + 1, device=device, dtype=dtype)[:, None]
    th = theta.reshape(1, -1)
    angle = k * th
    s = (a_r[:, None] * torch.cos(angle) - a_i[:, None] * torch.sin(angle)).sum(dim=0)
    s = s.reshape(theta.shape)

    mfac = torch.minimum(r0 - torch.as_tensor(R_MIN, device=device, dtype=dtype),
                         torch.as_tensor(R_MAX, device=device, dtype=dtype) - r0)
    return r0 + mfac * torch.tanh(s)


def generate_mask(center, r_coeffs, X, Y, tau):
    dx = X - center[0]
    dy = Y - center[1]
    rho_px = torch.hypot(dx, dy)
    theta_px = torch.atan2(dy, dx) % (2 * torch.pi)
    r_px = r_fourier(r_coeffs, theta_px)

    d = (r_px - rho_px) * tau
    m_soft = torch.sigmoid(d)
    return m_soft



def area_fraction_from_rcoef(r_coeffs, num=720):
    theta = linspace_compat(0.0, 2 * torch.pi, num,
                            device=r_coeffs.device, dtype=r_coeffs.dtype, endpoint=False)
    r = r_fourier(r_coeffs, theta)
    A = 0.5 * r.pow(2).mean() * (2 * torch.pi)
    return A / 4.0


def spectral_penalty(r_coeffs):
    K = (r_coeffs.numel() - 1) // 2
    a_r = r_coeffs[1:K + 1]
    a_i = r_coeffs[K + 1:]
    k = torch.arange(1, K + 1, device=r_coeffs.device, dtype=r_coeffs.dtype)
    energy = a_r.pow(2) + a_i.pow(2)
    return (k.pow(2) * energy).sum()


class ContourParams(nn.Module):
    def __init__(self, k, device, dtype):
        super().__init__()
        self.center = nn.Parameter(torch.zeros(2, device=device, dtype=dtype))
        self.r_coeffs = nn.Parameter(torch.zeros(2 * k + 1, device=device, dtype=dtype))


def loss_fn(model, e_ori, params, img, blurred_const, X, Y, tau, beta=1.0):
    m = generate_mask(params.center, params.r_coeffs, X, Y, tau)
    x_pre = m * img + (1.0 - m) * blurred_const
    x_del = (1.0 - m) * img + m * blurred_const
    x_pair = torch.cat([x_pre, x_del], dim=0)

    _, e_pair = model(x_pair)
    e_pres, e_del = e_pair[0:1], e_pair[1:2]

    cos_pres = F.cosine_similarity(e_pres, e_ori, dim=1).mean()
    cos_del = F.cosine_similarity(e_del, e_ori, dim=1).mean()
    L_pred = -cos_pres + cos_del

    alpha_r = area_fraction_from_rcoef(params.r_coeffs)
    cp = cos_pres.detach()
    lambda_a = beta / (1.0 - cp + 1e-8)
    lambda_a = torch.minimum(lambda_a, torch.as_tensor(2.0, device=img.device, dtype=img.dtype))

    L_energy = spectral_penalty(params.r_coeffs)
    return L_pred + lambda_a * alpha_r + 1e-3 * L_energy, m

@torch.no_grad()
def get_knots(p):
    theta = linspace_compat(0.0, 2 * torch.pi, NUM_POINTS,
                            device=p['r_coeffs'].device, dtype=p['r_coeffs'].dtype, endpoint=False)
    r = r_fourier(p['r_coeffs'], theta)
    xy = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1) * r[:, None] + p['center'][None, :]
    return xy

class ExtremalContour():
    def __init__(self, model, steps=5000, k_fourier=5, patience=1000):
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.backends.cudnn.benchmark = True
        model.eval().to(memory_format=torch.channels_last)
        model.to(self.device)
        self.model = model
        self.steps = steps
        self.k_fourier = k_fourier
        self.tau_s = cosine_scheduler(init=1.0, end=100.0, steps=1000)
        self.patience = patience

    def __call__(self, img):
        img = img.to(self.device, memory_format=torch.channels_last)
        self.loss_values = []

        torch.manual_seed(42)
        params = ContourParams(self.k_fourier, device=self.device, dtype=img.dtype)
        optimizer = torch.optim.AdamW(params.parameters(), lr=1e-2)
        scaler = torch.amp.GradScaler('cuda', enabled=True)
        initial_params = {'center': params.center.detach().cpu(), 'r_coeffs': params.r_coeffs.detach().cpu()}
        initial_knots = get_knots(initial_params)

        with torch.no_grad():
            blurred_const = gaussian_blur_torch(img, sigma=30.0, kernel_size=31)
            _, e_ori = self.model(img)
            H, W = img.shape[-2:]
            ys = torch.linspace(-1.0, 1.0, H, device=self.device, dtype=img.dtype)
            xs = torch.linspace(-1.0, 1.0, W, device=self.device, dtype=img.dtype)
            Y, X = torch.meshgrid(ys, xs, indexing='ij')

        warmup = 100
        rtol, atol, prev_loss = 5e-8, 5e-7, float('inf')
        converged_step = self.steps

        for i in range(self.steps):
            tau = float(self.tau_s(i))
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', enabled=True):
                loss, mask = loss_fn(self.model, e_ori, params, img, blurred_const, X, Y, tau)
            if i == 0:
                with torch.no_grad():
                    _, initial_mask = loss_fn(self.model, e_ori, params, img, blurred_const, X, Y, tau=100.0)
                initial_mask = initial_mask.squeeze().detach().cpu().numpy()
                initial_mask_u8 = ((initial_mask - initial_mask.min()) / (initial_mask.max() - initial_mask.min() + 1e-8) * 255.0).astype(np.uint8)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(params.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            loss_val = loss.item()
            self.loss_values.append(loss_val)

            if i > warmup and converged_step == self.steps:
                if abs(loss_val-prev_loss) < atol + rtol*abs(prev_loss):
                    converged_step = i
                    break

            prev_loss = loss_val

        with torch.no_grad():
            _, mask = loss_fn(self.model, e_ori, params, img, blurred_const, X, Y, tau=100.0)

        final_params = {'center': params.center.detach().cpu(), 'r_coeffs': params.r_coeffs.detach().cpu()}
        final_knots = get_knots(final_params)
        mask_np = mask.squeeze().detach().cpu().numpy()
        mask_u8 = ((mask_np - mask_np.min()) / (mask_np.max() - mask_np.min() + 1e-8) * 255.0).astype(np.uint8)

        output = {"initial_mask": initial_mask_u8, "final_mask": mask_u8,
                  "initial_params": initial_params, "final_params": final_params,
                  "initial_knots": initial_knots, "final_knots": final_knots,
                  "loss_values": self.loss_values, "converged_step": converged_step}
        return output


