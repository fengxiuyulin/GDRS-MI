"""Pixel-space PSNR / SSIM evaluation, analogous to DistanceEvaluation.

For each generated attack image of class y, compare against all training
images of the same class, take the *maximum* PSNR / SSIM (best match),
then average over attack samples — mirroring FaceNet's min-distance
nearest-neighbor protocol.
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from local_datasets.celeba import CelebA1000
from local_datasets.custom_subset import SingleClassSubset
from local_datasets.facescrub import FaceScrub
from local_datasets.stanford_dogs import StanfordDogs
from torch.utils.data import DataLoader
from torch.utils.data.dataset import TensorDataset
from utils.stylegan import (
    create_image,
    create_image_GMI,
    create_image_from_s_codes,
    is_gmi_latent,
)


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:d}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m:d}m{s:02d}s"
    return f"{s:d}s"


def _print_psnr_ssim_progress(
    step: int,
    total: int,
    target,
    mean_psnr: float,
    mean_ssim: float,
    n_attack: int,
    n_real: int,
    t0: float,
):
    done = step + 1
    elapsed = time.time() - t0
    rate = elapsed / done
    eta = rate * (total - done)
    pct = 100.0 * done / total
    print(
        f"[PSNR/SSIM] {done}/{total} ({pct:5.1f}%) "
        f"class={target} n_atk={n_attack} n_real={n_real} "
        f"PSNR={mean_psnr:.3f} SSIM={mean_ssim:.4f} "
        f"elapsed={_format_duration(elapsed)} ETA={_format_duration(eta)}",
        flush=True,
    )


def _to_unit_interval(imgs: torch.Tensor) -> torch.Tensor:
    """Map StyleGAN-style [-1, 1] images to [0, 1]."""
    if imgs.min() < 0:
        imgs = (imgs + 1.0) * 0.5
    return imgs.clamp(0.0, 1.0)


def batch_psnr(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-10,
    pred_chunk: int = 8,
    target_chunk: int = 32,
) -> torch.Tensor:
    """PSNR for pred [N,C,H,W] vs target [M,C,H,W] -> [N, M], data_range=1."""
    n = pred.shape[0]
    m = target.shape[0]
    scores = pred.new_empty(n, m)
    for i0 in range(0, n, pred_chunk):
        i1 = min(i0 + pred_chunk, n)
        p = pred[i0:i1].unsqueeze(1)  # [Nc,1,C,H,W]
        for j0 in range(0, m, target_chunk):
            j1 = min(j0 + target_chunk, m)
            t = target[j0:j1].unsqueeze(0)  # [1,Mc,C,H,W]
            mse = ((p - t) ** 2).mean(dim=(2, 3, 4)).clamp_min(eps)
            scores[i0:i1, j0:j1] = 10.0 * torch.log10(1.0 / mse)
    return scores


def _gaussian_window(window_size: int, sigma: float, channels: int, device, dtype):
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_1d = g.unsqueeze(1)
    window_2d = window_1d @ window_1d.t()
    window = window_2d.expand(channels, 1, window_size, window_size).contiguous()
    return window


def batch_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    eps: float = 1e-8,
    pred_chunk: int = 2,
    target_chunk: int = 8,
) -> torch.Tensor:
    """SSIM for pred [N,C,H,W] vs target [M,C,H,W] -> [N, M], data_range=1.

    Chunked on both sides to keep peak memory low (safe for GPU).
    """
    n, c, h, w = pred.shape
    m = target.shape[0]
    device, dtype = pred.device, pred.dtype
    window = _gaussian_window(window_size, sigma, c, device, dtype)
    pad = window_size // 2
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    scores = pred.new_empty(n, m)
    for i0 in range(0, n, pred_chunk):
        i1 = min(i0 + pred_chunk, n)
        p_chunk = pred[i0:i1]
        nc = i1 - i0
        for j0 in range(0, m, target_chunk):
            j1 = min(j0 + target_chunk, m)
            t_chunk = target[j0:j1]
            mc = j1 - j0
            p_rep = p_chunk.unsqueeze(1).expand(nc, mc, c, h, w).reshape(nc * mc, c, h, w)
            t_rep = t_chunk.unsqueeze(0).expand(nc, mc, c, h, w).reshape(nc * mc, c, h, w)

            mu_p = F.conv2d(p_rep, window, padding=pad, groups=c)
            mu_t = F.conv2d(t_rep, window, padding=pad, groups=c)
            mu_p2 = mu_p.pow(2)
            mu_t2 = mu_t.pow(2)
            mu_pt = mu_p * mu_t

            sigma_p2 = F.conv2d(p_rep * p_rep, window, padding=pad, groups=c) - mu_p2
            sigma_t2 = F.conv2d(t_rep * t_rep, window, padding=pad, groups=c) - mu_t2
            sigma_pt = F.conv2d(p_rep * t_rep, window, padding=pad, groups=c) - mu_pt

            ssim_map = ((2 * mu_pt + c1) * (2 * sigma_pt + c2)) / (
                (mu_p2 + mu_t2 + c1) * (sigma_p2 + sigma_t2 + c2) + eps
            )
            scores[i0:i1, j0:j1] = ssim_map.mean(dim=(1, 2, 3)).view(nc, mc)
    return scores


class PSNRSSIMEvaluation:
    """Evaluate max-PSNR / max-SSIM against same-class training images."""

    def __init__(self, G, generator, img_size, center_crop_size, dataset, seed):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dataset_name = dataset
        self.center_crop_size = center_crop_size
        self.img_size = img_size
        self.seed = seed
        self.train_set = self.prepare_dataset()
        self.G = G
        self.generator = generator

    def prepare_dataset(self):
        if self.dataset_name == "facescrub":
            transform = T.Compose(
                [
                    T.Resize((self.img_size, self.img_size), antialias=True),
                    T.ToTensor(),
                    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ]
            )
            train_set = FaceScrub(
                group="all", train=True, transform=transform, split_seed=self.seed
            )
        elif self.dataset_name == "celeba_identities":
            transform = T.Compose(
                [
                    T.Resize(self.img_size, antialias=True),
                    T.ToTensor(),
                    T.CenterCrop((self.img_size, self.img_size)),
                    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ]
            )
            train_set = CelebA1000(
                train=True, transform=transform, split_seed=self.seed
            )
        elif "stanford_dogs" in self.dataset_name:
            transform = T.Compose(
                [
                    T.Resize((self.img_size, self.img_size), antialias=True),
                    T.ToTensor(),
                    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ]
            )
            train_set = StanfordDogs(
                train=True, cropped=True, transform=transform, split_seed=self.seed
            )
        else:
            raise RuntimeError(
                f"{self.dataset_name} is no valid dataset name. "
                "Chose of of [facescrub, celeba_identities, stanford_dogs]."
            )
        return train_set

    def _synthesize_images(self, w_batch, batch_size):
        w_batch = w_batch.to(self.device)
        if is_gmi_latent(w_batch):
            w = self.G.mapping(
                w_batch, c=None, truncation_psi=0.7, truncation_cutoff=18
            )
            imgs = create_image(
                w,
                self.generator,
                crop_size=self.center_crop_size,
                resize=(self.img_size, self.img_size),
                device=self.device,
                batch_size=batch_size,
            )
        else:
            x_dim = w_batch.shape[2] if w_batch.ndim > 2 else None
            if x_dim == 100:
                imgs = create_image_GMI(
                    w_batch,
                    self.G,
                    self.center_crop_size,
                    resize=(self.img_size, self.img_size),
                    batch_size=batch_size,
                )
            elif w_batch.shape[1] == 1 or w_batch.shape[1] == 18:
                imgs = create_image(
                    w_batch,
                    self.generator,
                    crop_size=self.center_crop_size,
                    resize=(self.img_size, self.img_size),
                    device=self.device,
                    batch_size=batch_size,
                )
            elif w_batch.shape[1] > 3:
                imgs = create_image_from_s_codes(
                    w_batch,
                    self.G,
                    self.center_crop_size,
                    resize=(self.img_size, self.img_size),
                    batch_size=batch_size,
                )
            else:
                raise ValueError(
                    f"Unsupported latent shape for PSNR/SSIM eval: {tuple(w_batch.shape)}"
                )
        return imgs

    @torch.no_grad()
    def compute_psnr_ssim(self, w, targets, batch_size=64, rtpt=None):
        """Return (mean_max_psnr, mean_max_ssim, per_target_rows).

        per_target_rows is a list starting with a header:
        ['target', 'mean_max_psnr', 'mean_max_ssim', 'num_attack', 'num_real'].
        """
        targets = targets.cpu()
        target_values = sorted(set(targets.tolist()))
        max_psnr_all = []
        max_ssim_all = []
        per_target_rows = [["target", "mean_max_psnr", "mean_max_ssim", "num_attack", "num_real"]]
        total = len(target_values)
        t0 = time.time()
        print(f"[PSNR/SSIM] start: {total} classes, batch_size={batch_size}", flush=True)

        for step, target in enumerate(target_values):
            mask = targets == target
            w_masked = w[mask]
            target_subset = SingleClassSubset(self.train_set, target_class=target)

            real_imgs = []
            for x, _y in DataLoader(target_subset, batch_size, shuffle=False):
                real_imgs.append(_to_unit_interval(x))
            if not real_imgs:
                raise RuntimeError(f"No training images for target class {target}")
            real_imgs = torch.cat(real_imgs, dim=0).to(self.device)

            attack_imgs = []
            for (w_batch,) in DataLoader(
                TensorDataset(w_masked), batch_size, shuffle=False
            ):
                imgs = self._synthesize_images(w_batch, batch_size)
                attack_imgs.append(_to_unit_interval(imgs.detach()))
                del imgs
            attack_imgs = torch.cat(attack_imgs, dim=0).to(self.device)

            # max over real gallery (FaceNet-style best match); small chunks avoid OOM
            psnr_mat = batch_psnr(attack_imgs, real_imgs)
            ssim_mat = batch_ssim(attack_imgs, real_imgs)
            best_psnr, _ = torch.max(psnr_mat, dim=1)
            best_ssim, _ = torch.max(ssim_mat, dim=1)

            mean_psnr = best_psnr.mean().item()
            mean_ssim = best_ssim.mean().item()
            n_attack = int(attack_imgs.shape[0])
            n_real = int(real_imgs.shape[0])

            max_psnr_all.append(best_psnr.cpu())
            max_ssim_all.append(best_ssim.cpu())
            per_target_rows.append(
                [target, mean_psnr, mean_ssim, n_attack, n_real]
            )
            del attack_imgs, real_imgs, psnr_mat, ssim_mat
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            _print_psnr_ssim_progress(
                step, total, target, mean_psnr, mean_ssim, n_attack, n_real, t0
            )

            if rtpt:
                rtpt.step(
                    subtitle=(
                        f"PSNR/SSIM Evaluation step {step + 1} of {total}"
                    )
                )

        max_psnr_all = torch.cat(max_psnr_all, dim=0)
        max_ssim_all = torch.cat(max_ssim_all, dim=0)
        avg_psnr = max_psnr_all.mean().item()
        avg_ssim = max_ssim_all.mean().item()
        print(
            f"[PSNR/SSIM] done in {_format_duration(time.time() - t0)}: "
            f"mean max-PSNR={avg_psnr:.4f}, mean max-SSIM={avg_ssim:.4f}",
            flush=True,
        )
        return avg_psnr, avg_ssim, per_target_rows

    @torch.no_grad()
    def compute_psnr_ssim_from_images(self, imgs, targets, batch_size=64, rtpt=None):
        """Same protocol but attack images are already synthesized [N,C,H,W]."""
        targets = torch.as_tensor(targets).cpu()
        imgs = _to_unit_interval(imgs.detach().cpu())
        target_values = sorted(set(targets.tolist()))
        max_psnr_all = []
        max_ssim_all = []
        per_target_rows = [["target", "mean_max_psnr", "mean_max_ssim", "num_attack", "num_real"]]
        total = len(target_values)
        t0 = time.time()
        print(f"[PSNR/SSIM] start: {total} classes, batch_size={batch_size}", flush=True)

        for step, target in enumerate(target_values):
            mask = targets == target
            attack_imgs = imgs[mask].to(self.device)
            target_subset = SingleClassSubset(self.train_set, target_class=target)

            real_imgs = []
            for x, _y in DataLoader(target_subset, batch_size, shuffle=False):
                real_imgs.append(_to_unit_interval(x))
            real_imgs = torch.cat(real_imgs, dim=0).to(self.device)

            psnr_mat = batch_psnr(attack_imgs, real_imgs)
            ssim_mat = batch_ssim(attack_imgs, real_imgs)
            best_psnr, _ = torch.max(psnr_mat, dim=1)
            best_ssim, _ = torch.max(ssim_mat, dim=1)

            mean_psnr = best_psnr.mean().item()
            mean_ssim = best_ssim.mean().item()
            n_attack = int(attack_imgs.shape[0])
            n_real = int(real_imgs.shape[0])

            max_psnr_all.append(best_psnr.cpu())
            max_ssim_all.append(best_ssim.cpu())
            per_target_rows.append(
                [target, mean_psnr, mean_ssim, n_attack, n_real]
            )
            del attack_imgs, real_imgs, psnr_mat, ssim_mat
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            _print_psnr_ssim_progress(
                step, total, target, mean_psnr, mean_ssim, n_attack, n_real, t0
            )

            if rtpt:
                rtpt.step(
                    subtitle=(
                        f"PSNR/SSIM Evaluation step {step + 1} of {total}"
                    )
                )

        max_psnr_all = torch.cat(max_psnr_all, dim=0)
        max_ssim_all = torch.cat(max_ssim_all, dim=0)
        avg_psnr = max_psnr_all.mean().item()
        avg_ssim = max_ssim_all.mean().item()
        print(
            f"[PSNR/SSIM] done in {_format_duration(time.time() - t0)}: "
            f"mean max-PSNR={avg_psnr:.4f}, mean max-SSIM={avg_ssim:.4f}",
            flush=True,
        )
        return avg_psnr, avg_ssim, per_target_rows
