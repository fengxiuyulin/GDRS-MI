from losses.poincare import poincare_loss
from losses.arcface_loss import arcface_loss
from losses.poincare_tah import poincare_loss_logits_safe
from losses.mse import mse_loss
import math
import time
import matplotlib.pyplot as plt
from utils import StyleSpaceBasisUtils
import wandb
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
import pandas as pd
import cv2
import os
import torch.nn.functional as F
from losses.label_smoothing import CrossEntropyLoss
from torchvision.utils import save_image, make_grid
from utils.S_Space_Injector import S_Space_Injector
from utils.stylegan import create_image, create_image_from_transformation
from utils.optimization_utils import optimization_utils
from utils.StyleSpaceBasisUtils import StyleSpaceBasisUtils
from utils.datasets import FaceScrub, CelebA1000, StanfordDogs
from local_datasets.custom_subset import SingleClassSubset
from utils.StyleSpaceBasisUtils import StyleSpaceBasisUtils
import time
from tqdm import tqdm
import lpips
from utils.experiment import Experiment
from utils.maskAdam import MaskedAdam
from utils.stylegan import project_onto_l1_ball
from utils.WSpaceTSNEVisualizer import WSpaceTSNEVisualizer

class Optimization_S():
    TORGB_LAYER_INDICES = (1, 4, 7, 10, 13, 16, 19, 22, 25)

    def __init__(self, target_model, synthesis, discriminator, transformations, num_ws, config, w_avg):
        self.synthesis = synthesis
        self.target = target_model
        self.discriminator = discriminator
        self.config = config
        self.transformations = transformations
        self.discriminator_weight = self.config.attack['discriminator_loss_weight']
        self.mse_loss_weight = self.config.attack['mse_loss_weight']
        self.num_ws = num_ws
        self.clip = config.attack['clip']
        self.seed = config.seed
        self.img_size = 224
        self.energy_ratio=None  
        self.init_codes = None

    def _is_torgb_layer(self, layer_idx):
        return layer_idx in self.TORGB_LAYER_INDICES


    @torch.no_grad()
    def _zero_torgb_entries(self, tensor_list, layer_indices):
        for idx, layer_idx in enumerate(layer_indices):
            if self._is_torgb_layer(layer_idx):
                tensor_list[idx].zero_()
                #tensor_list[idx].fill_(1.0)

    def optimize(self, G,w_batch, targets_batch, num_epochs):
        w_batch_backup = self.optimize_sparse_style_space(G, w_batch, targets_batch, self.num_ws,num_epochs)
        return w_batch_backup.detach() 
    
    def optimize_sparse_style_space(self, G, w_batch, targets_batch, num_ws, sparsity_steps):
        # ================= 1. 初始 S 捕获 =================
        injector = S_Space_Injector(G)
        injector.register()
        w_expanded = torch.repeat_interleave(w_batch, repeats=num_ws, dim=1)
        with torch.no_grad():
            _ = G.synthesis(w_expanded, force_fp32=True, noise_mode='const')
        captured_s_codes = [injector.captured_s_codes[i] for i in range(injector.num_layers)]
        print(f"captured_s_codes.shape: {len(captured_s_codes)},{captured_s_codes[0].shape}")
        self.init_codes = [captured_s_codes[i].detach().clone() for i in range(len(captured_s_codes))]
        injector.remove()
        # ================= 2. 参数分离 =================
        full_s_codes = []
        optim_s_codes = []
        optim_layer_indices = []
        for i, s in enumerate(captured_s_codes):
            optim_layer_indices.append(i)
            s_param = s.detach().clone()
            s_param.requires_grad = True
            optim_s_codes.append(s_param)
            full_s_codes.append(s_param)
        cfg = self.config.attack
        base_lr = cfg['base_lr']
        end_lr  = cfg['end_lr']
        energy_ratio = self.energy_ratio
        mask_interval = cfg.get('mask_update_interval', 1)
        grad_ema_decay = cfg.get('grad_ema_decay', 0.0)
        use_ema = (grad_ema_decay > 1e-6)  # 真正的 EMA 开关

        optimizer = MaskedAdam(
            optim_s_codes,
            lr=base_lr,
            betas=(0.1, 0.1),
            scale_high=cfg['scale_high'],   # mask=1
            scale_low=cfg['scale_low']    # mask=0
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=sparsity_steps, eta_min=end_lr
        )

        # 仅在需要时分配 EMA 缓冲区
        grad_energy_ema = [torch.zeros_like(s) for s in optim_s_codes] if use_ema else None

        current_mask_list = None
        injector.register()
        # ================= 3. 攻击循环 =================
        try:
            for step in range(sparsity_steps):
                injector.set_s_codes(full_s_codes)
                img_gen = G.synthesis(w_expanded, noise_mode='const', force_fp32=True)

                # compute discriminator loss
                if self.discriminator_weight > 0:
                    discriminator_loss = self.compute_discriminator_loss(
                        img_gen)
                else:
                    discriminator_loss = torch.tensor(0.0)

                if self.clip:
                    img_gen = self.clip_images(img_gen)
                if self.transformations:
                    img_gen = self.transformations(img_gen)
                 
                if self.mse_loss_weight > 0 and self.img_avg is not None:
                    loss_mse = mse_loss(img_gen, self.img_avg)
                else:
                    loss_mse = torch.tensor(0.0)
                
                logits = self.target(img_gen)
                if cfg['losstype'] == 0:
                     
                    target_loss = poincare_loss(logits, targets_batch).mean()+discriminator_loss+loss_mse*self.mse_loss_weight
                elif cfg['losstype'] == 1:
                    criterion = nn.CrossEntropyLoss()
                    target_loss = criterion(logits, targets_batch)
                elif cfg['losstype'] == 2:
                    target_loss = arcface_loss(logits, targets_batch)
                else:
                    raise ValueError(f"Invalid loss type: {cfg['losstype']}")


                #for i in [1,4,7,10,13,16,19,22,25]:  # 最后3层 = to_rgb 层
                   #loss_torgb += ((full_s_codes[i] - self.init_codes[i]) ** 2).mean()

                self.img_avg = img_gen.detach().clone()
                optimizer.zero_grad()
                loss = target_loss + discriminator_loss * self.discriminator_weight  
                loss.backward()
                #torgb_grad_scale = self._balance_torgb_grads(full_s_codes, torgb_update_ratio)
                # ---- 稀疏 Mask 计算（无梯度环境）----
                with torch.no_grad():
                    if use_ema:
                        # 真 EMA：历史累积
                        for idx, s_param in enumerate(optim_s_codes):
                            if s_param.grad is not None and not self._is_torgb_layer(optim_layer_indices[idx]):
                                grad_energy_ema[idx].mul_(grad_ema_decay).add_(
                                    s_param.grad.abs(), alpha=1.0 - grad_ema_decay
                                )
                            if self._is_torgb_layer(optim_layer_indices[idx]):
                                grad_energy_ema[idx].zero_()
                        grad_source = grad_energy_ema
                    else:
                        # 无 EMA：直接复用当前梯度，零额外内存/计算开销
                        grad_source = [
                            (s_param.grad).abs() if s_param.grad is not None else torch.zeros_like(s_param)
                            for s_param in optim_s_codes
                        ]
                        self._zero_torgb_entries(grad_source, optim_layer_indices)
                        
                    # 按间隔更新 mask（首次或到达间隔时）
                    if current_mask_list is None or (step % mask_interval == 0):
                        #for i in range(10):
                        current_mask_list, _=optimization_utils.get_layer_filtered_mask_topk(grad_source, energy_ratio=energy_ratio, random=False)
                        
                        self._zero_torgb_entries(current_mask_list, optim_layer_indices)
                        if use_ema and mask_interval > 1:
                            for buf in grad_energy_ema:
                                buf.zero_()
                        # 应用 mask
                        optimizer.set_mask_list(current_mask_list)

                optimizer.step()
                scheduler.step()
                # ---- 日志：只在打印时做 GPU 同步，避免每步阻塞 ----
                if step % 1 == 0:
                    with torch.no_grad():
                        confidences = logits.softmax(dim=1).gather(1, targets_batch.unsqueeze(1))
                        mean_conf = confidences.mean().item()  # 同步点仅在此处触发
                    lr_now = optimizer.param_groups[0]['lr']
                    print(f"  Step {step:03d}: TargetLoss={target_loss.item():.4f} | DiscriminatorLoss={discriminator_loss.item():.4f} | "
                        f"TotalLoss={loss.item():.4f} | "
                        f"Score={mean_conf:.2f} | LR={lr_now:.4f} | "
                        #f"ToRGBRatio={torgb_update_ratio:.3f} | ToRGBGradScale={torgb_grad_scale:.3f} | ToRGBDriftScale={torgb_drift_scale:.3f} | "
                        f"MaskUpd={step % mask_interval == 0}")
                if step in [9,19,29,39,49] and cfg['gradient_map']:
                    self.batach_list[step] = optimization_utils.transform_s_code_2tensor(full_s_codes).detach().clone()
                #img_gen_norm = (img_gen + 1.0) / 2.0
                #save_image(img_gen_norm, f"results/P1_attacks/img_gen_step{step+20}_pred{mean_conf:.2f}.png")

        finally:
            #experiment.interpolate_s_space(G,injector,w_expanded,self.first_s_codes,full_s_codes,num_steps=,output_dir=f"results/interpolation")
            injector.remove()
            print("Hooks removed.")
        padded_batch = optimization_utils.transform_s_code_2tensor(full_s_codes)
        return padded_batch

    def synthesize(self, w, num_ws):
        if w.shape[1] == 1:
            w_expanded = torch.repeat_interleave(w,
                                                 repeats=num_ws,
                                                 dim=1)
            imgs = self.synthesis(w_expanded,
                                  noise_mode='const',
                                  force_fp32=True)
        else:
            imgs = self.synthesis(w, noise_mode='const', force_fp32=True)
        return imgs

    def clip_images(self, imgs):
        lower_limit = torch.tensor(-1.0).float().to(imgs.device)
        upper_limit = torch.tensor(1.0).float().to(imgs.device)
        imgs = torch.where(imgs > upper_limit, upper_limit, imgs)
        imgs = torch.where(imgs < lower_limit, lower_limit, imgs)
        return imgs

    def compute_discriminator_loss(self, imgs):
        discriminator_logits = self.discriminator(imgs, None)
        discriminator_loss = nn.functional.softplus(
            -discriminator_logits).mean()
        return discriminator_loss
