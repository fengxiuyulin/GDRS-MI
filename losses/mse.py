import torch
import torch.nn.functional as F

def mse_loss(input, reg_img):
    
    N = input.numel()  # 像素总数 3×H×W
    mse_loss = (1 / N) * F.mse_loss(input, reg_img, reduction='sum')
    return mse_loss