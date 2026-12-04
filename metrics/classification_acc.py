import math

import torch
import numpy as np
import cv2
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from torch.utils.data.dataset import TensorDataset
from utils.stylegan import create_image, create_image_from_s_codes, create_image_GMI

from metrics.accuracy import Accuracy, AccuracyTopK


class ClassificationAccuracy():

    def __init__(self, evaluation_network, device='cuda:0'):
        self.evaluation_network = evaluation_network
        self.device = device

    # 替换 metrics/classification_acc.py 中的 edge_enhance_gray

    def edge_enhance_gray(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """灰度 + 边缘增强 (素描风格)，支持 batch 输入 [B, 3, H, W]"""
        device = img_tensor.device
        batch_size = img_tensor.shape[0]
        
        results = []
        for b in range(batch_size):
            img_np = img_tensor[b].permute(1, 2, 0).cpu().numpy()
            img_np = (np.clip(img_np, 0, 1) * 255).astype(np.uint8)
            
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            result = cv2.addWeighted(img_np, 0.3, edges, 0.7, 0)
            
            result_tensor = torch.from_numpy(result.astype(np.float32) / 255.0).permute(2, 0, 1)
            save_image(result_tensor, f'results/edge_enhance_gray_{b}.png')
            results.append(result_tensor)
    
        return torch.stack(results, dim=0).to(device)

    def compute_acc(self,
                    w,
                    targets,
                    G,
                    generator,
                    config,
                    batch_size=64,
                    resize=299,
                    rtpt=None):
        self.evaluation_network.eval()
        self.evaluation_network.to(self.device)
        dataset = TensorDataset(w, targets)
        acc_top1 = Accuracy()
        acc_top5 = AccuracyTopK(k=5)
        predictions = []
        correct_confidences = []
        total_confidences = []
        maximum_confidences = []

        max_iter = math.ceil(len(dataset) / batch_size)
        with torch.no_grad():
            for step, (w_batch, target_batch) in enumerate(
                    DataLoader(dataset, batch_size=batch_size, shuffle=False)):
                w_batch, target_batch = w_batch.to(
                    self.device), target_batch.to(self.device)
                if w_batch.shape[1] == 1 or w_batch.shape[1] == 18: 
                    imgs = create_image(w_batch,
                                    generator,
                                    config.attack_center_crop,
                                    resize=resize,
                                    batch_size=batch_size)
                elif w_batch.shape[1] > 3 and w_batch.shape[1] < 100:
                    imgs = create_image_from_s_codes(w_batch,
                                                G,
                                                config.attack_center_crop,
                                                resize=resize,batch_size=batch_size)
                elif w_batch.shape[1] >= 100:
                    w = G.mapping(w_batch,
                            c=None,
                            truncation_psi=0.7,
                            truncation_cutoff=18)
                    imgs = create_image(w,
                                    generator,
                                    config.attack_center_crop,
                                    resize=resize,
                                    batch_size=batch_size)
                #imgs = self.edge_enhance_gray(imgs)
                imgs = imgs.to(self.device)
                output = self.evaluation_network(imgs)

                acc_top1.update(output, target_batch)
                acc_top5.update(output, target_batch)

                pred = torch.argmax(output, dim=1)
                predictions.append(pred)
                confidences = output.softmax(1)
                target_confidences = torch.gather(confidences, 1,
                                                  target_batch.unsqueeze(1))
                correct_confidences.append(
                    target_confidences[pred == target_batch])
                total_confidences.append(target_confidences)
                maximum_confidences.append(torch.max(confidences, dim=1)[0])

            acc_top1 = acc_top1.compute_metric()
            acc_top5 = acc_top5.compute_metric()
            correct_confidences = torch.cat(correct_confidences, dim=0)
            avg_correct_conf = correct_confidences.mean().cpu().item()
            confidences = torch.cat(total_confidences, dim=0).cpu()
            confidences = torch.flatten(confidences)
            maximum_confidences = torch.cat(maximum_confidences,
                                            dim=0).cpu().tolist()
            avg_total_conf = torch.cat(total_confidences,
                                       dim=0).mean().cpu().item()
            predictions = torch.cat(predictions, dim=0).cpu()

            # Compute class-wise precision
            target_list = targets.cpu().tolist()
            precision_list = [['target', 'mean_conf', 'precision']]
            for t in set(target_list):
                mask = torch.where(targets == t, True, False).cpu()
                conf_masked = confidences[mask]
                precision = torch.sum(predictions[mask] == t) / torch.sum(
                    targets == t)
                precision_list.append(
                    [t, conf_masked.mean().item(),
                     precision.cpu().item()])
            confidences = confidences.tolist()
            predictions = predictions.tolist()

            if rtpt:
                rtpt.step(
                    subtitle=
                    f'Classification Evaluation step {step} of {max_iter}')

        return acc_top1, acc_top5, predictions, avg_correct_conf, avg_total_conf, \
            confidences, maximum_confidences, precision_list