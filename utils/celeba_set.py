from torchvision import datasets
import os


class CelebAPNG(datasets.CelebA):
    def __init__(self, root, split="train", target_type="attr", transform=None, download=False):
        # 1. 调用父类初始化 (它会读取 txt 文件，加载所有 .jpg 文件名)
        super().__init__(root, split=split, target_type=target_type, transform=transform, download=download)
        
        # 2. 【关键步骤】强行修改文件名列表
        # 将读取到的 "000001.jpg" 全部替换为 "000001.png"
        self.filename = [name.replace(".jpg", ".png") for name in self.filename]

    def _check_integrity(self):
        # 3. 绕过完整性检查
        return True