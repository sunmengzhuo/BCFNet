from torch.utils.data import Dataset
import pandas as pd
import os
from PIL import Image

# ======================
# 数据集定义
# ======================
class DualModalDataset(Dataset):


    def __init__(self, csv_file, img_dir_a, img_dir_b, transform_tumor=None, transform_fat=None):

        self.df = pd.read_excel(csv_file)
        self.img_dir_a = img_dir_a
        self.img_dir_b = img_dir_b
        self.transform_tumor = transform_tumor
        self.transform_fat = transform_fat

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id, label = row["num"], int(row["Label"])
        path_a = os.path.join(self.img_dir_a, f"{img_id}.png")
        path_b = os.path.join(self.img_dir_b, f"{img_id}.png")

        img_a = Image.open(path_a).convert("RGB")
        img_b = Image.open(path_b).convert("RGB")

        if self.transform_tumor:
            img_a = self.transform_tumor(img_a)
        if self.transform_fat:
            img_b = self.transform_fat(img_b)

        return img_a, img_b, label