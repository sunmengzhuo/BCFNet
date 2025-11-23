import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from utils.Datasets import DualModalDataset
from sklearn.metrics import accuracy_score, roc_auc_score
from models.BCFNet import BCFNetwork
from utils.losses import prototype_alignment_loss, info_nce_loss, modality_discriminator_loss





# ======================
# 训练与验证函数
# ======================
def train_one_epoch(model, loader, optimizer, device, epoch, lambda_grl=0.5):
    model.train()
    total_loss, total_ce, total_align, total_contrast, total_disc = 0, 0, 0, 0, 0
    y_true, y_pred = [], []

    for img_a, img_b, labels in loader:
        img_a, img_b, labels = img_a.to(device), img_b.to(device), labels.to(device)

        outputs = model(img_a, img_b, grl_lambda=lambda_grl)
        logits = outputs["logits"]

        # 各种损失
        loss_ce = F.cross_entropy(logits, labels)
        loss_align = prototype_alignment_loss(outputs["proto_sim_a"], outputs["proto_sim_b"])
        loss_contrast = info_nce_loss(outputs["feat_a"], outputs["feat_b"])
        loss_disc = modality_discriminator_loss(outputs["modality_logits"]) if outputs[
                                                                                   "modality_logits"] is not None else 0.0

        loss = loss_ce + 0.5 * loss_align + 0.5 * loss_contrast + 0.1 * loss_disc

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_ce += loss_ce.item()
        total_align += loss_align.item()
        total_contrast += loss_contrast.item()
        if isinstance(loss_disc, torch.Tensor):
            total_disc += loss_disc.item()

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy())

    acc = accuracy_score(y_true, (torch.tensor(y_pred) > 0.5).int())
    auc = roc_auc_score(y_true, y_pred)
    return total_loss / len(loader), acc, auc


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_loss = 0
    y_true, y_pred = [], []

    for img_a, img_b, labels in loader:
        img_a, img_b, labels = img_a.to(device), img_b.to(device), labels.to(device)

        outputs = model(img_a, img_b, grl_lambda=0.0)
        logits = outputs["logits"]

        loss = F.cross_entropy(logits, labels)
        total_loss += loss.item()

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())

    acc = accuracy_score(y_true, (torch.tensor(y_pred) > 0.5).int())
    auc = roc_auc_score(y_true, y_pred)
    return total_loss / len(loader), acc, auc


# ======================
# 主函数
# ======================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_excel", default="./data/tumor/train.xlsx", type=str)
    parser.add_argument("--valid_excel", default="./data/tumor/valid.xlsx", type=str)
    parser.add_argument("--img_dir_train_tumor", default="./data/tumor/train", type=str)
    parser.add_argument("--img_dir_train_fat", default="./data/fat/train", type=str)
    parser.add_argument("--img_dir_valid_tumor", default="./data/tumor/valid", type=str)
    parser.add_argument("--img_dir_valid_fat", default="./data/fat/valid", type=str)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--num_classes", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default="checkpoints")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    transform_tumor = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.22528623, 0.22528623, 0.22528623],
                             std=[0.30919203, 0.30919203, 0.30919203])
    ])

    transform_fat = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.23261036, 0.23261036, 0.23261036],
                             std=[0.31070212, 0.31070212, 0.31070212])
    ])

    train_set = DualModalDataset(args.train_excel, args.img_dir_train_tumor, args.img_dir_train_fat, transform_tumor, transform_fat)
    val_set = DualModalDataset(args.valid_excel, args.img_dir_valid_tumor, args.img_dir_valid_fat, transform_tumor, transform_fat)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BCFNetwork(num_classes=args.num_classes,
                       hidden_channels=256,
                       protos_per_class=3,
                       proto_dim=256,
                       use_grl=True).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_auc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, train_auc = train_one_epoch(model, train_loader, optimizer, device, epoch)
        val_loss, val_acc, val_auc = validate(model, val_loader, device)

        print(f"Epoch {epoch:03d} | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, AUC: {train_auc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, AUC: {val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), os.path.join(args.out_dir, f"best_weight.pth"))
            print(f"✅ Saved best model (AUC={best_auc:.4f})")

    print("Training Finished!")


if __name__ == "__main__":
    main()
