import torch
import torch.nn.functional as F

def prototype_alignment_loss(sim_a, sim_b):
    # 简单示例，MSE
    if sim_a is None or sim_b is None:
        return torch.tensor(0.0, device=sim_a.device if sim_a is not None else 'cpu')
    return F.mse_loss(sim_a, sim_b)

def info_nce_loss(feat_a, feat_b, temperature=0.07):
    # 简单 InfoNCE 对比损失
    B = feat_a.size(0)
    feat_a = F.normalize(feat_a.view(B, -1), dim=1)
    feat_b = F.normalize(feat_b.view(B, -1), dim=1)
    logits = torch.matmul(feat_a, feat_b.t()) / temperature
    labels = torch.arange(B, device=feat_a.device)
    return F.cross_entropy(logits, labels)

def modality_discriminator_loss(mod_logits, labels=None):
    if mod_logits is None:
        return torch.tensor(0.0)
    # 假设我们用0,1伪标签，可根据需求修改
    if labels is None:
        B = mod_logits.size(0)
        labels = torch.randint(0, 2, (B,), device=mod_logits.device)
    return F.cross_entropy(mod_logits, labels)
