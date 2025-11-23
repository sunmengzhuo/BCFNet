import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnext50_32x4d
from torch.autograd import Function


class ReverseLayerF(Function):


    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):

        return grad_output.neg() * ctx.lambda_, None


class BCFModule(nn.Module):


    def __init__(self, hidden_channels):
        super(BCFModule, self).__init__()
        self.hidden_channels = hidden_channels
        self.P1 = nn.Parameter(torch.randn(1, hidden_channels, 1, 1))
        self.P2 = nn.Parameter(torch.randn(1, hidden_channels, 1, 1))

        self.gate_conv = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1)

    def forward(self, x1, x2):

        B, C, H, W = x1.size()

        P1 = self.P1.expand(B, -1, -1, -1)  # [B, C, 1, 1]
        P2 = self.P2.expand(B, -1, -1, -1)  # [B, C, 1, 1]

        attn_scores_1 = torch.sum(P1 * x2, dim=1, keepdim=True)
        attn_scores_2 = torch.sum(P2 * x1, dim=1, keepdim=True)

        attn_weights_1 = F.softmax(attn_scores_1.view(B, -1), dim=1)
        attn_weights_2 = F.softmax(attn_scores_2.view(B, -1), dim=1)

        feat2_flat = x2.view(B, C, -1)
        feat1_flat = x1.view(B, C, -1)

        comp1_to_2 = torch.einsum('bcn,bn->bc', feat2_flat, attn_weights_1)
        comp2_to_1 = torch.einsum('bcn,bn->bc', feat1_flat, attn_weights_2)

        comp1_to_2 = comp1_to_2.view(B, C, 1, 1)
        comp2_to_1 = comp2_to_1.view(B, C, 1, 1)

        gate1 = torch.sigmoid(self.gate_conv(comp2_to_1))  # [B, C, 1, 1]
        gate2 = torch.sigmoid(self.gate_conv(comp1_to_2))  # [B, C, 1, 1]
        # 调制原始特征（通过广播匹配空间维度）
        x1_mod = x1 * gate1  # [B, C, H, W]
        x2_mod = x2 * gate2  # [B, C, H, W]

        # 第5步：拼接融合特征
        fused = torch.cat([x1_mod, x2_mod], dim=1)  # [B, 2*C, H, W]
        return fused


class BCFNetwork(nn.Module):
    def __init__(self, num_classes, hidden_channels=256, protos_per_class=3, proto_dim=256, use_grl=True):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.use_grl = use_grl

        backbone1 = resnext50_32x4d(pretrained=False)
        backbone2 = resnext50_32x4d(pretrained=False)
        self.backbone1 = nn.Sequential(*list(backbone1.children())[:-2])
        self.backbone2 = nn.Sequential(*list(backbone2.children())[:-2])
        self.conv1 = nn.Conv2d(2048, hidden_channels, kernel_size=1)
        self.conv2 = nn.Conv2d(2048, hidden_channels, kernel_size=1)
        self.bcf = BCFModule(hidden_channels)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(2 * hidden_channels, num_classes)

        self.protos_per_class = protos_per_class
        self.proto_dim = proto_dim
        self.num_classes = num_classes
        self.prototype_vectors = nn.Parameter(
            torch.randn(num_classes * protos_per_class, proto_dim)
        )

        if use_grl:
            self.modality_classifier = nn.Linear(hidden_channels, 2)

    def forward(self, img1, img2, grl_lambda=0.5):
        # Backbone + Conv1x1
        feat_a = self.conv1(self.backbone1(img1))  # [B, C, H, W]
        feat_b = self.conv2(self.backbone2(img2))  # [B, C, H, W]

        fused = self.bcf(feat_a, feat_b)
        pooled = self.avgpool(fused).view(fused.size(0), -1)
        logits = self.classifier(pooled)

        proto_sim_a = F.cosine_similarity(
            feat_a.mean(dim=[2, 3], keepdim=True).view(feat_a.size(0), -1).unsqueeze(1),
            self.prototype_vectors.unsqueeze(0),
            dim=-1
        )
        proto_sim_b = F.cosine_similarity(
            feat_b.mean(dim=[2, 3], keepdim=True).view(feat_b.size(0), -1).unsqueeze(1),
            self.prototype_vectors.unsqueeze(0),
            dim=-1
        )

        modality_logits = None
        if self.use_grl:
            feat_avg = (feat_a.mean(dim=[2, 3]) + feat_b.mean(dim=[2, 3])) / 2
            if grl_lambda > 0:
                reverse_feat = ReverseLayerF.apply(feat_avg, grl_lambda)
            else:
                reverse_feat = feat_avg
            modality_logits = self.modality_classifier(reverse_feat)

        return {
            "logits": logits,
            "feat_a": feat_a,
            "feat_b": feat_b,
            "proto_sim_a": proto_sim_a,
            "proto_sim_b": proto_sim_b,
            "modality_logits": modality_logits
        }
