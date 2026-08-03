import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import ResNet


class SpatialAttention3D(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, 1, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm3d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return x * self.sigmoid(self.bn(self.conv(x)))


class MPR_ResNet18_3D(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 1):
        super().__init__()
        self.backbone = ResNet(
            block="basic",
            layers=[2, 2, 2, 2],
            block_inplanes=[64, 128, 256, 512],
            n_input_channels=in_channels,
            conv1_t_size=7,
            conv1_t_stride=2,
        )
        feat_dim = 512
        self.se_block = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(feat_dim, feat_dim // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(feat_dim // 8, feat_dim, 1),
            nn.Sigmoid(),
        )
        self.spatial_attn = SpatialAttention3D(feat_dim)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.drop3d = nn.Dropout3d(0.2)
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x, return_features: bool = False):
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.act(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = x * self.se_block(x)
        x = self.spatial_attn(x)
        x = self.drop3d(x)
        feats = self.pool(x).flatten(1)
        logits = self.fc(feats)
        if return_features:
            return logits, feats
        return logits


class GradCAM3D:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.acts = None
        self.grads = None
        self._fh = target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "acts", o.detach())
        )
        self._bh = target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "grads", go[0].detach())
        )

    def remove(self):
        self._fh.remove()
        self._bh.remove()

    def __call__(self, x: torch.Tensor) -> "np.ndarray":
        self.model.zero_grad()
        score = torch.sigmoid(self.model(x)).sum()
        score.backward()
        weights = self.grads.mean(dim=(2, 3, 4), keepdim=True)
        cam = F.relu((weights * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="trilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam