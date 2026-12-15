"""ASTFD-Net: dual-stream U-Net with gated forensic fusion.

Stream A  RGB frame            -> ImageNet-pretrained ResNet-34 encoder
Stream B  forensic maps (ASTFD) -> small convolutional encoder trained from scratch
Fusion    at every scale a learned gate decides, per pixel and channel, how much
          forensic evidence is injected into the appearance features
Decoder   U-Net decoder with skip connections -> one logit per pixel (at 1/2 scale, upsampled)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ForensicEncoder(nn.Module):
    """Five stages at 1/2 ... 1/32 resolution, mirroring the ResNet pyramid."""

    def __init__(self, cin, widths=(32, 48, 96, 160, 224)):
        super().__init__()
        stages, prev = [], cin
        for width in widths:
            stages.append(nn.Sequential(nn.AvgPool2d(2), conv_block(prev, width)))
            prev = width
        self.stages = nn.ModuleList(stages)
        self.widths = widths

    def forward(self, x):
        out = []
        for stage in self.stages:
            x = stage(x)
            out.append(x)
        return out


class GatedFusion(nn.Module):
    """fused = rgb + gate * projection(forensic), gate in [0, 1] from both streams."""

    def __init__(self, c_rgb, c_for):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(c_for, c_rgb, 1, bias=False), nn.BatchNorm2d(c_rgb))
        self.gate = nn.Sequential(nn.Conv2d(c_rgb + c_for, c_rgb, 1), nn.Sigmoid())

    def forward(self, rgb, forensic):
        return rgb + self.gate(torch.cat([rgb, forensic], 1)) * self.project(forensic)


class ASTFDNet(nn.Module):
    def __init__(self, n_forensic=5, mode='both', pretrained=True):
        """mode: 'both' (proposed), 'rgb' or 'forensic' (ablations)."""
        super().__init__()
        assert mode in ('both', 'rgb', 'forensic')
        self.mode = mode
        net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)          # 64,  1/2
        self.pool = net.maxpool
        self.layers = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])  # 64,128,256,512
        rgb_widths = (64, 64, 128, 256, 512)
        self.forensic = ForensicEncoder(n_forensic)
        self.fusions = nn.ModuleList(GatedFusion(r, f) for r, f in zip(rgb_widths, self.forensic.widths))
        self.forensic_only = nn.ModuleList(
            nn.Conv2d(f, r, 1) for r, f in zip(rgb_widths, self.forensic.widths))
        decoder_widths = (256, 128, 64, 48)
        blocks, prev = [], rgb_widths[-1]
        for skip, width in zip(rgb_widths[-2::-1], decoder_widths):
            blocks.append(conv_block(prev + skip, width))
            prev = width
        self.decoder = nn.ModuleList(blocks)
        self.head = nn.Sequential(conv_block(prev, 32), nn.Conv2d(32, 1, 1))
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(STD).view(1, 3, 1, 1))

    def encode_rgb(self, rgb):
        x = self.stem((rgb - self.mean) / self.std)
        feats = [x]
        x = self.pool(x)
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        return feats

    def forward(self, rgb, forensic, drop_forensic=False):
        """rgb: B,3,H,W in [0,1]; forensic: B,F,H,W in [0,1]; returns logits B,1,H,W."""
        if self.mode == 'forensic':
            feats = [p(f) for p, f in zip(self.forensic_only, self.forensic(forensic))]
        else:
            feats = self.encode_rgb(rgb)
            if self.mode == 'both' and not drop_forensic:
                feats = [fuse(r, f) for fuse, r, f in zip(self.fusions, feats, self.forensic(forensic))]
        x = feats[-1]
        for block, skip in zip(self.decoder, feats[-2::-1]):
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = block(torch.cat([x, skip], 1))
        # Logits are predicted at 1/2 resolution and upsampled: full-resolution
        # convolutions would dominate the cost for no measurable gain in mask quality.
        return F.interpolate(self.head(x).float(), size=rgb.shape[-2:], mode='bilinear', align_corners=False)


def predict(model, rgb, forensic):
    """Full-frame inference with reflect padding to a multiple of 32."""
    h, w = rgb.shape[-2:]
    ph, pw = (-h) % 32, (-w) % 32
    if ph or pw:
        rgb = F.pad(rgb, (0, pw, 0, ph), mode='reflect')
        forensic = F.pad(forensic, (0, pw, 0, ph), mode='reflect')
    return torch.sigmoid(model(rgb, forensic))[..., :h, :w]
