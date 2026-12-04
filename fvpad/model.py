import torch
import torch.nn as nn


class PADEffResBlock(nn.Module):
    """EffRes block adapted for PAD (symmetric 3 x 1 and 1 x 3 depthwise kernels).

    Pointwise squeeze to half the input channels, two depthwise convolutions
    (3 x 1, then 1 x 3), each with batch normalisation and ReLU.
    Downsampling block: 2 x 1 max-pooling after the first depthwise convolution
    and a 1 x 2 convolution with stride (1, 2) after the second, with a strided
    1 x 1 projection on the residual path.
    Non-downsampling block: the last layer is a pointwise convolution.
    """

    def __init__(self, in_channels, out_channels, downsample=False):
        super().__init__()
        mid = in_channels // 2
        self.downsample = downsample
        self.squeeze = nn.Sequential(
            nn.Conv2d(in_channels, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.dw_vertical = nn.Sequential(
            nn.Conv2d(mid, mid, (3, 1), padding=(1, 0), groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.dw_horizontal = nn.Sequential(
            nn.Conv2d(mid, mid, (1, 3), padding=(0, 1), groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        if downsample:
            self.pool = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
            self.expand = nn.Sequential(
                nn.Conv2d(mid, out_channels, (1, 2), stride=(1, 2), bias=False),
                nn.BatchNorm2d(out_channels),
            )
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=2, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.pool = nn.Identity()
            self.expand = nn.Sequential(
                nn.Conv2d(mid, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            self.skip = nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.skip(x)
        out = self.squeeze(x)
        out = self.dw_vertical(out)
        out = self.pool(out)
        out = self.dw_horizontal(out)
        out = self.expand(out)
        return self.act(out + identity)


class FVPADNet(nn.Module):
    """Parameter-efficient PAD network (488,386 parameters).

    Input: 64 x 192 greyscale ROI loaded as a 3-channel tensor.
    Stem: 3 x 3 convolution (64) + BN + ReLU, 2 x 2 max-pooling.
    Eight PAD EffRes blocks (64 -> 128 -> 256 channels).
    Head: adaptive average pooling and a linear layer (256 -> 2).
    """

    def __init__(self, num_classes=2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.blocks = nn.Sequential(
            PADEffResBlock(64, 64),                     # Block 1
            PADEffResBlock(64, 128, downsample=True),   # Block 2
            PADEffResBlock(128, 128),                   # Block 3
            PADEffResBlock(128, 256, downsample=True),  # Block 4
            PADEffResBlock(256, 256),                   # Block 5
            PADEffResBlock(256, 256, downsample=True),  # Block 6
            PADEffResBlock(256, 256),                   # Block 7
            PADEffResBlock(256, 256),                   # Block 8
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = torch.flatten(self.pool(x), 1)
        return self.fc(x)  # logits; softmax gives the class probabilities
