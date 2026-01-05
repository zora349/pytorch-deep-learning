import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------
# Basic residual block (CIFAR-style)
# -------------------------
class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)

        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(identity)

        out = out + identity
        out = F.relu(out, inplace=True)
        return out


def _make_layer(in_ch, out_ch, num_blocks, stride_first):
    layers = [BasicBlock(in_ch, out_ch, stride=stride_first)]
    for _ in range(1, num_blocks):
        layers.append(BasicBlock(out_ch, out_ch, stride=1))
    return nn.Sequential(*layers)


class CIFARResNet(nn.Module):
    """
    CIFAR-friendly ResNet.
    - 3x3 stem, stride=1
    - no maxpool
    - global average pooling
    """
    def __init__(self, layers, num_classes=10, base_width=16):
        super().__init__()
        w1, w2, w3, w4 = base_width, base_width*2, base_width*4, base_width*8

        self.stem = nn.Sequential(
            nn.Conv2d(3, w1, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(w1),
            nn.ReLU(inplace=True),
        )

        self.layer1 = _make_layer(w1, w1, layers[0], stride_first=1)
        self.layer2 = _make_layer(w1, w2, layers[1], stride_first=2)
        self.layer3 = _make_layer(w2, w3, layers[2], stride_first=2)
        self.layer4 = _make_layer(w3, w4, layers[3], stride_first=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc   = nn.Linear(w4, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ResNet variants for CIFAR
def resnet9(num_classes=10, base_width=16):
    # blocks per stage: [1,1,1,1] -> total 4 blocks (very light)
    return CIFARResNet([1, 1, 1, 1], num_classes=num_classes, base_width=base_width)

def resnet14(num_classes=10, base_width=16):
    # blocks per stage: [2,2,1,1] -> total 6 blocks (still light)
    return CIFARResNet([2, 2, 1, 1], num_classes=num_classes, base_width=base_width)

def resnet18_cifar(num_classes=10, base_width=16):
    # blocks per stage: [2,2,2,2] -> total 8 blocks (classic depth, still CIFAR-friendly)
    return CIFARResNet([2, 2, 2, 2], num_classes=num_classes, base_width=base_width)

