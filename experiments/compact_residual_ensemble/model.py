"""Two compact classifiers with a shared, compressed checkpoint format."""

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels, expanded_channels, attention=False):
        super().__init__()
        self.expand = nn.Sequential(
            nn.Conv2d(channels, expanded_channels, 1, bias=False),
            nn.BatchNorm2d(expanded_channels),
            nn.SiLU(inplace=True),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(expanded_channels, expanded_channels, 3, padding=1,
                      groups=expanded_channels, bias=False),
            nn.BatchNorm2d(expanded_channels),
            nn.SiLU(inplace=True),
        )
        self.attention = None
        if attention:
            squeezed = expanded_channels // 8
            self.attention = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(expanded_channels, squeezed, 1),
                nn.SiLU(inplace=True),
                nn.Conv2d(squeezed, expanded_channels, 1),
                nn.Sigmoid(),
            )
        self.project = nn.Sequential(
            nn.Conv2d(expanded_channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, inputs):
        features = self.spatial(self.expand(inputs))
        if self.attention is not None:
            features = features * self.attention(features)
        return inputs + self.project(features)


class CompactClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            ResidualBlock(32, 48),
            ResidualBlock(32, 48),
            nn.Conv2d(32, 80, 3, stride=2, padding=1, groups=2, bias=False),
            nn.BatchNorm2d(80),
            nn.SiLU(inplace=True),
            ResidualBlock(80, 96),
            ResidualBlock(80, 96),
            ResidualBlock(80, 96),
            nn.Conv2d(80, 128, 3, stride=2, padding=1, groups=4, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            ResidualBlock(128, 128, attention=True),
            ResidualBlock(128, 128, attention=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Linear(128 * 2 * 2, num_classes)

    def _classify(self, inputs):
        return self.classifier(torch.flatten(self.features(inputs), 1))

    def forward(self, inputs):
        if inputs.ndim != 4 or tuple(inputs.shape[1:]) != (1, 28, 28):
            raise ValueError('Expected input shape [N, 1, 28, 28].')
        scores = self._classify(inputs)
        if self.training:
            return scores
        combined = 2 * (scores + self._classify(inputs.flip((3,))))
        padded = F.pad(inputs, (1, 1, 1, 1))
        for row, col in ((0, 1), (2, 1), (1, 0), (1, 2)):
            view = padded[:, :, row:row + 28, col:col + 28]
            combined = combined + self._classify(view) + self._classify(view.flip((3,)))
        return combined / 12


class TinyFashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.first = CompactClassifier(num_classes)
        self.second = CompactClassifier(num_classes)

    def load_state_dict(self, state_dict, strict=True):
        if '_packed_scales' not in state_dict:
            return super().load_state_dict(state_dict, strict=strict)

        weights = dict(state_dict)
        scales = weights.pop('_packed_scales')
        offset = 0
        for name in sorted(weights):
            tensor = weights[name]
            if tensor.dtype == torch.int8:
                channels = tensor.shape[0]
                scale = scales[offset:offset + channels]
                shape = (channels,) + (1,) * (tensor.ndim - 1)
                weights[name] = tensor.float() * scale.reshape(shape)
                offset += channels
        if offset != scales.numel():
            raise ValueError('Packed checkpoint has an invalid number of scales.')
        return super().load_state_dict(weights, strict=strict)

    def forward(self, inputs):
        return (self.first(inputs) + self.second(inputs)) * 0.5
