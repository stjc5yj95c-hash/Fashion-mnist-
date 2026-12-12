"""Two compact classifiers with affine inference views and lossless checkpoint packing."""

import lzma
import math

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
        return self._classify(inputs)


def affine_view(images, angle, scale):
    angle = math.radians(angle)
    cosine, sine = math.cos(angle) * scale, math.sin(angle) * scale
    matrix = images.new_tensor(((cosine, -sine, 0), (sine, cosine, 0)))
    poses = matrix.expand(len(images), -1, -1)
    grid = F.affine_grid(poses, images.shape, align_corners=False)
    return F.grid_sample(images, grid, align_corners=False)


class TinyFashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.first = CompactClassifier(num_classes)
        self.second = CompactClassifier(num_classes)

    def load_state_dict(self, state_dict, strict=True):
        if '_kernel_blob' in state_dict:
            state_dict = self._unpack(state_dict)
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

    def _unpack(self, state_dict):
        kernel_bytes = lzma.decompress(bytes(state_dict['_kernel_blob'].cpu().tolist()))
        groups = {
            'kernels': torch.tensor(bytearray(kernel_bytes), dtype=torch.uint8).to(torch.int8),
            'floats': state_dict['_packed_floats'],
            'counts': state_dict['_packed_counts'],
        }
        offsets = dict.fromkeys(groups, 0)
        weights = {'_packed_scales': state_dict['_packed_scales']}
        expected = self.state_dict()
        for name in sorted(expected):
            tensor = expected[name]
            group = 'counts'
            if tensor.is_floating_point():
                group = 'kernels' if tensor.ndim >= 2 else 'floats'
            start = offsets[group]
            stop = start + tensor.numel()
            weights[name] = groups[group][start:stop].reshape(tensor.shape)
            offsets[group] = stop
        if any(offsets[name] != values.numel() for name, values in groups.items()):
            raise ValueError('Packed checkpoint has an invalid tensor length.')
        return weights

    def _paired_scores(self, images):
        inputs = torch.cat((images, images.flip((-1,))))
        first, first_flip = self.first(inputs).chunk(2)
        second, second_flip = self.second(inputs).chunk(2)
        return torch.stack((first + first_flip, second + second_flip))

    def forward(self, inputs):
        if inputs.ndim != 4 or tuple(inputs.shape[1:]) != (1, 28, 28):
            raise ValueError('Expected input shape [N, 1, 28, 28].')
        if self.training:
            return 0.45 * self.first(inputs) + 0.55 * self.second(inputs)

        scores = 4 * self._paired_scores(inputs)
        transformed = torch.zeros_like(scores)
        for rotation, zoom in ((8, 0.08), (12, 0.12)):
            poses = ((-rotation, 1.0), (rotation, 1.0), (0, 1.0 - zoom), (0, 1.0 + zoom))
            group = sum(self._paired_scores(affine_view(inputs, angle, scale)) for angle, scale in poses)
            transformed = transformed + group

        # Normalize view weights, then blend temperature-scaled class probabilities.
        probabilities = ((scores + transformed) / 48).softmax(dim=-1)
        return (0.45 * probabilities[0] + 0.55 * probabilities[1]).clamp_min(1e-30).log()
