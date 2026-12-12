"""Two compact classifiers and a head for visually similar garments."""

import lzma
import math

import torch
from torch import nn
from torch.nn import functional as F


GARMENT_CLASSES = (0, 2, 3, 4, 6)


class GarmentHead(nn.Sequential):
    def __init__(self):
        super().__init__(nn.LayerNorm(1024), nn.Linear(1024, 64), nn.GELU(), nn.Dropout(.25),
                         nn.Linear(64, len(GARMENT_CLASSES)))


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
        self.first_weight = 0.45
        self.temperatures = (2.0, 2.0)
        self.garment_head = None

    def load_state_dict(self, state_dict, strict=True):
        state_dict = dict(state_dict)
        head_state = state_dict.pop('_garment_head', None)
        head_config = state_dict.pop('_garment_config', None)
        self.garment_head = None
        if (head_state is None) != (head_config is None):
            raise ValueError('Garment head weights and configuration must both be present.')
        configuration = state_dict.pop('_fusion_config', (0.45, 2.0, 2.0))
        if '_kernel_blob' in state_dict:
            state_dict = self._unpack(state_dict)
        if '_packed_scales' in state_dict:
            scales = state_dict.pop('_packed_scales')
            offset = 0
            for name in sorted(state_dict):
                tensor = state_dict[name]
                if tensor.dtype == torch.int8:
                    channels = tensor.shape[0]
                    scale = scales[offset:offset + channels]
                    shape = (channels,) + (1,) * (tensor.ndim - 1)
                    state_dict[name] = tensor.float() * scale.reshape(shape)
                    offset += channels
            if offset != scales.numel():
                raise ValueError('Packed checkpoint has an invalid number of scales.')
        result = super().load_state_dict(state_dict, strict=strict)
        self.first_weight, *self.temperatures = configuration
        if head_state is not None:
            head = GarmentHead()
            head.load_state_dict(head_state, strict=strict)
            self.garment_head = head.to(next(self.first.parameters()).device).train(self.training)
            self.garment_weight = float(head_config['weight'])
            self.garment_temperature = float(head_config['temperature'])
        return result

    @staticmethod
    def _unpack_auxiliary(state_dict):
        raw = lzma.decompress(bytes(state_dict['_aux_blob'].cpu().tolist()))
        payload = torch.tensor(bytearray(raw), dtype=torch.uint8)
        fields = (
            ('_packed_floats', torch.float16, 2),
            ('_packed_counts', torch.int64, 8),
            ('_packed_scales', torch.float32, 4),
        )
        result = {}
        start = 0
        for (name, dtype, width), count in zip(fields, state_dict['_aux_lengths']):
            stop = start + width * count
            bytes_per_value = payload[start:stop].reshape(width, count).T.contiguous()
            result[name] = bytes_per_value.view(dtype).reshape(-1)
            start = stop
        if len(result) != len(fields) or start != payload.numel():
            raise ValueError('Packed checkpoint has an invalid auxiliary payload.')
        return result

    def _unpack(self, state_dict):
        if '_aux_blob' in state_dict:
            state_dict = {**state_dict, **self._unpack_auxiliary(state_dict)}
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

    def _refine_garments(self, probabilities, images):
        class_ids = torch.tensor(GARMENT_CLASSES, device=images.device)
        leading = probabilities.topk(2, dim=1).indices
        eligible = (leading[:, :, None] == class_ids).any(2).all(1)
        if not eligible.any():
            return probabilities

        selected = images[eligible]
        paired = torch.cat((selected, selected.flip((-1,))))
        features = []
        for branch in (self.first, self.second):
            original, flipped = branch.features(paired).flatten(1).chunk(2)
            features.append((original + flipped) * .5)
        head_scores = self.garment_head(torch.cat(features, dim=1))
        refined = (head_scores / self.garment_temperature).softmax(dim=1)
        rows = eligible.nonzero(as_tuple=True)[0]
        group = probabilities[rows[:, None], class_ids]
        group_mass = group.sum(dim=1, keepdim=True)
        probabilities[rows[:, None], class_ids] = torch.lerp(group, group_mass * refined, self.garment_weight)
        return probabilities

    def forward(self, inputs):
        if inputs.ndim != 4 or tuple(inputs.shape[1:]) != (1, 28, 28):
            raise ValueError('Expected input shape [N, 1, 28, 28].')
        if self.training:
            return self.first_weight * self.first(inputs) + (1 - self.first_weight) * self.second(inputs)

        scores = 4 * self._paired_scores(inputs)
        transformed = torch.zeros_like(scores)
        for rotation, zoom in ((8, 0.08), (12, 0.12)):
            poses = ((-rotation, 1.0), (rotation, 1.0), (0, 1.0 - zoom), (0, 1.0 + zoom))
            group = sum(self._paired_scores(affine_view(inputs, angle, scale)) for angle, scale in poses)
            transformed = transformed + group

        scores = (scores + transformed) / 24
        first = (scores[0] / self.temperatures[0]).softmax(dim=-1)
        second = (scores[1] / self.temperatures[1]).softmax(dim=-1)
        probabilities = self.first_weight * first + (1 - self.first_weight) * second
        if self.garment_head is not None:
            probabilities = self._refine_garments(probabilities, inputs)
        return probabilities.clamp_min(1e-30).log()
