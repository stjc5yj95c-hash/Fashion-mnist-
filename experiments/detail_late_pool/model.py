"""Compact residual CNN that delays the first spatial downsampling."""

from torch import nn

from experiments.compact_residual.model import TinyFashionCNN as CompactCNN


class TinyFashionCNN(CompactCNN):
    def __init__(self, num_classes=10):
        super().__init__(num_classes)
        layers = list(self.features.children())
        first_downsample, first_80_channel_block = layers[5], layers[8]
        first_downsample.stride = (1, 1)
        # Run the first 80-channel block at 28×28, then restore the usual 14×14 grid.
        layers[8] = nn.Sequential(first_80_channel_block, nn.AvgPool2d(2))
        self.features = nn.Sequential(*layers)
