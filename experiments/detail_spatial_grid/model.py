"""Compact residual CNN with a 3×3 classification grid."""

from torch import nn

from experiments.compact_residual.model import TinyFashionCNN as CompactCNN


class TinyFashionCNN(CompactCNN):
    def __init__(self, num_classes=10):
        super().__init__(num_classes)
        self.features[-1] = nn.AdaptiveAvgPool2d((3, 3))
        self.classifier = nn.Linear(self.classifier.in_features * 9 // 4, num_classes)
