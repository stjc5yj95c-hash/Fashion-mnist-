"""Initialize the low-rank model from the residual training teacher."""

import argparse
from pathlib import Path

import torch

from experiments.factorized_residual.model import FactorizedConv, TinyFashionCNN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(4)
    teacher = torch.load(args.teacher, map_location='cpu', weights_only=True)['model_state_dict']
    model = TinyFashionCNN()
    destination = model.state_dict()
    for name, module in model.named_modules():
        if not isinstance(module, FactorizedConv):
            continue
        source = teacher[f'{name}.weight'].float()
        rank = module.spatial.out_channels
        left, values, right = torch.linalg.svd(source.flatten(1), full_matrices=False)
        scale = values[:rank].sqrt()
        destination[f'{name}.spatial.weight'] = (right[:rank] * scale[:, None]).reshape_as(module.spatial.weight)
        destination[f'{name}.pointwise.weight'] = (left[:, :rank] * scale).reshape_as(module.pointwise.weight)
    for key in destination.keys() & teacher.keys():
        destination[key] = teacher[key]
    model.load_state_dict(destination)
    with torch.inference_mode():
        assert model.eval()(torch.zeros(2, 1, 28, 28)).isfinite().all()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state_dict': model.state_dict(), 'num_classes': 10, 'source': str(args.teacher)},
               args.output)
    print(f'Initialized {sum(parameter.numel() for parameter in model.parameters()):,} parameters.')


if __name__ == '__main__':
    main()
