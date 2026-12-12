"""Initialize a wider teacher by duplicating channels and dividing their fan-out."""

import argparse
from pathlib import Path

import torch

from experiments.residual_teacher.model import TinyFashionCNN as OriginalCNN
from experiments.wide_residual_teacher.model import TinyFashionCNN as WideCNN


def channels(old, new):
    return torch.arange(new) % old


def widen(source, target):
    if source.shape == target.shape:
        return source
    if source.ndim == 1:
        return source[channels(len(source), len(target))]
    if source.ndim == 4:
        outputs = channels(source.shape[0], target.shape[0])
        inputs = channels(source.shape[1], target.shape[1])
        counts = inputs.bincount(minlength=source.shape[1])
        return source[outputs[:, None], inputs] / counts[inputs][None, :, None, None]
    if source.ndim == 2:
        old_channels = source.shape[1] // 4
        inputs = channels(old_channels, target.shape[1] // 4)
        counts = inputs.bincount(minlength=old_channels)
        spatial = source.reshape(len(source), old_channels, 4)
        return (spatial[:, inputs] / counts[inputs][None, :, None]).reshape_as(target)
    raise ValueError(f'Unexpected weight shape {tuple(source.shape)}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(7991)
    source = torch.load(args.source, map_location='cpu', weights_only=True)['model_state_dict']
    original, wide = OriginalCNN().eval(), WideCNN().eval()
    original.load_state_dict(source)
    expanded = {key: widen(source[key].float(), target).to(target.dtype)
                if target.is_floating_point() else source[key]
                for key, target in wide.state_dict().items()}
    wide.load_state_dict(expanded)
    with torch.inference_mode():
        inputs = torch.rand(4, 1, 28, 28)
        torch.testing.assert_close(wide(inputs), original(inputs), rtol=1e-4, atol=1e-4)
    for name, value in expanded.items():
        if name.endswith('.weight') and value.ndim == 4 and source[name].shape != value.shape:
            value.add_(torch.randn_like(value) * (value.std() * .005))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'num_classes': 10, 'model_state_dict': expanded, 'source': str(args.source)}, args.output)
    print(f'Widened residual teacher to {sum(parameter.numel() for parameter in wide.parameters()):,} parameters.',
          flush=True)


if __name__ == '__main__':
    main()
