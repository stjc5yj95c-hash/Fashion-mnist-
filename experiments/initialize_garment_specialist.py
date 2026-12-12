"""Transfer a trained ten-class CNN to the five commonly confused garment classes."""

import argparse
from pathlib import Path

import torch

from experiments.refine_upper_garments import GARMENTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.source, map_location='cpu', weights_only=True)
    if checkpoint['num_classes'] != 10:
        raise ValueError('A ten-class checkpoint is required.')
    weights = checkpoint['model_state_dict']
    for name in ('classifier.weight', 'classifier.bias'):
        weights[name] = weights[name][list(GARMENTS)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'num_classes': len(GARMENTS), 'model_state_dict': weights, 'source': str(args.source),
                'class_ids': list(GARMENTS)}, args.output)
    print(f'Transferred {args.source} to garment classes {GARMENTS}.', flush=True)


if __name__ == '__main__':
    main()
