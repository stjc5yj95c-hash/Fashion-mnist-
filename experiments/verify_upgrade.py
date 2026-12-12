"""Reload a staged model and measure train or validation accuracy."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch

from dataset import FashionNPZDataset


@torch.inference_mode()
def score(model, split, batch_size):
    dataset = FashionNPZDataset(Path('data') / f'{split}.npz')
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    predictions = []
    labels = torch.from_numpy(dataset.labels)
    for images, _ in loader:
        output = model(images.cuda())
        if output.shape != (len(images), 10):
            raise ValueError(f'Invalid output shape {list(output.shape)}.')
        predictions.append(output.argmax(1).cpu())
    correct = torch.cat(predictions).eq(labels)
    return {'correct': int(correct.sum()), 'samples': len(labels), 'batch_size': batch_size,
            'accuracy': float(correct.double().mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate-dir', type=Path, required=True)
    parser.add_argument('--splits', nargs='+', choices=('train', 'val'), default=('val',))
    parser.add_argument('--expected-val', type=int)
    args = parser.parse_args()
    if args.expected_val is not None and 'val' not in args.splits:
        parser.error('--expected-val requires validation in --splits.')
    torch.set_num_threads(4)

    model_path = args.candidate_dir / 'model.py'
    checkpoint_path = args.candidate_dir / 'best_model.pt'
    size = checkpoint_path.stat().st_size
    if size >= 500_000:
        raise ValueError(f'Candidate is {size:,} bytes and must be strictly under 500,000.')
    spec = importlib.util.spec_from_file_location('staged_model', model_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model = module.TinyFashionCNN(num_classes=checkpoint.get('num_classes', 10))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.cuda().eval()
    report = {
        'checkpoint_bytes': size,
        'checkpoint_sha256': hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    for split in args.splits:
        result = score(model, split, batch_size=8 if split == 'val' else 128)
        report[split] = result
        print(f"{split}: {result['correct']}/{result['samples']} ({result['accuracy']:.4%})", flush=True)
    label = '_'.join(args.splits)
    (args.candidate_dir / f'verification_{label}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if args.expected_val is not None and report['val']['correct'] != args.expected_val:
        raise ValueError('Validation result differed after reloading the packaged model.')


if __name__ == '__main__':
    main()
