"""Precompute ensemble targets for the official training split."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from train_augmented import build_model, read_split


TEACHERS = (
    ('residual_teacher', 'residual-teacher-99'),
    ('compact_residual', 'compact-residual-augmented'),
    ('compact_residual', 'compact-residual-distilled-99'),
    ('detail_late_pool', 'research-detail-full'),
)


@torch.inference_mode()
def predict(model, images, temperature):
    probabilities = []
    for batch in images.split(192):
        original = batch.float() / 255
        paired = torch.cat((original, original.flip((-1,))))
        first, flipped = model(paired.contiguous(memory_format=torch.channels_last)).chunk(2)
        probabilities.append(((first + flipped) / (2 * temperature)).softmax(dim=1))
    return torch.cat(probabilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    temperature = 2.0
    data = args.data_dir / 'train.npz'
    images, labels = read_split(data)
    probabilities = torch.zeros((len(labels), 10), device=labels.device)
    teachers = []
    for experiment, run in TEACHERS:
        checkpoint = Path('runs') / run / 'best_model.pt'
        model = build_model(Path('experiments') / experiment, checkpoint).eval()
        scores = predict(model, images, temperature)
        probabilities += scores / len(TEACHERS)
        correct = int(scores.argmax(1).eq(labels).sum())
        print(f'{run}: {correct}/{len(labels)} official training images', flush=True)
        teachers.append(str(checkpoint))
        del model

    correct = int(probabilities.argmax(1).eq(labels).sum())
    meta = {
        'train_sha256': hashlib.sha256(data.read_bytes()).hexdigest(),
        'temperature': temperature,
        'teachers': teachers,
        'correct': correct,
        'samples': len(labels),
    }
    torch.save({'probabilities': probabilities.cpu(), **meta}, args.output_dir / 'teacher_targets.pt')
    (args.output_dir / 'teacher_targets.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'Ensemble: {correct}/{len(labels)} official training images', flush=True)


if __name__ == '__main__':
    main()
