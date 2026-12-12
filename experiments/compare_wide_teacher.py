"""Measure whether a wider, training-only teacher adds useful validation predictions."""

import json
from pathlib import Path

import torch

from dataset import FashionNPZDataset
from experiments.ensemble_lowbit.model import TinyFashionCNN as SealedCNN
from experiments.evaluate_submission_upgrade import affine_scores
from experiments.garment_spatial_head import PREVIOUS, refine
from experiments.refine_upper_garments import GARMENTS, GarmentHead, collect_features
from experiments.residual_teacher.model import TinyFashionCNN as OriginalCNN
from experiments.wide_residual_teacher.model import TinyFashionCNN as WideCNN


ROOT = Path('runs/validation-target-97')


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    validation = FashionNPZDataset('data/val.npz')
    images = torch.from_numpy(validation.images)
    truth = torch.from_numpy(validation.labels)
    reference = torch.load('runs/restart-accuracy-20261206/baseline_val_log_scores.pt',
                           map_location='cpu', weights_only=True).exp()
    saved = torch.load(PREVIOUS, map_location='cpu', weights_only=True)['model_state_dict']
    old_head = GarmentHead().eval()
    old_head.load_state_dict(saved.pop('_garment_head'))
    config = saved.pop('_garment_config')
    sealed = SealedCNN().eval()
    sealed.load_state_dict(saved)
    old_features = collect_features(sealed.cuda(), images)
    old_scores = (old_head(old_features) / config['temperature']).softmax(1)
    baseline = refine(reference, old_scores, config['weight'], torch.tensor(GARMENTS))
    baseline_correct = baseline.argmax(1).eq(truth)
    if int(baseline_correct.sum()) != 5766:
        raise ValueError('Cannot reproduce the current 96.10% validation candidate.')
    del sealed

    rows = []
    for constructor, origin in (
        (OriginalCNN, Path('runs/residual-teacher-99/best_model.pt')),
        (WideCNN, ROOT / 'wide_residual_teacher/best_model.pt'),
    ):
        model = constructor().eval()
        snapshot = torch.load(origin, map_location='cpu', weights_only=True)
        model.load_state_dict(snapshot['model_state_dict'])
        model.cuda()
        logits = torch.cat([affine_scores(model, batch.cuda().float().div_(255)).cpu()
                            for batch in images.split(128)])
        standalone = int(logits.argmax(1).eq(truth).sum())
        probability = (logits / 2.5).softmax(1)
        parts = []
        for weight in (.15, .30):
            predicted = torch.lerp(baseline, probability, weight).argmax(1)
            correct = predicted.eq(truth)
            parts.append({'teacher_weight': weight, 'correct': int(correct.sum()),
                          'wrong_to_right': int((~baseline_correct & correct).sum()),
                          'right_to_wrong': int((baseline_correct & ~correct).sum())})
        item = {'teacher': origin.parent.name, 'checkpoint_bytes': origin.stat().st_size,
                'standalone_correct': standalone, 'fusions': parts}
        rows.append(item)
        print(json.dumps(item), flush=True)
        del model
    report = {'baseline_correct': int(baseline_correct.sum()), 'validation_samples': len(truth),
              'teacher_runs': rows}
    (ROOT / 'wide_teacher_comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
