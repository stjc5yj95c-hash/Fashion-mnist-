"""Compare transferred garment specialists on the full official validation split."""

import io
import json
from pathlib import Path

import torch

from dataset import FashionNPZDataset
from experiments.compact_residual.model import TinyFashionCNN as CompactCNN
from experiments.detail_late_pool.model import TinyFashionCNN as LatePoolCNN
from experiments.ensemble_lowbit.model import TinyFashionCNN as SealedCNN
from experiments.evaluate_submission_upgrade import (
    affine_scores,
    decode,
    paired_scores,
    quantize,
    serialized_checkpoint,
    unpack_sealed,
)
from experiments.garment_spatial_head import PREVIOUS, refine
from experiments.refine_upper_garments import GARMENTS, GarmentHead, collect_features


ROOT = Path('runs/validation-target-97')
SPECIALISTS = {'compact_residual': CompactCNN, 'detail_late_pool': LatePoolCNN}


@torch.inference_mode()
def validate_specialist(model, images):
    scores = {'affine': [], 'flip': []}
    for batch in images.split(128):
        data = batch.cuda().float().div_(255)
        scores['affine'].append(affine_scores(model, data).cpu())
        scores['flip'].append((paired_scores(model, data) * .5).cpu())
    return {name: torch.cat(parts) for name, parts in scores.items()}


def measure(rows, probabilities, truth, baseline, garments, parameters):
    correct = probabilities.argmax(1).eq(truth)
    rows.append({**parameters, 'correct': int(correct.sum()),
                 'garment_correct': int(correct[garments].sum()),
                 'wrong_to_right': int((~baseline & correct).sum()),
                 'right_to_wrong': int((baseline & ~correct).sum())})


def main():
    torch.set_num_threads(4)
    classes = torch.tensor(GARMENTS)
    validation = FashionNPZDataset('data/val.npz')
    images = torch.from_numpy(validation.images)
    truth = torch.from_numpy(validation.labels)
    garments = torch.isin(truth, classes)
    reference = torch.load('runs/restart-accuracy-20261206/baseline_val_log_scores.pt',
                           map_location='cpu', weights_only=True).exp()
    saved = torch.load(PREVIOUS, map_location='cpu', weights_only=True)['model_state_dict']
    head = GarmentHead().eval()
    head.load_state_dict(saved['_garment_head'])
    stage = SealedCNN().eval()
    stage_state = {key: value for key, value in saved.items() if key not in ('_garment_head', '_garment_config')}
    stage.load_state_dict(stage_state)
    stage.cuda()
    unchanged_features = collect_features(stage, images)
    with torch.inference_mode():
        config = saved['_garment_config']
        old_scores = (head(unchanged_features) / config['temperature']).softmax(1)
        baseline = refine(reference, old_scores, config['weight'], classes).argmax(1).eq(truth)
    if int(baseline.sum()) != 5766:
        raise ValueError('The current candidate did not reproduce 5,766 correct validation images.')
    del stage
    eligible = torch.isin(reference.topk(2, dim=1).indices, classes).all(1)
    group = reference[:, classes]
    mass = group.sum(1, keepdim=True)
    base_weights = unpack_sealed()
    results = []
    best = None
    for name, constructor in SPECIALISTS.items():
        checkpoint = torch.load(ROOT / name / 'best_model.pt', map_location='cpu', weights_only=True)
        if checkpoint['metadata']['class_ids'] != list(GARMENTS):
            raise ValueError(f'Unexpected class order for {name}.')
        params = quantize(checkpoint['model_state_dict'], 7)
        model = constructor(num_classes=len(GARMENTS)).eval()
        model.load_state_dict(decode(params))
        model.cuda()
        views = validate_specialist(model, images)
        packed = serialized_checkpoint(('first', 'second', 'specialist'),
                                       (base_weights['first'], base_weights['second'], params))
        packed['_fusion_config'] = stage_state['_fusion_config']
        for view, logits in views.items():
            standalone = int(classes[logits.argmax(1)][garments].eq(truth[garments]).sum())
            for temperature in (1.5, 2.5):
                specialized = (logits / temperature).softmax(1)
                for weight in (.20, .35, .60):
                    for gate in ('top2', 'all'):
                        scores = reference.clone()
                        updated = torch.lerp(group, mass * specialized, weight)
                        scores[:, classes] = torch.where(eligible[:, None], updated, group) if gate == 'top2' else updated
                        packed['_specialist_config'] = {
                            'architecture': name, 'view': view, 'weight': weight,
                            'temperature': temperature, 'gate': gate,
                        }
                        upgraded = {'num_classes': 10, 'model_state_dict': packed}
                        buffer = io.BytesIO()
                        torch.save(upgraded, buffer)
                        details = {**packed['_specialist_config'], 'standalone_garment_correct': standalone,
                                   'approx_bytes': buffer.tell()}
                        measure(results, scores, truth, baseline, garments, details)
                        row = results[-1]
                        if row['approx_bytes'] < 499000 and (best is None or row['correct'] > best['correct']):
                            best = row
                            if row['correct'] > int(baseline.sum()):
                                torch.save(upgraded, ROOT / 'warm_specialist_candidate.pt')
        highest = max(row['correct'] for row in results if row['architecture'] == name)
        print(f'{name}: strongest validation fusion {highest}/{len(truth)}', flush=True)
    report = {'baseline_correct': int(baseline.sum()), 'baseline_garment_correct': int(baseline[garments].sum()),
              'validation_samples': len(truth), 'best_within_limit': best,
              'rows': sorted(results, key=lambda row: -row['correct'])}
    (ROOT / 'warm_specialist_comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(best, indent=2), flush=True)


if __name__ == '__main__':
    main()
