"""Train a classifier on frozen full-image and upper-garment features."""

import io
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from dataset import FashionNPZDataset
from experiments.ensemble_lowbit.model import TinyFashionCNN as SealedCNN
from experiments.refine_upper_garments import GARMENTS, GarmentHead
from train_augmented import augment


ROOT = Path('runs/validation-target-97')
PREVIOUS = Path('runs/submission-target-965/garment_candidate/best_model.pt')


class SpatialHead(nn.Sequential):
    def __init__(self):
        super().__init__(nn.LayerNorm(1984), nn.Linear(1984, 32), nn.GELU(), nn.Dropout(.20),
                         nn.Linear(32, len(GARMENTS)))


def spatial_features(model, images):
    paired = torch.cat((images, images.flip((-1,))))
    complete, garment = [], []
    for branch in (model.first, model.second):
        intermediate = paired
        for layer in list(branch.features.children())[:11]:
            intermediate = layer(intermediate)
        upper = F.adaptive_avg_pool2d(intermediate[:, :, :8, :], (2, 3))
        original, mirrored = upper.chunk(2)
        garment.append(((original + mirrored.flip((-1,))) * .5).flatten(1))
        for layer in list(branch.features.children())[11:]:
            intermediate = layer(intermediate)
        original, mirrored = intermediate.flatten(1).chunk(2)
        complete.append((original + mirrored) * .5)
    return torch.cat((*complete, *garment), dim=1)


@torch.inference_mode()
def collect_features(model, images, use_augmentation=False):
    rows = []
    for batch in images.split(160):
        batch = batch.cuda().float().div_(255)
        if use_augmentation:
            batch = augment(batch)
        rows.append(spatial_features(model, batch).cpu())
    return torch.cat(rows)


@torch.no_grad()
def boundary_weights(model, features, labels):
    classifier_a = model.first.classifier.cpu()
    classifier_b = model.second.classifier.cpu()
    logits_a = classifier_a(features[:, :512])[:, GARMENTS]
    logits_b = classifier_b(features[:, 512:1024])[:, GARMENTS]
    probabilities = .45 * (logits_a / 2).softmax(1) + .55 * (logits_b / 2.5).softmax(1)
    strongest = probabilities.topk(2, dim=1).values
    return 1 + 2 * (strongest[:, 1] / strongest[:, 0]) + ~probabilities.argmax(1).eq(labels)


def fit_head(features, labels, sample_weights, seed):
    torch.manual_seed(seed)
    head = SpatialHead()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0018, weight_decay=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=22, eta_min=.00012)
    for _ in range(22):
        for indices in torch.randperm(len(labels)).split(512):
            optimizer.zero_grad(set_to_none=True)
            prediction = head(features[indices])
            cross_entropy = F.cross_entropy(prediction, labels[indices], reduction='none', label_smoothing=.04)
            weights = sample_weights[indices]
            loss = (cross_entropy * weights).sum() / weights.sum()
            loss.backward()
            optimizer.step()
        scheduler.step()
    state = {name: value.half() for name, value in head.state_dict().items()}
    head.load_state_dict(state)
    return head.eval(), state


def refine(reference, candidate, weight, class_ids):
    group = reference[:, class_ids]
    mass = group.sum(1, keepdim=True)
    eligible = torch.isin(reference.topk(2, dim=1).indices, class_ids).all(1)
    scores = reference.clone()
    scores[:, class_ids] = torch.where(eligible[:, None], torch.lerp(group, mass * candidate, weight), group)
    return scores


def main():
    torch.set_num_threads(3)
    torch.manual_seed(1911)
    classes = torch.tensor(GARMENTS)
    saved = torch.load(PREVIOUS, map_location='cpu', weights_only=True)['model_state_dict']
    sealed = {key: value for key, value in saved.items() if key not in ('_garment_head', '_garment_config')}
    model = SealedCNN().eval()
    model.load_state_dict(sealed)
    model.cuda()
    train = FashionNPZDataset('data/train.npz')
    indices, labels = (torch.from_numpy(train.labels)[:, None] == classes).nonzero(as_tuple=True)
    inputs = torch.from_numpy(train.images)[indices]
    canonical = collect_features(model, inputs)
    selected = torch.randperm(len(inputs))[:len(inputs) // 2]
    augmented = collect_features(model, inputs[selected], use_augmentation=True)
    features = torch.cat((canonical, augmented))
    combined_labels = torch.cat((labels, labels[selected]))
    validation = FashionNPZDataset('data/val.npz')
    val_features = collect_features(model, torch.from_numpy(validation.images))
    print(f'Extracted {len(features)} official training views from {len(indices)} garment images.', flush=True)
    hard_weights = boundary_weights(model, features, combined_labels).float()
    reference = torch.load('runs/restart-accuracy-20261206/baseline_val_log_scores.pt',
                           weights_only=True, map_location='cpu').exp()
    truth = torch.from_numpy(validation.labels)
    old_head = GarmentHead().eval()
    old_head.load_state_dict(saved['_garment_head'])
    old_config = saved['_garment_config']
    with torch.inference_mode():
        old_probabilities = (old_head(val_features[:, :1024]) / old_config['temperature']).softmax(1)
        control = refine(reference, old_probabilities, old_config['weight'], classes).argmax(1).eq(truth)
    if int(control.sum()) != 5766:
        raise ValueError('Could not reproduce the current 96.10% candidate.')

    rows = []
    leading = None
    for name, weights, seed in (('uniform', torch.ones(len(features)), 1911),
                                ('boundary_weighted', hard_weights, 1912)):
        head, state = fit_head(features, combined_labels, weights, seed)
        with torch.inference_mode():
            logits = head(val_features)
        for temperature in (1.25, 2.0):
            for weight in (.15, .30, .50):
                prediction = refine(reference, (logits / temperature).softmax(1), weight, classes).argmax(1)
                correct = prediction.eq(truth)
                replacement = {
                    'num_classes': 10,
                    'model_state_dict': {**sealed, '_garment_head': state,
                                         '_garment_config': {'weight': weight, 'temperature': temperature}},
                }
                buffer = io.BytesIO()
                torch.save(replacement, buffer)
                row = {'training_weights': name, 'weight': weight, 'temperature': temperature,
                       'correct': int(correct.sum()), 'wrong_to_right': int((~control & correct).sum()),
                       'right_to_wrong': int((control & ~correct).sum()), 'approx_bytes': buffer.tell()}
                rows.append(row)
                if leading is None or row['correct'] > leading['correct']:
                    leading = row
                    if row['correct'] > 5766 and row['approx_bytes'] < 499000:
                        torch.save(replacement, ROOT / 'spatial_head_candidate.pt')
        print(name, max(row['correct'] for row in rows if row['training_weights'] == name), flush=True)
    report = {'baseline_correct': int(control.sum()), 'validation_samples': len(truth),
              'best': leading, 'rows': rows}
    (ROOT / 'spatial_head_comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(leading, indent=2), flush=True)


if __name__ == '__main__':
    main()
