"""Retune the current candidate's linear classifiers using frozen inference features."""

import json
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F

from dataset import FashionNPZDataset
from experiments.ensemble_lowbit.model import TinyFashionCNN as SealedCNN, affine_view
from experiments.evaluate_submission_upgrade import decode, quantize, serialized_checkpoint, unpack_sealed
from experiments.garment_spatial_head import PREVIOUS, refine
from experiments.refine_upper_garments import GARMENTS, GarmentHead


ROOT = Path('runs/validation-target-97')
TEACHER = Path('runs/submission-target-965/teacher_targets.pt')


def training_indices(labels):
    probabilities = torch.load(TEACHER, weights_only=True, map_location='cpu')['probabilities']
    uncertainty = 1 - probabilities[torch.arange(len(labels)), labels]
    selections = []
    for class_id in range(10):
        available = labels.eq(class_id).nonzero(as_tuple=True)[0]
        shuffled = available[torch.randperm(len(available))]
        typical, remainder = shuffled.split((1200, len(shuffled) - 1200))
        difficult = remainder[uncertainty[remainder].topk(600).indices]
        selections.append(torch.cat((typical, difficult)))
    return torch.cat(selections)


def paired_features(model, images):
    paired = torch.cat((images, images.flip((-1,))))
    rows = []
    for branch in (model.first, model.second):
        original, flipped = branch.features(paired).flatten(1).chunk(2)
        rows.append(original + flipped)
    return torch.cat(rows, dim=1)


@torch.inference_mode()
def inference_features(model, images, complete_views):
    combined, clean = [], []
    for batch in images.split(128):
        original = batch.cuda().float().div_(255)
        identity = paired_features(model, original)
        transformed = torch.zeros_like(identity)
        views = ((8, .08), (12, .12)) if complete_views else ((8, .08),)
        for rotation, zoom in views:
            positions = ((-rotation, 1.), (rotation, 1.), (0, 1 - zoom), (0, 1 + zoom))
            transformed += sum(paired_features(model, affine_view(original, angle, scale))
                               for angle, scale in positions)
        combined.append(((4 * identity + transformed) / (8 + 8 * len(views))).cpu())
        clean.append((identity * .5).cpu())
    return torch.cat(combined), torch.cat(clean)


def probabilities(first, second, inputs, config):
    first_weight, temperature_a, temperature_b = config
    scores_a = (first(inputs[:, :512]) / temperature_a).softmax(1)
    scores_b = (second(inputs[:, 512:]) / temperature_b).softmax(1)
    return first_weight * scores_a + (1 - first_weight) * scores_b


def deployable_heads(heads, originals):
    branches = []
    rounded_heads = []
    for head, base in zip(heads, originals):
        changed = {f'classifier.{name}': value.detach() for name, value in head.state_dict().items()}
        int8_head, scales = quantize(changed, 8)
        merged = ({**base[0], **int8_head}, {**base[1], **scales})
        branches.append(merged)
        rounded = deepcopy(head)
        rounded.load_state_dict({key.removeprefix('classifier.'): value for key, value
                                 in decode((int8_head, scales)).items()})
        rounded_heads.append(rounded.eval())
    return branches, rounded_heads


def main():
    torch.set_num_threads(3)
    torch.manual_seed(3153)
    checkpoint = torch.load(PREVIOUS, map_location='cpu', weights_only=True)
    saved = dict(checkpoint['model_state_dict'])
    head = GarmentHead().eval()
    garment_values = saved.pop('_garment_head')
    garment_config = saved.pop('_garment_config')
    head.load_state_dict(garment_values)
    classes = torch.tensor(GARMENTS)
    model = SealedCNN()
    model.load_state_dict(saved)
    first, second = model.first.classifier, model.second.classifier
    model.cuda().eval()
    train = FashionNPZDataset('data/train.npz')
    labels = torch.from_numpy(train.labels)
    selected = training_indices(labels)
    train_features, _ = inference_features(model, torch.from_numpy(train.images)[selected], complete_views=False)
    training_labels = labels[selected]
    validation = FashionNPZDataset('data/val.npz')
    validation_labels = torch.from_numpy(validation.labels)
    val_features, val_clean = inference_features(model, torch.from_numpy(validation.images), complete_views=True)
    print(f'Collected inference features for {len(train_features)} official training samples.', flush=True)
    first.cpu()
    second.cpu()
    config = saved['_fusion_config']
    with torch.no_grad():
        detail = (head(val_clean) / garment_config['temperature']).softmax(1)
        baseline = refine(probabilities(first, second, val_features, config), detail,
                          garment_config['weight'], classes).argmax(1).eq(validation_labels)
        frozen = probabilities(first, second, train_features, config)
    if int(baseline.sum()) != 5766:
        raise ValueError('Frozen classifier features did not reproduce the 96.10% candidate.')
    train_features = train_features.clone()
    heads = (first, second)
    original = unpack_sealed()
    packed_weights = (original['first'], original['second'])
    optimizer = torch.optim.AdamW([*first.parameters(), *second.parameters()], lr=.00018, weight_decay=.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=18, eta_min=.000015)
    rows = []
    best = int(baseline.sum())
    for epoch in range(1, 19):
        for batch in torch.randperm(len(training_labels)).split(512):
            optimizer.zero_grad(set_to_none=True)
            log_scores = probabilities(first, second, train_features[batch], config).clamp_min(1e-12).log()
            label_loss = F.nll_loss(log_scores, training_labels[batch])
            consistency = F.kl_div(log_scores, frozen[batch], reduction='batchmean')
            (label_loss + consistency).backward()
            optimizer.step()
        schedule.step()
        if epoch not in (3, 6, 12, 18):
            continue
        weights, rounded = deployable_heads(heads, packed_weights)
        with torch.inference_mode():
            scores = refine(probabilities(*rounded, val_features, config), detail, garment_config['weight'], classes)
            correct = scores.argmax(1).eq(validation_labels)
        correct_count = int(correct.sum())
        row = {'epoch': epoch, 'correct': correct_count, 'wrong_to_right': int((~baseline & correct).sum()),
               'right_to_wrong': int((baseline & ~correct).sum())}
        rows.append(row)
        print(json.dumps(row), flush=True)
        if correct_count > best:
            packed = serialized_checkpoint(('first', 'second'), weights)
            packed.pop('_branch_names')
            packed.update(_fusion_config=config, _garment_head=garment_values, _garment_config=garment_config)
            torch.save({'num_classes': 10, 'model_state_dict': packed}, ROOT / 'retuned_candidate.pt')
            best = correct_count
    report = {'baseline_correct': int(baseline.sum()), 'samples': len(validation_labels),
              'training_samples': len(training_labels), 'best_candidate': max(rows, key=lambda row: row['correct']),
              'rows': rows}
    (ROOT / 'retuned_comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
