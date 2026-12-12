"""Train a small garment classifier on the frozen submission's features."""

import io
import json
from pathlib import Path

import torch
from torch import nn

from dataset import FashionNPZDataset
from experiments.ensemble_lowbit.model import TinyFashionCNN as SealedCNN


ROOT = Path('runs/submission-target-965')
GARMENTS = (0, 2, 3, 4, 6)


class GarmentHead(nn.Sequential):
    def __init__(self):
        super().__init__(nn.LayerNorm(1024), nn.Linear(1024, 64), nn.GELU(), nn.Dropout(.25),
                         nn.Linear(64, len(GARMENTS)))


@torch.inference_mode()
def image_features(model, images):
    paired = torch.cat((images, images.flip((-1,))))
    features = []
    for branch in (model.first, model.second):
        original, flipped = branch.features(paired).flatten(1).chunk(2)
        features.append((original + flipped) * .5)
    return torch.cat(features, dim=1)


@torch.inference_mode()
def collect_features(model, images):
    return torch.cat([image_features(model, batch.cuda().float() / 255).cpu() for batch in images.split(128)])


def train_head(images, labels):
    head = GarmentHead()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0015, weight_decay=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=18, eta_min=.0001)
    objective = nn.CrossEntropyLoss(label_smoothing=.05)
    for _ in range(18):
        for indices in torch.randperm(len(labels)).split(512):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(head(images[indices]), labels[indices])
            loss.backward()
            optimizer.step()
        scheduler.step()
    state = {name: value.half() for name, value in head.state_dict().items()}
    head.load_state_dict(state)
    return head.eval(), state


def main():
    torch.set_num_threads(3)
    torch.manual_seed(882)
    class_ids = torch.tensor(GARMENTS)
    checkpoint = torch.load('submission_candidate/best_model.pt', map_location='cpu', weights_only=True)
    model = SealedCNN().cuda().eval()
    model.load_state_dict(checkpoint['model_state_dict'])
    train = FashionNPZDataset('data/train.npz')
    train_labels = torch.from_numpy(train.labels)
    index, labels = (train_labels[:, None] == class_ids).nonzero(as_tuple=True)
    train_features = collect_features(model, torch.from_numpy(train.images)[index])
    print(f'Collected both frozen feature vectors for {len(index)} official training images.', flush=True)
    head, head_state = train_head(train_features, labels)

    validation = FashionNPZDataset('data/val.npz')
    val_features = collect_features(model, torch.from_numpy(validation.images))
    truth = torch.from_numpy(validation.labels)
    reference = torch.load('runs/restart-accuracy-20261206/baseline_val_log_scores.pt',
                           map_location='cpu', weights_only=True).exp()
    baseline = reference.argmax(1).eq(truth)
    assert int(baseline.sum()) == 5761
    eligible = torch.isin(reference.topk(2, dim=1).indices, class_ids).all(1)
    group_scores = reference[:, class_ids]
    total = group_scores.sum(1, keepdim=True)
    conditional = group_scores / total.clamp_min(1e-10)
    results = []
    augmented_state = {**checkpoint['model_state_dict'], '_garment_head': head_state}
    with torch.inference_mode():
        for temperature in (1.25, 2.0):
            head_scores = (head(val_features) / temperature).softmax(dim=1)
            for weight in (.15, .30, .50):
                adjusted_group = total * ((1 - weight) * conditional + weight * head_scores)
                probabilities = reference.clone()
                probabilities[:, class_ids] = torch.where(eligible[:, None], adjusted_group, group_scores)
                correct = probabilities.argmax(1).eq(truth)
                augmented_state['_garment_config'] = {'weight': weight, 'temperature': temperature}
                buffer = io.BytesIO()
                torch.save({'num_classes': 10, 'model_state_dict': augmented_state}, buffer)
                row = {'correct': int(correct.sum()), 'wrong_to_right': int((~baseline & correct).sum()),
                       'right_to_wrong': int((baseline & ~correct).sum()), 'weight': weight,
                       'temperature': temperature, 'checkpoint_bytes': buffer.tell()}
                results.append(row)
    best = max(results, key=lambda row: row['correct'])
    if best['correct'] > int(baseline.sum()) and best['checkpoint_bytes'] < 499000:
        augmented_state['_garment_config'] = {'weight': best['weight'], 'temperature': best['temperature']}
        torch.save({'num_classes': 10, 'model_state_dict': augmented_state}, ROOT / 'garment_candidate.pt')
    report = {'baseline_correct': int(baseline.sum()), 'validation_samples': len(truth),
              'trained_images': len(index), 'best': best, 'rows': results}
    (ROOT / 'garment_comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(best, indent=2), flush=True)


if __name__ == '__main__':
    main()
