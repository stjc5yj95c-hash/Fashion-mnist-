"""Train a contest model with image augmentation and averaged weights."""

import argparse
from copy import deepcopy
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from dataset import FashionNPZDataset


def read_split(path, class_ids=None):
    split = FashionNPZDataset(path)
    images = torch.from_numpy(split.images).cuda()
    labels = torch.from_numpy(split.labels).cuda()
    if class_ids is None:
        return images, labels
    matches = labels[:, None] == class_ids
    selected, remapped_labels = matches.nonzero(as_tuple=True)
    return images[selected], remapped_labels


def build_model(model_dir, checkpoint_path, num_classes=10):
    spec = importlib.util.spec_from_file_location('competition_model', model_dir / 'model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.TinyFashionCNN(num_classes=num_classes).cuda().to(memory_format=torch.channels_last)
    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
    return model


def augment(images, garment=False):
    count = len(images)
    random_values = torch.rand((count, 7 if garment else 5), device=images.device) * 2 - 1
    angle_range, zoom_range = (12, 0.13) if garment else (9, 0.09)
    angles = random_values[:, 0] * math.radians(angle_range)
    scale = 1 + random_values[:, 1] * zoom_range
    flip = torch.where(random_values[:, 2] < 0, -1, 1)
    cosine = angles.cos() * scale
    sine = angles.sin() * scale
    shift_x = random_values[:, 3] * (4 / 28)
    shift_y = random_values[:, 4] * (4 / 28)
    transforms = torch.stack((flip * cosine, -sine, shift_x,
                              flip * sine, cosine, shift_y), dim=1).reshape(count, 2, 3)
    if garment:
        transforms[:, 0, 1] += random_values[:, 5] * 0.12
    grid = F.affine_grid(transforms, images.shape, align_corners=False)
    augmented = F.grid_sample(images, grid, align_corners=False)
    if garment:
        contrast = (1 + random_values[:, 6] * 0.15).view(-1, 1, 1, 1)
        augmented = (augmented * contrast).clamp_(0, 1)
    return augmented


def erase_patch(images):
    """Mask a small rectangular region in a quarter of the training images."""
    count = len(images)
    device = images.device
    sizes = torch.randint(4, 9, (count, 2), device=device)
    starts = (torch.rand((count, 2), device=device) * (29 - sizes)).long()
    positions = torch.arange(28, device=device)
    box = (positions >= starts[:, :, None]) & (positions < (starts + sizes)[:, :, None])
    active = torch.rand(count, device=device) < 0.25
    mask = box[:, 0, :, None] & box[:, 1, None, :] & active[:, None, None]
    return images.masked_fill(mask[:, None], 0)


@torch.inference_mode()
def validate(model, images, labels, batch_size):
    correct = torch.zeros((), device=images.device, dtype=torch.int64)
    for batch, truth in zip(images.split(batch_size), labels.split(batch_size)):
        scores = model(batch.float().div_(255))
        correct += (scores.argmax(dim=1) == truth).sum()
    return int(correct)


def load_teacher_cache(cache_path, train_path, train_labels):
    cache = torch.load(cache_path, map_location='cpu', weights_only=True)
    if cache['train_sha256'] != hashlib.sha256(train_path.read_bytes()).hexdigest():
        raise ValueError('Teacher targets must come from this exact training split.')
    targets = cache['probabilities']
    temperature = float(cache['temperature'])
    if (targets.shape != (len(train_labels), 10) or not targets.isfinite().all()
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError('Teacher cache contains invalid targets or temperature.')
    if (targets < 0).any() or not torch.allclose(targets.sum(dim=1), torch.ones(len(targets)), atol=1e-5):
        raise ValueError('Teacher target rows must contain probability distributions.')
    return targets.to(train_labels.device), temperature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--init', type=Path)
    parser.add_argument('--epochs', type=int, default=36)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.0015)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--target-percent', type=int, choices=range(1, 100), default=95,
                        metavar='PERCENT', help='Stop after exceeding this validation accuracy.')
    parser.add_argument('--training-only', action='store_true',
                        help='Allow an oversized checkpoint as a distillation teacher.')
    parser.add_argument('--teacher-model-dir', type=Path)
    parser.add_argument('--teacher-weights', type=Path)
    parser.add_argument('--teacher-cache', type=Path,
                        help='Load precomputed teacher probabilities for the unfiltered training split.')
    parser.add_argument('--garment-augmentation', action='store_true',
                        help='Use wider affine changes, shear, and contrast variation.')
    parser.add_argument('--classes', nargs='+', type=int, choices=range(10), metavar='CLASS_ID',
                        help='Train a specialist on the listed Fashion-MNIST class IDs.')
    parser.add_argument('--random-erasing', action='store_true')
    parser.add_argument('--mixup-alpha', type=float, default=0,
                        help='Apply MixUp to half the batches using this beta distribution parameter.')
    parser.add_argument('--half-checkpoint', action='store_true',
                        help='Save FP16 weights and validate the same rounded weights before selection.')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0:
        parser.error('Epochs, batch size, and learning rate must be positive.')
    if (args.teacher_model_dir is None) != (args.teacher_weights is None):
        parser.error('Specify both teacher model directory and teacher weights.')
    if args.teacher_cache is not None and (args.teacher_weights is not None or args.classes):
        parser.error('A cached teacher requires full-class training and replaces the online teacher.')
    if args.classes and (len(args.classes) < 2 or len(set(args.classes)) != len(args.classes)):
        parser.error('A specialist needs at least two distinct class IDs.')
    if not math.isfinite(args.mixup_alpha) or args.mixup_alpha < 0:
        parser.error('MixUp alpha must be finite and nonnegative.')
    args.output_dir.mkdir(parents=True, exist_ok=False)

    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = True
    class_ids = None if args.classes is None else torch.tensor(args.classes, device='cuda')
    num_classes = 10 if class_ids is None else len(class_ids)
    model = build_model(args.model_dir, args.init, num_classes)
    teacher = None
    if args.teacher_weights:
        teacher = build_model(args.teacher_model_dir, args.teacher_weights)
        teacher.eval().requires_grad_(False)

    use_bf16 = torch.cuda.is_bf16_supported()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.0002, fused=True)
    schedule = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99), use_buffers=True)
    average.requires_grad_(False).eval()
    scoring_model = deepcopy(average.module) if args.half_checkpoint else average.module
    loss_fn = nn.CrossEntropyLoss()
    mix_weights = torch.distributions.Beta(args.mixup_alpha, args.mixup_alpha) if args.mixup_alpha else None
    train_path = args.data_dir / 'train.npz'
    train_images, train_labels = read_split(train_path, class_ids)
    val_images, val_labels = read_split(args.data_dir / 'val.npz', class_ids)
    cached_targets = None
    temperature = 2.0
    if args.teacher_cache is not None:
        cached_targets, temperature = load_teacher_cache(args.teacher_cache, train_path, train_labels)
    target = (args.target_percent * len(val_labels)) // 100 + 1
    print(f'Target: {target}/{len(val_labels)} correct. BF16: {use_bf16}.', flush=True)
    best_correct = -1
    start = perf_counter()

    with (args.output_dir / 'training_history.csv').open('w', newline='', encoding='utf-8') as log:
        writer = csv.writer(log)
        writer.writerow(('epoch', 'learning_rate', 'train_loss', 'val_accuracy', 'epoch_time_sec'))
        for epoch in range(1, args.epochs + 1):
            epoch_start = perf_counter()
            model.train()
            total_loss = torch.zeros((), device=train_images.device)
            indices = torch.randperm(len(train_labels), device=train_labels.device)
            for batch in indices.split(args.batch_size):
                images = augment(train_images[batch].float().div_(255), args.garment_augmentation)
                if args.random_erasing:
                    images = erase_patch(images)
                images = images.contiguous(memory_format=torch.channels_last)
                truths = train_labels[batch]
                mixed_truths = None
                if mix_weights is not None and torch.rand(()).item() < 0.5:
                    ratio = float(mix_weights.sample())
                    permutation = torch.randperm(len(batch), device=images.device)
                    images = torch.lerp(images[permutation], images, ratio).contiguous(
                        memory_format=torch.channels_last)
                    mixed_truths = truths[permutation]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    scores = model(images)
                    loss = loss_fn(scores, truths)
                    if mixed_truths is not None:
                        loss = ratio * loss + (1 - ratio) * loss_fn(scores, mixed_truths)
                    teacher_targets = None
                    if teacher is not None:
                        with torch.no_grad():
                            teacher_scores = teacher(images)
                            if class_ids is not None:
                                teacher_scores = teacher_scores.index_select(1, class_ids)
                        teacher_targets = F.softmax(teacher_scores.float() / temperature, dim=1)
                    elif cached_targets is not None:
                        teacher_targets = cached_targets[batch]
                        if mixed_truths is not None:
                            teacher_targets = torch.lerp(teacher_targets[permutation], teacher_targets, ratio)
                    if teacher_targets is not None:
                        distillation_loss = F.kl_div(
                            F.log_softmax(scores.float() / temperature, dim=1),
                            teacher_targets,
                            reduction='batchmean',
                        ) * temperature ** 2
                        loss = (loss + distillation_loss) * 0.5
                loss.backward()
                optimizer.step()
                average.update_parameters(model)
                total_loss += loss.detach() * len(batch)

            weights = average.module.state_dict()
            if args.half_checkpoint:
                weights = {key: value.half() if value.is_floating_point() else value
                           for key, value in weights.items()}
                scoring_model.load_state_dict(weights)
            correct = validate(scoring_model, val_images, val_labels, args.batch_size)
            accuracy = correct / len(val_labels)
            epoch_time = perf_counter() - epoch_start
            lr = optimizer.param_groups[0]['lr']
            mean_loss = float(total_loss) / len(train_labels)
            writer.writerow((epoch, lr, mean_loss, accuracy, epoch_time))
            log.flush()
            print(f'Epoch {epoch:02d} | loss {mean_loss:.4f} | val {accuracy:.2%} '
                  f'({correct}/{len(val_labels)}) | {epoch_time:.1f}s', flush=True)
            if correct > best_correct:
                best_correct = correct
                metadata = {
                    'best_epoch': epoch, 'best_validation_accuracy': accuracy,
                    'best_validation_accuracy_percent': 100 * accuracy, 'val_correct': correct,
                    'val_samples': len(val_labels), 'training_time_sec': perf_counter() - start,
                    'learning_rate': args.lr, 'batch_size': args.batch_size, 'seed': args.seed,
                    'optimizer': 'AdamW', 'learning_rate_schedule': 'cosine', 'ema_decay': 0.99,
                    'initial_checkpoint': str(args.init) if args.init else None,
                    'augmentation': 'horizontal flip, rotation ±9°, translation ±2 px, scale ±9%',
                    'parameter_count': sum(p.numel() for p in model.parameters()),
                    'torch_version': str(torch.__version__), 'gpu_name': torch.cuda.get_device_name(),
                    'checkpoint_float_dtype': 'float16' if args.half_checkpoint else 'float32',
                }
                if teacher is not None:
                    metadata['teacher_weights'] = str(args.teacher_weights)
                if args.teacher_cache is not None:
                    metadata['teacher_cache'] = str(args.teacher_cache)
                if args.garment_augmentation:
                    metadata['augmentation'] = ('horizontal flip, rotation ±12°, translation ±2 px, '
                                                'scale ±13%, horizontal shear and contrast variation')
                if args.training_only:
                    metadata['training_only'] = True
                if args.classes:
                    metadata['class_ids'] = args.classes
                if args.random_erasing:
                    metadata['augmentation'] += ', random 4–8 px rectangular mask (p=0.25)'
                if mix_weights is not None:
                    metadata['augmentation'] += f', MixUp (alpha={args.mixup_alpha}, p=0.5)'
                temporary = args.output_dir / 'best_model.tmp'
                torch.save({
                    'model_state_dict': {key: value.cpu() for key, value in weights.items()},
                    'model_name': 'TinyFashionCNN', 'num_classes': num_classes, 'input_shape': [1, 28, 28],
                    'metadata': metadata,
                }, temporary)
                file_size = temporary.stat().st_size
                if not args.training_only and file_size >= 500_000:
                    raise ValueError(f'Checkpoint is {file_size:,} bytes, exceeding the contest limit.')
                temporary.replace(args.output_dir / 'best_model.pt')
                summary = {**metadata, 'checkpoint_file_size_bytes': file_size}
                (args.output_dir / 'training_summary.json').write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
            if correct >= target:
                break
            schedule.step()


if __name__ == '__main__':
    main()
