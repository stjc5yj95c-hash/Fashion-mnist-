import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import FashionNPZDataset
from model import TinyFashionCNN


def cpu_model_name():
    name = platform.processor() or platform.machine()
    if platform.system() == 'Linux' and os.path.exists('/proc/cpuinfo'):
        try:
            with open('/proc/cpuinfo', encoding='utf-8') as f:
                for line in f:
                    if line.lower().startswith('model name'):
                        name = line.split(':', 1)[1].strip()
                        break
        except Exception:
            pass
    return name or 'Unknown CPU'


def hardware_info(device):
    return {
        'device_type': 'GPU' if device.type == 'cuda' else 'CPU',
        'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'cpu_name': cpu_model_name(),
    }


def evaluate(model, loader, device, desc='Validation'):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for x, y in tqdm(loader, desc=desc, leave=False, unit='batch'):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += criterion(logits, y).item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {
        'accuracy': correct / max(total, 1),
        'loss': loss_sum / max(total, 1),
        'eval_time_sec': elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description='Train the Fashion-MNIST baseline CNN.')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lr-schedule', choices=['constant', 'cosine'], default='constant')
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--output-dir', default='runs')
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.eval_every < 1:
        parser.error('--epochs, --batch-size and --eval-every must be positive integers.')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but torch.cuda.is_available() is False. Check the GPU driver and PyTorch installation.')
    device = torch.device('cuda' if (args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available())) else 'cpu')

    data_dir = Path(args.data_dir)
    train_ds = FashionNPZDataset(data_dir / 'train.npz')
    val_ds = FashionNPZDataset(data_dir / 'val.npz')
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=(device.type == 'cuda'))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=(device.type == 'cuda'))

    model = TinyFashionCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    schedule = None
    if args.lr_schedule == 'cosine':
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    criterion = nn.CrossEntropyLoss()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / 'best_model.pt'
    history_path = out / 'training_history.csv'
    hw = hardware_info(device)
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    parameter_count = sum(p.numel() for p in model.parameters())
    best_val_acc = -1.0
    best_epoch = 0
    history = []

    print('Device: {} | Hardware: {}'.format(device, hw))
    print('Train: {} | Val: {} | Epochs: {} | Batch size: {}'.format(
        len(train_ds), len(val_ds), args.epochs, args.batch_size))

    training_start = time.perf_counter()
    epoch_bar = tqdm(range(1, args.epochs + 1), desc='Training epochs', unit='epoch')
    for epoch in epoch_bar:
        model.train()
        epoch_loss = 0.0
        correct = total = 0
        if device.type == 'cuda':
            torch.cuda.synchronize()
        epoch_start = time.perf_counter()
        batch_bar = tqdm(train_loader, desc='Epoch {}/{}'.format(epoch, args.epochs),
                         leave=False, unit='batch')
        for x, y in batch_bar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)
            batch_bar.set_postfix(loss='{:.4f}'.format(loss.item()))
        if device.type == 'cuda':
            torch.cuda.synchronize()
        epoch_time = time.perf_counter() - epoch_start
        train_loss = epoch_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        row = {
            'epoch': epoch, 'train_loss': train_loss, 'train_accuracy': train_acc,
            'epoch_time_sec': epoch_time, 'val_loss': '', 'val_accuracy': '', 'val_time_sec': ''
        }

        if schedule is not None:
            row['learning_rate'] = optimizer.param_groups[0]['lr']

        should_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs)
        if should_eval:
            val = evaluate(model, val_loader, device, desc='Validation {}/{}'.format(epoch, args.epochs))
            row.update({'val_loss': val['loss'], 'val_accuracy': val['accuracy'], 'val_time_sec': val['eval_time_sec']})
            if val['accuracy'] > best_val_acc:
                best_val_acc = val['accuracy']
                best_epoch = epoch
                checkpoint = {
                    'model_state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    'model_name': 'TinyFashionCNN',
                    'num_classes': 10,
                    'input_shape': [1, 28, 28],
                    'class_names': ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                                    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'],
                    'metadata': {
                        **hw,
                        'torch_version': str(torch.__version__),
                        'device_used': str(device),
                        'training_time_sec': None,
                        'model_size_mb': model_size_mb,
                        'parameter_count': parameter_count,
                        'total_epochs': args.epochs,
                        'completed_epochs': epoch,
                        'batch_size': args.batch_size,
                        'learning_rate': args.lr,
                        'eval_every_epochs': args.eval_every,
                        'seed': args.seed,
                        'best_validation_accuracy': best_val_acc,
                        'best_validation_accuracy_percent': best_val_acc * 100,
                        'best_epoch': best_epoch,
                        'test_time_sec': None,
                        'test_accuracy': None,
                        'test_macro_f1': None,
                        'test_samples': None,
                    }
                }
                torch.save(checkpoint, ckpt_path)
            epoch_bar.set_postfix(train_acc='{:.3f}'.format(train_acc),
                                  val_acc='{:.3f}'.format(val['accuracy']),
                                  best='{:.3f}'.format(best_val_acc))
        else:
            epoch_bar.set_postfix(train_acc='{:.3f}'.format(train_acc), loss='{:.4f}'.format(train_loss))
        history.append(row)
        if schedule is not None:
            schedule.step()

    training_time = time.perf_counter() - training_start
    with open(history_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    checkpoint = torch.load(ckpt_path, map_location='cpu')
    checkpoint['metadata']['training_time_sec'] = training_time
    checkpoint['metadata']['completed_epochs'] = args.epochs
    checkpoint['metadata']['best_epoch'] = best_epoch
    checkpoint['metadata']['best_validation_accuracy'] = best_val_acc
    checkpoint['metadata']['best_validation_accuracy_percent'] = best_val_acc * 100
    if schedule is not None:
        checkpoint['metadata']['learning_rate_schedule'] = args.lr_schedule
        checkpoint['metadata']['minimum_learning_rate'] = schedule.eta_min
    torch.save(checkpoint, ckpt_path)
    checkpoint_file_size_mb = ckpt_path.stat().st_size / (1024 ** 2)
    checkpoint['metadata']['checkpoint_file_size_mb'] = checkpoint_file_size_mb
    torch.save(checkpoint, ckpt_path)

    summary = {
        'checkpoint': str(ckpt_path),
        'training_time_sec': training_time,
        'best_epoch': best_epoch,
        'best_validation_accuracy': best_val_acc,
        'best_validation_accuracy_percent': best_val_acc * 100,
        'model_size_mb': model_size_mb,
        'checkpoint_file_size_mb': checkpoint_file_size_mb,
        'parameter_count': parameter_count,
        **hw,
    }
    (out / 'training_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\nTraining finished.')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print('Best checkpoint: {}'.format(ckpt_path))


if __name__ == '__main__':
    main()
