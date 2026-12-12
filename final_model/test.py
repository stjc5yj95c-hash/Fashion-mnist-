import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import FashionNPZDataset
from model import TinyFashionCNN


def hardware_info(device):
    cpu = platform.processor() or platform.machine()
    if platform.system() == 'Linux' and os.path.exists('/proc/cpuinfo'):
        try:
            with open('/proc/cpuinfo', encoding='utf-8') as f:
                for line in f:
                    if line.lower().startswith('model name'):
                        cpu = line.split(':', 1)[1].strip()
                        break
        except Exception:
            pass
    return {
        'test_device_type': 'GPU' if device.type == 'cuda' else 'CPU',
        'test_gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'test_cpu_name': cpu or 'Unknown CPU',
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate the best Fashion-MNIST checkpoint on the held-out test set.')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--checkpoint', default='runs/best_model.pt')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--output-dir', default='runs')
    args = parser.parse_args()

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but torch.cuda.is_available() is False. Check the GPU driver and PyTorch installation.')
    device = torch.device('cuda' if (args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available())) else 'cpu')
    ckpt_path = Path(args.checkpoint)
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    model = TinyFashionCNN(num_classes=checkpoint.get('num_classes', 10))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device).eval()

    ds = FashionNPZDataset(Path(args.data_dir) / 'test.npz')
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(device.type == 'cuda'))
    all_preds, all_labels = [], []
    correct = total = 0
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for x, y in tqdm(loader, desc='Testing', unit='batch'):
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
            all_preds.extend(pred.cpu().tolist())
            all_labels.extend(y.cpu().tolist())
    if device.type == 'cuda':
        torch.cuda.synchronize()
    test_time = time.perf_counter() - start

    cm = np.zeros((10, 10), dtype=np.int64)
    for true_label, pred_label in zip(all_labels, all_preds):
        cm[true_label, pred_label] += 1
    f1s = []
    for c in range(10):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom else 0.0)
    accuracy = correct / max(total, 1)
    macro_f1 = float(np.mean(f1s))

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = {
        'test_accuracy': accuracy,
        'test_accuracy_percent': accuracy * 100,
        'test_macro_f1': macro_f1,
        'test_macro_f1_percent': macro_f1 * 100,
        'test_time_sec': test_time,
        'test_samples': total,
        'batch_size': args.batch_size,
        'device': str(device),
        **hardware_info(device),
    }
    (out / 'test_results.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    with open(out / 'confusion_matrix.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['true/pred'] + list(range(10)))
        for i, row in enumerate(cm):
            writer.writerow([i] + row.tolist())
    with open(out / 'predictions.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['test_index', 'true_label', 'predicted_label', 'correct'])
        for i, (true_label, pred_label) in enumerate(zip(all_labels, all_preds)):
            writer.writerow([i, true_label, pred_label, int(true_label == pred_label)])

    checkpoint.setdefault('metadata', {}).update({
        'test_time_sec': test_time,
        'test_accuracy': accuracy,
        'test_accuracy_percent': accuracy * 100,
        'test_macro_f1': macro_f1,
        'test_macro_f1_percent': macro_f1 * 100,
        'test_samples': total,
        'test_batch_size': args.batch_size,
        **hardware_info(device),
    })
    torch.save(checkpoint, ckpt_path)
    print('\nTest results:')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print('Updated checkpoint metadata: {}'.format(ckpt_path))


if __name__ == '__main__':
    main()
