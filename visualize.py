import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from dataset import FashionNPZDataset


CLASS_NAMES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]


def main():
    parser = argparse.ArgumentParser(description='Visualize Fashion-MNIST test predictions.')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--result-dir', default='runs')
    parser.add_argument('--num-images', type=int, default=25)
    args = parser.parse_args()

    data = FashionNPZDataset(Path(args.data_dir) / 'test.npz')
    prediction_file = Path(args.result_dir) / 'predictions.csv'
    if not prediction_file.exists():
        raise FileNotFoundError('Cannot find {}. Please run test.py first.'.format(prediction_file))

    true_labels, pred_labels = [], []
    with open(prediction_file, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            true_labels.append(int(row['true_label']))
            pred_labels.append(int(row['predicted_label']))

    if len(true_labels) != len(data):
        raise ValueError('Prediction count ({}) does not match test set size ({}). Run test.py again.'.format(
            len(true_labels), len(data)))

    out_dir = Path(args.result_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Select a mixture of correct and incorrect predictions so mistakes are visible.
    correct_ids = [i for i, (t, p) in enumerate(zip(true_labels, pred_labels)) if t == p]
    wrong_ids = [i for i, (t, p) in enumerate(zip(true_labels, pred_labels)) if t != p]
    selected = []
    selected.extend(wrong_ids[:max(1, args.num_images // 3)])
    selected.extend(correct_ids[:max(0, args.num_images - len(selected))])
    selected = selected[:args.num_images]
    if len(selected) < args.num_images:
        remaining = [i for i in range(len(data)) if i not in set(selected)]
        selected.extend(remaining[:args.num_images - len(selected)])

    cols = 5
    rows = int(np.ceil(len(selected) / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.5))
    axes = np.array(axes).reshape(-1)
    for ax_i, ax in enumerate(axes):
        if ax_i >= len(selected):
            ax.axis('off')
            continue
        idx = selected[ax_i]
        image, _ = data[idx]
        ax.imshow(image.squeeze(0).numpy(), cmap='gray', vmin=0, vmax=1)
        true_name = CLASS_NAMES[true_labels[idx]]
        pred_name = CLASS_NAMES[pred_labels[idx]]
        status = 'Correct' if true_labels[idx] == pred_labels[idx] else 'Wrong'
        ax.set_title('True: {}\nPred: {} ({})'.format(true_name, pred_name, status), fontsize=8)
        ax.axis('off')
    fig.suptitle('Fashion-MNIST test predictions', fontsize=14)
    fig.tight_layout()
    examples_path = out_dir / 'prediction_examples.png'
    fig.savefig(examples_path, dpi=180, bbox_inches='tight')
    plt.close(fig)

    cm = np.zeros((10, 10), dtype=np.int64)
    for t, p in zip(true_labels, pred_labels):
        cm[t, p] += 1
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap='Blues')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    ax.set_title('Confusion matrix')
    threshold = max(cm.max() / 2.0, 1)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > threshold else 'black', fontsize=8)
    fig.tight_layout()
    matrix_path = out_dir / 'confusion_matrix.png'
    fig.savefig(matrix_path, dpi=180, bbox_inches='tight')
    plt.close(fig)

    print('Saved visualization files:')
    print(' - {}'.format(examples_path))
    print(' - {}'.format(matrix_path))


if __name__ == '__main__':
    main()
