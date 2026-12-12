"""Compare compressed upgrade candidates on the official validation split."""

import argparse
import io
import json
import lzma
from pathlib import Path

import torch

from dataset import FashionNPZDataset
from experiments.conv_attention.model import TinyFashionCNN as AttentionCNN
from experiments.dense_spatial.model import TinyFashionCNN as DenseCNN
from experiments.ensemble_lowbit.model import CompactClassifier, TinyFashionCNN as SealedCNN
from experiments.ensemble_lowbit.model import affine_view
from experiments.factorized_residual.model import TinyFashionCNN as FactorizedCNN


ROOT = Path('runs/submission-target-965')
SEALED = Path('submission_candidate/best_model.pt')
SEALED_VALIDATION = Path('runs/restart-accuracy-20261206/baseline_val_log_scores.pt')
CONSTRUCTORS = {
    'first': CompactClassifier,
    'second': CompactClassifier,
    'conv_attention': AttentionCNN,
    'dense_spatial': DenseCNN,
    'warm_compact': CompactClassifier,
    'averaged_compact': CompactClassifier,
    'factorized_residual': FactorizedCNN,
}
BRANCH_TEMPERATURE = dict.fromkeys(CONSTRUCTORS, 2.0)
BRANCH_TEMPERATURE['second'] = 2.5
CHECKPOINT_LIMIT = 500_000


def quantize(state, bit_width):
    weights, scales = {}, {}
    for name, value in state.items():
        if value.is_floating_point() and value.ndim >= 2:
            edge = (value.ndim == 4 and value.shape[1] == 1) or name.endswith('classifier.weight')
            limit = 127 if edge else 2 ** (bit_width - 1) - 1
            flat = value.float().flatten(1)
            step = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / limit
            weights[name] = (flat / step).round().clamp(-limit, limit).to(torch.int8).reshape(value.shape)
            scales[name] = step.flatten()
        else:
            weights[name] = value.half() if value.is_floating_point() else value
    return weights, scales


def decode(params):
    weights, scales = params
    result = dict(weights)
    for name, scale in scales.items():
        value = weights[name]
        result[name] = value.float() * scale.reshape((-1,) + (1,) * (value.ndim - 1))
    return result


def unpack_sealed():
    checkpoint = torch.load(SEALED, map_location='cpu', weights_only=True)
    weights = SealedCNN()._unpack(checkpoint['model_state_dict'])
    packed_scales = weights.pop('_packed_scales')
    branches = {name: ({}, {}) for name in ('first', 'second')}
    offset = 0
    for key, value in sorted(weights.items()):
        branch_name, local_name = key.split('.', 1)
        integers, scales = branches[branch_name]
        integers[local_name] = value
        if value.dtype == torch.int8:
            scales[local_name] = packed_scales[offset:offset + len(value)]
            offset += len(value)
    if offset != len(packed_scales):
        raise ValueError('Sealed scales do not match its weights.')
    return branches


def training_checkpoint(name):
    checkpoint = torch.load(ROOT / name / 'best_model.pt', map_location='cpu', weights_only=True)
    if checkpoint['num_classes'] != 10:
        raise ValueError(f'{name} must support all ten classes.')
    return checkpoint['model_state_dict']


def paired_scores(model, images):
    first, flipped = model(torch.cat((images, images.flip((-1,))))).chunk(2)
    return first + flipped


def affine_scores(model, images):
    identity = paired_scores(model, images)
    transformed = torch.zeros_like(identity)
    for rotation, zoom in ((8, .08), (12, .12)):
        views = ((-rotation, 1.0), (rotation, 1.0), (0, 1.0 - zoom), (0, 1.0 + zoom))
        group = sum(paired_scores(model, affine_view(images, angle, scale)) for angle, scale in views)
        transformed = transformed + group
    return (4 * identity + transformed) / 24


def serialized_checkpoint(branches, parameters):
    packed = {torch.int8: [], torch.float16: [], torch.int64: []}
    scales = []
    for params in parameters:
        integers, per_channel = params
        for name, value in sorted(integers.items()):
            packed[value.dtype].append(value.reshape(-1))
            if name in per_channel:
                scales.append(per_channel[name])
    aux = [torch.cat(packed[torch.float16]), torch.cat(packed[torch.int64]), torch.cat(scales)]
    auxiliary = b''.join(value.view(torch.uint8).reshape(value.numel(), value.element_size())
                         .T.contiguous().numpy().tobytes() for value in aux)
    kernels = torch.cat(packed[torch.int8]).numpy().tobytes()
    return {
        '_branch_names': list(branches),
        '_kernel_blob': torch.tensor(bytearray(lzma.compress(kernels)), dtype=torch.uint8),
        '_aux_blob': torch.tensor(bytearray(lzma.compress(auxiliary)), dtype=torch.uint8),
        '_aux_lengths': [value.numel() for value in aux],
    }


def combine(logits, mode, weights, temperatures):
    scores = logits / temperatures[:, None, None]
    if mode == 'probability':
        scores = scores.softmax(dim=-1)
    return (scores * weights[:, None, None]).sum(0)


class Validation:
    def __init__(self, architectures):
        self.loader = torch.utils.data.DataLoader(FashionNPZDataset('data/val.npz'), batch_size=96)
        self.labels = torch.from_numpy(self.loader.dataset.labels)
        reference = torch.load(SEALED_VALIDATION, map_location='cpu', weights_only=True)
        self.baseline = reference.argmax(1).eq(self.labels)
        assert len(self.labels) == 6000 and int(self.baseline.sum()) == 5761
        self.device = torch.device('cuda')
        self.parameters = {}
        self.raw = {name: training_checkpoint(name) for name in architectures}
        if 'warm_compact' in self.raw:
            original = torch.load('runs/compact-residual-augmented/best_model.pt',
                                  map_location='cpu', weights_only=True)['model_state_dict']
            self.raw['averaged_compact'] = {
                key: torch.lerp(original[key].float(), value.float(), .5)
                if value.is_floating_point() else value
                for key, value in self.raw['warm_compact'].items()
            }
        self.sealed = unpack_sealed()
        self.scores = {}
        self.rows = []
        self.best = None

    def params(self, name, bit_width):
        key = (name, bit_width)
        if key not in self.parameters:
            if bit_width == 0:
                self.parameters[key] = self.sealed[name]
            else:
                raw = decode(self.sealed[name]) if name in self.sealed else self.raw[name]
                self.parameters[key] = quantize(raw, bit_width)
        return self.parameters[key]

    @torch.inference_mode()
    def logits(self, name, bit_width, view='affine'):
        key = (name, bit_width, view)
        if key in self.scores:
            return self.scores[key]
        branch = CONSTRUCTORS[name]()
        branch.load_state_dict(decode(self.params(name, bit_width)))
        branch.to(self.device).eval()
        output = []
        for images, _ in self.loader:
            images = images.to(self.device)
            results = affine_scores(branch, images) if view == 'affine' else paired_scores(branch, images) * .5
            output.append(results.cpu())
        result = torch.cat(output)
        self.scores[key] = result
        correct = int(result.argmax(1).eq(self.labels).sum())
        print(f'{name}, {bit_width} bits, {view}: {correct}/{len(self.labels)}', flush=True)
        return result

    def evaluate(self, branch_names, bit_widths, weightings, views=None):
        views = tuple(views or ('affine',) * len(branch_names))
        params = [self.params(name, bits) for name, bits in zip(branch_names, bit_widths)]
        checkpoint = serialized_checkpoint(branch_names, params)
        checkpoint['_views'] = list(views)
        raw_bytes = sum(checkpoint[name].numel() for name in ('_kernel_blob', '_aux_blob'))
        if raw_bytes >= CHECKPOINT_LIMIT:
            print(f'Over size limit: {branch_names}, {bit_widths}', flush=True)
            return
        logits = torch.stack([self.logits(name, bits, view)
                              for name, bits, view in zip(branch_names, bit_widths, views)])
        temperatures = tuple(BRANCH_TEMPERATURE[name] for name in branch_names)
        for weights in weightings:
            for mode in ('probability', 'logit'):
                scores = combine(logits, mode, torch.tensor(weights), torch.tensor(temperatures))
                prediction = scores.argmax(1)
                correct = prediction.eq(self.labels)
                row = {
                    'branches': list(branch_names), 'bits': list(bit_widths),
                    'views': list(views), 'fusion': mode, 'weights': list(weights),
                    'temperatures': list(temperatures), 'correct': int(correct.sum()),
                    'wrong_to_right': int((~self.baseline & correct).sum()),
                    'right_to_wrong': int((self.baseline & ~correct).sum()),
                }
                checkpoint['_fusion'] = {'mode': mode, 'weights': list(weights),
                                         'temperatures': list(temperatures)}
                saved = {
                    'num_classes': 10, 'input_shape': [1, 28, 28],
                    'model_state_dict': checkpoint,
                    'model_name': 'TinyFashionCNN',
                    'metadata': {'val_correct': row['correct'], 'val_samples': len(self.labels),
                                 'best_validation_accuracy': row['correct'] / len(self.labels)},
                }
                buffer = io.BytesIO()
                torch.save(saved, buffer)
                row['checkpoint_bytes'] = buffer.tell()
                row['within_weight_limit'] = row['checkpoint_bytes'] < CHECKPOINT_LIMIT
                self.rows.append(row)
                if row['within_weight_limit'] and (self.best is None or row['correct'] > self.best['correct']):
                    self.best = row
                    (ROOT / 'leading_experiment.pt').write_bytes(buffer.getvalue())
                    torch.save(prediction, ROOT / 'leading_validation_predictions.pt')
                    print(f"Leading candidate: {row['correct']}/{len(self.labels)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attention-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    names = ('conv_attention',) if args.attention_only else ('conv_attention', 'dense_spatial')
    extra = () if args.attention_only else tuple(
        name for name in ('warm_compact', 'factorized_residual') if (ROOT / name / 'best_model.pt').is_file()
    )
    validation = Validation((*names, *extra))
    for name in names:
        validation.evaluate(('first', 'second', name), (0, 0, 7),
                            ((.36, .44, .20), (.315, .385, .30)))
        validation.evaluate(('first', 'second', name), (0, 0, 7), ((.36, .44, .20),),
                            ('affine', 'affine', 'flip'))
        validation.evaluate(('second', name), (0, 7), ((.55, .45),))
    if len(names) == 2:
        validation.evaluate(names, (7, 7), ((.50, .50),))
        validation.evaluate(('second', *names), (0, 7, 7), ((.50, .25, .25),))
        for bits in (5, 6):
            validation.evaluate(('first', 'second', *names), (bits,) * 4,
                                ((.25, .25, .25, .25), (.30, .35, .20, .15)))
    if 'warm_compact' in extra:
        for name in ('warm_compact', 'averaged_compact'):
            validation.evaluate((name, 'second'), (7, 0), ((.45, .55), (.55, .45)))
            validation.evaluate((name, 'second', 'dense_spatial'), (7, 0, 7), ((.36, .44, .20),))
    if 'factorized_residual' in extra:
        validation.evaluate(('factorized_residual',), (8,), ((1.,),))
        for bits in (5, 6):
            validation.evaluate(('factorized_residual', 'second'), (bits, bits), ((.60, .40), (.45, .55)))
    data = {'validation_samples': len(validation.labels), 'baseline_correct': int(validation.baseline.sum()),
            'best': validation.best, 'rows': sorted(validation.rows, key=lambda row: -row['correct'])}
    (ROOT / 'validation_comparison.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    print(json.dumps(validation.best, indent=2), flush=True)


if __name__ == '__main__':
    main()
