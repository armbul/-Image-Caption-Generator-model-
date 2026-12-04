"""Offline, hash-pinned RGB JSON datasets with exact-pixel split isolation."""
from __future__ import annotations

from dataclasses import dataclass
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from .model import CaptionRNN, VOCABULARY, image_features
from .search import SearchConfig, greedy_search

SPLITS = ('train', 'validation', 'test')
LICENSES = ('MIT', 'CC0-1.0', 'CC-BY-4.0')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def _json(data):
    def reject(value):
        raise ValueError(f'Nonstandard JSON constant: {value}')
    return json.loads(data, object_pairs_hook=_pairs, parse_constant=reject)


def _local(root, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError('Expected a relative local file path')
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Dataset file escapes manifest directory')
    return path


def _pinned(path, expected):
    if (not isinstance(expected, str) or len(expected) != 64
            or any(c not in '0123456789abcdef' for c in expected)):
        raise ValueError('Expected lowercase SHA-256 digest')
    data = path.read_bytes()
    if sha256(data) != expected:
        raise ValueError(f'SHA-256 mismatch: {path.name}')
    return data


@dataclass
class CaptionRecord:
    image: str
    split: str
    features: np.ndarray
    token_ids: tuple[int, ...]
    pixel_sha256: str
    image_sha256: str


@dataclass
class CaptionDataset:
    records: list[CaptionRecord]
    provenance: dict

    def partition(self, split):
        if split not in SPLITS:
            raise ValueError('Unknown split')
        records = [r for r in self.records if r.split == split]
        return np.array([r.features for r in records]), [r.token_ids for r in records]


def load_dataset(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    raw_manifest = manifest_path.read_bytes()
    manifest = _json(raw_manifest)
    if not isinstance(manifest, dict) or type(manifest.get('format')) is not int or manifest['format'] != 1:
        raise ValueError('Expected dataset manifest format 1')
    for key in ('source', 'attribution'):
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            raise ValueError(f'Missing declaration: {key}')
    if manifest.get('license') not in LICENSES:
        raise ValueError('Unsupported declared license')
    if manifest.get('rights_reviewed') is not True or manifest.get('privacy_reviewed') is not True:
        raise ValueError('Explicit rights and privacy review declarations required')
    if type(manifest.get('synthetic')) is not bool:
        raise ValueError('Explicit synthetic boolean required')
    root = manifest_path.parent
    raw_records = _pinned(_local(root, manifest.get('records')), manifest.get('records_sha256'))
    records, groups, caption_pairs = [], {}, set()
    for line_number, line in enumerate(raw_records.decode('utf-8').splitlines(), 1):
        try:
            row = _json(line)
            if not isinstance(row, dict) or set(row) != {'image', 'image_sha256', 'split', 'caption'}:
                raise ValueError('Expected image, image_sha256, split and caption fields')
            if not isinstance(row['split'], str) or row['split'] not in SPLITS:
                raise ValueError('Unknown split')
            image_path = _local(root, row['image'])
            raw_image = _pinned(image_path, row['image_sha256'])
            image_json = _json(raw_image)
            pixels = np.asarray(image_json)
            if pixels.dtype.kind not in 'iuf' or any(isinstance(v, bool) for v in np.asarray(image_json, dtype=object).flat):
                raise ValueError('RGB values must be JSON numbers')
            features = image_features(pixels)
            features[features == 0] = 0.0  # Canonicalize signed zero before hashing.
            pixel_hash = sha256(features.astype('<f8').tobytes())
            if pixel_hash in groups and groups[pixel_hash] != row['split']:
                raise ValueError('Identical pixels occur across splits')
            groups[pixel_hash] = row['split']
            if not isinstance(row['caption'], str):
                raise ValueError('Caption must be text')
            words = row['caption'].split()
            if not words or any(w not in VOCABULARY[2:] for w in words):
                raise ValueError('Caption is empty or outside fixed model vocabulary')
            ids = (0, *(VOCABULARY.index(w) for w in words), 1)
            pair = (pixel_hash, ids)
            if pair in caption_pairs:
                raise ValueError('Duplicate image-caption pair')
            caption_pairs.add(pair)
            records.append(CaptionRecord(row['image'], row['split'], features, ids,
                                         pixel_hash, row['image_sha256']))
        except (ValueError, TypeError, OSError) as error:
            raise ValueError(f'Record line {line_number}: {error}') from error
    if set(r.split for r in records) != set(SPLITS):
        raise ValueError('All three splits must be nonempty')
    records.sort(key=lambda r: (r.split, r.pixel_sha256, r.token_ids))
    provenance = {key: manifest[key] for key in ('source', 'attribution', 'license', 'synthetic',
                                               'rights_reviewed', 'privacy_reviewed')}
    provenance.update(manifest_sha256=sha256(raw_manifest), records_sha256=sha256(raw_records))
    return CaptionDataset(records, provenance)


def train_dataset(manifest, output, *, epochs=300, seed=7, architecture='flat'):
    if architecture not in ('flat', 'spatial', 'uniform'):
        raise ValueError('Unknown architecture')
    dataset = load_dataset(manifest)  # Validate everything before creating output.
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if architecture == 'flat':
        model = CaptionRNN(seed=seed)
    else:
        from .spatial import SpatialCaptionRNN
        model = SpatialCaptionRNN(seed=seed, attention_mode='learned' if architecture == 'spatial' else 'uniform')
    x, y = dataset.partition('train')
    initial = model.loss_and_gradients(x, y)[0]
    model.fit(x, y, epochs=epochs)
    model.save(output / 'model.npz')
    restored = type(model).load(output / 'model.npz')
    metrics = {}
    config = SearchConfig(len(VOCABULARY), 0, 1, max_new_tokens=8)
    for split in SPLITS:
        x, y = dataset.partition(split)
        predictions = []
        for features, ids in zip(x, y):
            h = greedy_search(lambda prefix: restored.next_log_probs(features, prefix), config)
            predictions.append({'expected_ids': ids[1:], 'predicted_ids': h.token_ids,
                                'ended': h.ended, 'exact_match': h.token_ids == ids[1:]})
        metrics[split] = {'caption_records': len(y), 'unique_images': len({r.pixel_sha256 for r in dataset.records if r.split == split}),
                          'token_nll': restored.loss_and_gradients(x, y)[0],
                          'exact_matches': sum(p['exact_match'] for p in predictions), 'predictions': predictions}
    report = {'provenance': dataset.provenance, 'seed': seed, 'epochs': epochs,
              'learning_rate': 0.02, 'clip_norm': 5.0, 'max_new_tokens': 8,
              'architecture': architecture, 'parameter_count': sum(v.size for v in model.params.values()),
              'initial_training_token_nll': initial, 'splits': metrics,
              'images': [{'image': r.image, 'split': r.split, 'image_sha256': r.image_sha256,
                          'pixel_sha256': r.pixel_sha256} for r in dataset.records],
              'scope': 'Caller-declared source; exact-pixel isolation only; no independent rights verification or benchmark claim'}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True, help='New output directory')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--architecture', choices=('flat', 'spatial', 'uniform'), default='flat')
    args = parser.parse_args()
    try:
        report = train_dataset(args.manifest, args.output, epochs=args.epochs, seed=args.seed, architecture=args.architecture)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f'error: {error}\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
