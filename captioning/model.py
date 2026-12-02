"""Small image-conditioned tanh RNN with explicit teacher-forced BPTT."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

VOCABULARY = ('<bos>', '<eos>', 'red', 'green', 'blue', 'square')


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer')


def image_features(image):
    """Flatten an 8x8 RGB float image; no learned or pretrained encoder."""
    image = np.asarray(image, dtype=np.float64)
    if image.shape != (8, 8, 3) or not np.isfinite(image).all() or ((image < 0) | (image > 1)).any():
        raise ValueError('Expected finite 8x8x3 RGB values in [0, 1]')
    return image.reshape(192).copy()


def _log_softmax(logits):
    shifted = logits - np.max(logits)
    return shifted - np.log(np.exp(shifted).sum())


class CaptionRNN:
    def __init__(self, image_dim=192, hidden_dim=16, embedding_dim=8, seed=7):
        for name, value in [('image_dim', image_dim), ('hidden_dim', hidden_dim), ('embedding_dim', embedding_dim)]:
            _positive(value, name)
        self.config = dict(image_dim=image_dim, hidden_dim=hidden_dim, embedding_dim=embedding_dim)
        rng = np.random.default_rng(seed)
        def weight(shape, scale):
            return rng.normal(0, scale, shape)
        self.params = {
            'embedding': weight((len(VOCABULARY), embedding_dim), 0.15),
            'image_weight': weight((image_dim, hidden_dim), 1 / np.sqrt(image_dim)),
            'image_bias': np.zeros(hidden_dim),
            'input_weight': weight((embedding_dim, hidden_dim), 1 / np.sqrt(embedding_dim)),
            'recurrent_weight': weight((hidden_dim, hidden_dim), 1 / np.sqrt(hidden_dim)),
            'hidden_bias': np.zeros(hidden_dim),
            'output_weight': weight((hidden_dim, len(VOCABULARY)), 1 / np.sqrt(hidden_dim)),
            'output_bias': np.zeros(len(VOCABULARY)),
        }

    def _features(self, features):
        features = np.asarray(features, dtype=np.float64)
        if features.shape != (self.config['image_dim'],) or not np.isfinite(features).all():
            raise ValueError('Invalid image feature vector')
        return features

    def _sequence(self, ids, *, complete):
        ids = tuple(ids)
        if (len(ids) < (2 if complete else 1) or any(type(i) is not int or not 0 <= i < len(VOCABULARY) for i in ids)
                or ids[0] != 0 or 0 in ids[1:] or 1 in ids[:-1] or (complete and ids[-1] != 1)
                or (not complete and 1 in ids)):
            raise ValueError('Expected BOS prefix with valid IDs and EOS only at end of training sequence')
        return ids

    def next_log_probs(self, features, prefix):
        features = self._features(features)
        prefix = self._sequence(prefix, complete=False)
        p = self.params
        h = np.tanh(features @ p['image_weight'] + p['image_bias'])
        for token in prefix:
            h = np.tanh(p['embedding'][token] @ p['input_weight'] + h @ p['recurrent_weight'] + p['hidden_bias'])
        return _log_softmax(h @ p['output_weight'] + p['output_bias'])

    def loss_and_gradients(self, features, sequences):
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != self.config['image_dim'] or not np.isfinite(features).all():
            raise ValueError('Invalid feature matrix')
        sequences = [self._sequence(s, complete=True) for s in sequences]
        if not sequences or len(sequences) != len(features):
            raise ValueError('Need one nonempty caption sequence per feature vector')
        p = self.params
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        total_tokens = sum(len(s) - 1 for s in sequences)
        loss = 0.0
        for image, ids in zip(features, sequences):
            h0 = np.tanh(image @ p['image_weight'] + p['image_bias'])
            h = h0
            cache = []
            for token, target in zip(ids[:-1], ids[1:]):
                previous = h
                h = np.tanh(p['embedding'][token] @ p['input_weight'] + previous @ p['recurrent_weight'] + p['hidden_bias'])
                log_probs = _log_softmax(h @ p['output_weight'] + p['output_bias'])
                loss -= log_probs[target] / total_tokens
                dz = np.exp(log_probs)
                dz[target] -= 1
                cache.append((token, previous, h, dz / total_tokens))
            dh = np.zeros(self.config['hidden_dim'])
            for token, previous, h, dz in reversed(cache):
                grads['output_weight'] += np.outer(h, dz)
                grads['output_bias'] += dz
                da = (dh + dz @ p['output_weight'].T) * (1 - h * h)
                grads['input_weight'] += np.outer(p['embedding'][token], da)
                grads['recurrent_weight'] += np.outer(previous, da)
                grads['hidden_bias'] += da
                grads['embedding'][token] += da @ p['input_weight'].T
                dh = da @ p['recurrent_weight'].T
            di = dh * (1 - h0 * h0)
            grads['image_weight'] += np.outer(image, di)
            grads['image_bias'] += di
        return float(loss), grads

    def fit(self, features, sequences, *, epochs=300, learning_rate=0.02, clip_norm=5.0):
        _positive(epochs, 'epochs')
        if (not np.isfinite(learning_rate) or learning_rate <= 0 or not np.isfinite(clip_norm) or clip_norm <= 0):
            raise ValueError('Learning rate and clip norm must be finite and positive')
        # Moments intentionally start afresh on every fit call.
        first = {k: np.zeros_like(v) for k, v in self.params.items()}
        second = {k: np.zeros_like(v) for k, v in self.params.items()}
        history = []
        for step in range(1, epochs + 1):
            loss, gradients = self.loss_and_gradients(features, sequences)
            norm = np.sqrt(sum(np.sum(g * g) for g in gradients.values()))
            if not np.isfinite(loss) or not np.isfinite(norm):
                raise ValueError('Nonfinite training loss or gradient')
            scale = min(1.0, clip_norm / max(float(norm), 1e-12))
            for name, value in self.params.items():
                g = gradients[name] * scale
                first[name] = 0.9 * first[name] + 0.1 * g
                second[name] = 0.999 * second[name] + 0.001 * g * g
                value -= learning_rate * (first[name] / (1 - 0.9 ** step)) / (np.sqrt(second[name] / (1 - 0.999 ** step)) + 1e-8)
            history.append(loss)
        return history

    def save(self, path):
        metadata = json.dumps({'format': 1, 'config': self.config, 'vocabulary': VOCABULARY})
        with Path(path).open('wb') as output:
            np.savez_compressed(output, metadata=np.array(metadata), **self.params)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data['metadata']))
            if metadata.get('format') != 1 or metadata.get('vocabulary') != list(VOCABULARY):
                raise ValueError('Unsupported checkpoint format or vocabulary')
            model = cls(**metadata['config'])
            if set(data.files) != {'metadata', *model.params}:
                raise ValueError('Checkpoint parameter names differ')
            for name, expected in model.params.items():
                value = data[name]
                if value.shape != expected.shape or value.dtype.kind != 'f' or not np.isfinite(value).all():
                    raise ValueError(f'Invalid checkpoint parameter: {name}')
                model.params[name] = value.astype(np.float64, copy=True)
        return model
