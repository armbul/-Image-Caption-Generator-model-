"""Shared patch encoder and decoder-state-conditioned spatial attention."""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import numpy as np

from .model import CaptionRNN, VOCABULARY, image_features, _log_softmax


def patch_features(features):
    """Sixteen 2x2 RGB means plus row/column coordinates, in row-major order."""
    image = image_features(np.asarray(features, dtype=np.float64).reshape(8, 8, 3)).reshape(8, 8, 3)
    means = image.reshape(4, 2, 4, 2, 3).mean(axis=(1, 3)).reshape(16, 3)
    row, col = np.meshgrid(np.linspace(-1, 1, 4), np.linspace(-1, 1, 4), indexing='ij')
    return np.column_stack((means, row.ravel(), col.ravel()))


class SpatialCaptionRNN(CaptionRNN):
    def __init__(self, hidden_dim=16, embedding_dim=8, seed=7, attention_mode='learned'):
        if attention_mode not in ('learned', 'uniform'):
            raise ValueError('attention_mode must be learned or uniform')
        super().__init__(hidden_dim=hidden_dim, embedding_dim=embedding_dim, seed=seed)
        del self.params['image_weight'], self.params['image_bias']
        rng = np.random.default_rng(seed + 1)
        self.params.update(
            region_weight=rng.normal(0, 1 / np.sqrt(5), (5, hidden_dim)),
            region_bias=np.zeros(hidden_dim),
            query_weight=rng.normal(0, 1 / np.sqrt(hidden_dim), (hidden_dim, hidden_dim)),
            context_weight=rng.normal(0, 1 / np.sqrt(hidden_dim), (hidden_dim, hidden_dim)),
        )
        self.config = dict(hidden_dim=hidden_dim, embedding_dim=embedding_dim, attention_mode=attention_mode)

    def _regions(self, features):
        patches = patch_features(features)
        return patches, np.tanh(patches @ self.params['region_weight'] + self.params['region_bias'])

    def _step(self, regions, previous, token):
        p = self.params
        query = previous @ p['query_weight']
        if self.config['attention_mode'] == 'uniform':
            alpha = np.full(len(regions), 1 / len(regions))
        else:
            alpha = np.exp(_log_softmax(regions @ query / np.sqrt(self.config['hidden_dim'])))
        context = alpha @ regions
        h = np.tanh(p['embedding'][token] @ p['input_weight'] + previous @ p['recurrent_weight']
                    + context @ p['context_weight'] + p['hidden_bias'])
        return h, alpha, query, context

    def _prefix(self, features, prefix):
        prefix = self._sequence(prefix, complete=False)
        _, regions = self._regions(features)
        h = regions.mean(axis=0)
        weights = []
        for token in prefix:
            h, alpha, _, _ = self._step(regions, h, token)
            weights.append(alpha)
        log_probs = _log_softmax(h @ self.params['output_weight'] + self.params['output_bias'])
        return log_probs, np.array(weights)

    def next_log_probs(self, features, prefix):
        return self._prefix(features, prefix)[0]

    def cached_decoder(self, features, *, max_entries=128, max_bytes=None, stats=None):
        """Bind one image to a bounded prefix cache for a single inference run."""
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError('max_entries must be positive')
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 1):
            raise ValueError('max_bytes must be a positive integer')
        if stats is not None and (type(stats) is not dict or stats):
            raise ValueError('stats must be an empty dictionary')
        _, regions = self._regions(features)
        initial = regions.mean(axis=0)
        states = OrderedDict()
        params = self.params
        if stats is not None:
            stats.update(image_encodes=1, requests=0, exact_hits=0, ancestor_hits=0,
                         cold_starts=0, recurrent_steps=0, evictions=0, peak_entries=0,
                         state_bytes=initial.nbytes, current_bytes=0, peak_bytes=0)

        def next_scores(prefix):
            prefix = self._sequence(prefix, complete=False)
            exact = prefix in states
            ancestor = prefix
            while ancestor and ancestor not in states:
                ancestor = ancestor[:-1]
            if stats is not None:
                stats['requests'] += 1
                stats['exact_hits' if exact else 'ancestor_hits' if ancestor else 'cold_starts'] += 1
            if ancestor:
                hidden = states[ancestor]
                states.move_to_end(ancestor)
            else:
                hidden = initial
            for size in range(len(ancestor) + 1, len(prefix) + 1):
                hidden, _, _, _ = self._step(regions, hidden, prefix[size - 1])
                if stats is not None: stats['recurrent_steps'] += 1
                states[prefix[:size]] = hidden
                if stats is not None: stats['current_bytes'] += hidden.nbytes
                while len(states) > max_entries or (max_bytes is not None and sum(v.nbytes for v in states.values()) > max_bytes):
                    _, evicted = states.popitem(last=False)
                    if stats is not None: stats['evictions'] += 1
                    if stats is not None: stats['current_bytes'] -= evicted.nbytes
                if stats is not None:
                    stats['peak_entries'] = max(stats['peak_entries'], len(states))
                    stats['peak_bytes'] = max(stats['peak_bytes'], stats['current_bytes'])
            return _log_softmax(hidden @ params['output_weight'] + params['output_bias'])

        return next_scores

    def attention_for_prefix(self, features, prefix):
        """Rows align with consumed prefix tokens; columns with the 4x4 patch grid."""
        return self._prefix(features, prefix)[1]

    def loss_and_gradients(self, features, sequences):
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != 192:
            raise ValueError('Expected feature matrix with 192 columns')
        sequences = [self._sequence(s, complete=True) for s in sequences]
        if not sequences or len(sequences) != len(features):
            raise ValueError('Need one nonempty caption per image')
        p = self.params
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        tokens = sum(len(s) - 1 for s in sequences)
        loss = 0.0
        scale = np.sqrt(self.config['hidden_dim'])
        for image, ids in zip(features, sequences):
            patches, regions = self._regions(image)
            h = regions.mean(axis=0)
            cache = []
            for token, target in zip(ids[:-1], ids[1:]):
                previous = h
                h, alpha, query, context = self._step(regions, previous, token)
                log_probs = _log_softmax(h @ p['output_weight'] + p['output_bias'])
                loss -= log_probs[target] / tokens
                dz = np.exp(log_probs)
                dz[target] -= 1
                cache.append((token, previous, h, alpha, query, context, dz / tokens))
            dh = np.zeros(self.config['hidden_dim'])
            dr = np.zeros_like(regions)
            for token, previous, h, alpha, query, context, dz in reversed(cache):
                grads['output_weight'] += np.outer(h, dz)
                grads['output_bias'] += dz
                da = (dh + dz @ p['output_weight'].T) * (1 - h * h)
                grads['input_weight'] += np.outer(p['embedding'][token], da)
                grads['embedding'][token] += da @ p['input_weight'].T
                grads['recurrent_weight'] += np.outer(previous, da)
                grads['hidden_bias'] += da
                grads['context_weight'] += np.outer(context, da)
                dc = da @ p['context_weight'].T
                dr += np.outer(alpha, dc)
                dh = da @ p['recurrent_weight'].T
                if self.config['attention_mode'] == 'learned':
                    dalpha = regions @ dc
                    ds = alpha * (dalpha - alpha @ dalpha)
                    dr += np.outer(ds, query) / scale
                    dq = ds @ regions / scale
                    grads['query_weight'] += np.outer(previous, dq)
                    dh += dq @ p['query_weight'].T
            dr += dh / len(regions)  # Initial hidden state is the region mean.
            encoded = dr * (1 - regions * regions)
            grads['region_weight'] += patches.T @ encoded
            grads['region_bias'] += encoded.sum(axis=0)
        return float(loss), grads

    def save(self, path):
        metadata = {'format': 1, 'architecture': 'spatial-rnn', 'config': self.config,
                    'vocabulary': VOCABULARY}
        with Path(path).open('wb') as output:
            np.savez_compressed(output, metadata=np.array(json.dumps(metadata)), **self.params)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data['metadata']))
            if (metadata.get('format') != 1 or metadata.get('architecture') != 'spatial-rnn'
                    or metadata.get('vocabulary') != list(VOCABULARY)):
                raise ValueError('Unsupported spatial checkpoint')
            model = cls(**metadata['config'])
            if set(data.files) != {'metadata', *model.params}:
                raise ValueError('Spatial checkpoint parameter names differ')
            for name, expected in model.params.items():
                value = data[name]
                if value.shape != expected.shape or value.dtype.kind != 'f' or not np.isfinite(value).all():
                    raise ValueError(f'Invalid spatial checkpoint parameter: {name}')
                model.params[name] = value.astype(np.float64, copy=True)
        return model

