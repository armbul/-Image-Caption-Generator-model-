import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import numpy as np

from captioning.dataset import load_dataset, train_dataset, sha256
from captioning.model import CaptionRNN

FIXTURE = Path(__file__).resolve().parents[1] / 'examples/rgb_dataset'


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'data'
        shutil.copytree(FIXTURE, self.root)
        self.manifest = self.root / 'manifest.json'

    def rows(self):
        return [json.loads(line) for line in (self.root / 'captions.jsonl').read_text().splitlines()]

    def write_rows(self, rows):
        data = ('\n'.join(json.dumps(row) for row in rows) + '\n').encode()
        (self.root / 'captions.jsonl').write_bytes(data)
        manifest = json.loads(self.manifest.read_text())
        manifest['records_sha256'] = sha256(data)
        self.manifest.write_text(json.dumps(manifest))

    def test_fixture_partitions_and_provenance(self):
        dataset = load_dataset(self.manifest)
        self.assertEqual([len(dataset.partition(s)[1]) for s in ('train', 'validation', 'test')], [6, 3, 3])
        self.assertEqual(dataset.partition('train')[0].shape, (6, 192))
        self.assertEqual(dataset.provenance['manifest_sha256'], sha256(self.manifest.read_bytes()))
        self.assertEqual(dataset.provenance['records_sha256'], sha256((self.root / 'captions.jsonl').read_bytes()))
        self.assertTrue(dataset.provenance['synthetic'])
        self.assertEqual(len({r.pixel_sha256 for r in dataset.records}), 12)

    def test_required_review_declarations(self):
        original = json.loads(self.manifest.read_text())
        for change in [{'license': 'unknown'}, {'source': ''}, {'attribution': ''},
                       {'synthetic': 1}, {'privacy_reviewed': False}, {'rights_reviewed': 1}, {'format': True}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.manifest.write_text(json.dumps({**original, **change}))
                load_dataset(self.manifest)

    def test_records_and_image_hash_pins(self):
        records = self.root / 'captions.jsonl'
        original = records.read_bytes()
        records.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            load_dataset(self.manifest)
        records.write_bytes(original)
        image = self.root / self.rows()[0]['image']
        image.write_bytes(image.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'Record line 1: SHA-256 mismatch'):
            load_dataset(self.manifest)

    def test_pixel_alias_across_splits_rejected_even_with_different_bytes(self):
        rows = self.rows()
        pixels = json.loads((self.root / rows[0]['image']).read_text())
        # Different file bytes, same numeric pixels and a different split.
        data = json.dumps(pixels, indent=1).encode()
        (self.root / 'alias.json').write_bytes(data)
        rows[-1].update(image='alias.json', image_sha256=sha256(data))
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, 'Identical pixels occur across splits'):
            load_dataset(self.manifest)

    def test_multiple_captions_stay_grouped_and_duplicates_rejected(self):
        rows = self.rows()
        rows.append({**rows[0], 'caption': 'red red square'})
        self.write_rows(rows)
        dataset = load_dataset(self.manifest)
        self.assertEqual(len(dataset.partition('train')[1]), 7)
        self.assertEqual(len({r.pixel_sha256 for r in dataset.records}), 12)
        rows.append({**rows[0], 'caption': '  red  square '})
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, 'Duplicate image-caption pair'):
            load_dataset(self.manifest)

    def test_escaping_paths_rejected_including_symlinks(self):
        rows = self.rows()
        outside = self.root.parent / 'outside.json'
        shutil.copyfile(self.root / rows[0]['image'], outside)
        (self.root / 'link.json').symlink_to(outside)
        for path in ['../outside.json', str(outside), 'link.json']:
            with self.subTest(path=path), self.assertRaises(ValueError):
                changed = [dict(r) for r in rows]
                changed[0]['image'] = path
                self.write_rows(changed)
                load_dataset(self.manifest)

    def test_caption_split_schema_and_numeric_pixels(self):
        rows = self.rows()
        for change in [{'caption': ''}, {'caption': 'a dog'}, {'caption': '<bos> red'},
                       {'caption': 3}, {'split': 'training'}, {'extra': 1}]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'Record line 1'):
                changed = [dict(r) for r in rows]
                changed[0].update(change)
                self.write_rows(changed)
                load_dataset(self.manifest)
        mixed_bool = np.zeros((8, 8, 3)).tolist()
        mixed_bool[0][0][0] = True
        for pixels in ([[[0]]], np.full((8, 8, 3), 255).tolist(),
                       np.full((8, 8, 3), '0').tolist(), mixed_bool):
            data = json.dumps(pixels).encode()
            (self.root / 'bad.json').write_bytes(data)
            changed = [dict(r) for r in rows]
            changed[0].update(image='bad.json', image_sha256=sha256(data))
            self.write_rows(changed)
            with self.assertRaisesRegex(ValueError, 'Record line 1'):
                load_dataset(self.manifest)

    def test_all_splits_required(self):
        self.write_rows([r for r in self.rows() if r['split'] != 'test'])
        with self.assertRaisesRegex(ValueError, 'All three splits'):
            load_dataset(self.manifest)

    def test_strict_json_duplicate_keys_and_constants(self):
        self.manifest.write_text('{"format":1,"format":1}')
        with self.assertRaisesRegex(ValueError, 'Duplicate JSON key'):
            load_dataset(self.manifest)
        self.manifest.write_text('{"format": NaN}')
        with self.assertRaisesRegex(ValueError, 'Nonstandard JSON'):
            load_dataset(self.manifest)

    def test_heldout_caption_changes_do_not_change_fit(self):
        a, b = self.root.parent / 'a', self.root.parent / 'b'
        train_dataset(self.manifest, a, epochs=3)
        rows = self.rows()
        for row in rows:
            if row['split'] != 'train':
                row['caption'] = 'blue blue blue'
        self.write_rows(rows)
        train_dataset(self.manifest, b, epochs=3)
        ma, mb = CaptionRNN.load(a / 'model.npz'), CaptionRNN.load(b / 'model.npz')
        for name in ma.params:
            np.testing.assert_array_equal(ma.params[name], mb.params[name])

    def test_record_order_independence(self):
        a = load_dataset(self.manifest)
        self.write_rows(list(reversed(self.rows())))
        b = load_dataset(self.manifest)
        for split in ('train', 'validation', 'test'):
            np.testing.assert_array_equal(a.partition(split)[0], b.partition(split)[0])
            self.assertEqual(a.partition(split)[1], b.partition(split)[1])

    def test_cli_report_checkpoint_and_output_protection(self):
        output = self.root.parent / 'run'
        command = [sys.executable, '-m', 'captioning.dataset', '--manifest', str(self.manifest), '--output', str(output)]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        report = json.loads(result.stdout)
        self.assertEqual(report, json.loads((output / 'report.json').read_text()))
        self.assertEqual(report['splits']['test']['exact_matches'], 3)
        self.assertLess(report['splits']['train']['token_nll'], report['initial_training_token_nll'])
        before = (output / 'model.npz').read_bytes()
        again = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(again.returncode, 2)
        self.assertEqual((output / 'model.npz').read_bytes(), before)
        self.write_rows([self.rows()[0]])
        invalid_output = self.root.parent / 'invalid'
        with self.assertRaises(ValueError):
            train_dataset(self.manifest, invalid_output)
        self.assertFalse(invalid_output.exists())
