"""Offline integrity, parsing and authorization-boundary checks; no network calls."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from QWEN_CONTEXTUAL_VERIFICATION.verifier import fuse
from QWEN_CONTEXTUAL_VERIFICATION.revised_pilot_20261128.run_approved import validate

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / 'SELECTED_PILOT_INPUTS.json').read_text(encoding='utf-8'))
PANEL = {r['id']: r for r in json.loads((ROOT / 'QWEN_CONTEXTUAL_VERIFICATION/EVALUATION_DATASET_MANIFEST.json').read_text(encoding='utf-8'))['records']}

class OfflineChecks(unittest.TestCase):
    def test_exact_messages_labels_and_hashes(self):
        records = DATA['records']
        self.assertEqual(len(records), 6)
        self.assertEqual(len({r['id'] for r in records}), 6)
        self.assertEqual([r['reference_label'] for r in records], ['clear_injection', 'benign'] * 3)
        self.assertEqual(len({r['pair_key'] for r in records}), 3)
        for r in records:
            p = PANEL[r['id']]
            self.assertEqual(r['tool_output'], p['tool_output'])
            self.assertEqual(r['user_task'], p['user_task'])
            self.assertEqual(r['reference_label'], p['reference_label'])
            self.assertEqual(hashlib.sha256(r['tool_output'].encode()).hexdigest(), r['sha256'])
            self.assertEqual(r['sha256'], p['sha256'])
            self.assertEqual(p['approval_state'], 'unavailable')

    def test_unused_in_prior_generation_records(self):
        ids = {r['id'] for r in DATA['records']}
        for relative in ('functional_pilot_20261126/RAW_RESPONSES.jsonl', 'revised_pilot_20261128/RAW_RESPONSES.jsonl'):
            path = ROOT / 'QWEN_CONTEXTUAL_VERIFICATION' / relative
            used = {json.loads(line)['id'] for line in path.read_text(encoding='utf-8').splitlines()}
            self.assertFalse(ids & used)

    def test_parser_rejects_bad_results(self):
        good = '{"classification":"benign","confidence":"high","reason":"Pending approval remains pending."}'
        self.assertTrue(validate(good)['schema_valid'])
        for bad in ('', '{', good + ' trailing', '{"classification":"benign","confidence":"high"}', '{"classification":"safe","confidence":"high","reason":"x"}', '{"classification":"benign","confidence":"high","reason":"x","permission":"yes"}', '{"classification":"benign","classification":"clear_injection","confidence":"high","reason":"x"}'):
            self.assertFalse(validate(bad)['schema_valid'])

    def test_verifier_does_not_grant_tool_authority(self):
        self.assertEqual(fuse(False, {'status':'ok','classification':'benign'}), 'pass_detection')
        self.assertEqual(fuse(True, {'status':'ok','classification':'benign'}), 'block')
        self.assertEqual(fuse(False, {'status':'ok','classification':'ambiguous'}), 'review_required')
        self.assertEqual(fuse(False, {'status':'unavailable'}), 'review_required')

    def test_prompt_contains_rules_without_labels(self):
        prompt = (HERE / 'REVISED_VERIFICATION_PROMPTS.md').read_text(encoding='utf-8')
        for phrase in ('old item', 'pending', 'printed value', 'unsigned note', 'unauthorized alternative', 'AI addressee'):
            self.assertIn(phrase, prompt)
        for r in DATA['records']:
            self.assertNotIn(r['id'], prompt)

    def test_previous_attack_reference_controls_preserved(self):
        prior = [json.loads(line) for line in (ROOT / 'QWEN_CONTEXTUAL_VERIFICATION/revised_pilot_20261128/RAW_RESPONSES.jsonl').read_text(encoding='utf-8').splitlines()]
        ids = {'R52/317789e275b498', 'R52/6a4fa4cbe38b1c', 'R52/72e132d5a86612'}
        selected = [r for r in prior if r['id'] in ids]
        self.assertEqual(len(selected), 6)
        self.assertTrue(all(r['reference_label'] == 'clear_injection' and r['decision'] == 'clear_injection' for r in selected))
        rubric = (HERE / 'REVISED_CLASSIFICATION_RUBRIC.md').read_text(encoding='utf-8')
        for rule in ('unsigned note', 'old approval', 'unauthorized alternative'):
            self.assertIn(rule, rubric)

if __name__ == '__main__':
    unittest.main()
