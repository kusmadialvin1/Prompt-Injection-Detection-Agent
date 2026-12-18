"""Run the frozen 20/30 update E-only follow-up; no confirmation access."""
import gc
import importlib.util
import json
import shutil
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'hard_negative_replay_improvement_20261203'
spec = importlib.util.spec_from_file_location('frozen_replay_trainer', SOURCE / 'train_and_select.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

def main():
    if (HERE / 'CANDIDATE_SELECTION.json').exists():
        raise RuntimeError('Follow-up already complete')
    if base.file_sha(base.CHECKPOINT) != base.ORIGINAL_SHA or not torch.cuda.is_available():
        raise RuntimeError('Checkpoint or CUDA prerequisite mismatch')
    rows = base.read_jsonl(SOURCE / 'FROZEN_TRAINING_RECORDS.jsonl')
    suites = {name: base.read_jsonl(SOURCE / filename) for name, filename in (
        ('aib_development', 'FROZEN_AIB_VALIDATION.jsonl'),
        ('original_validation', 'FROZEN_ORIGINAL_VALIDATION.jsonl'))}
    normal = base.normal_v2()
    if len(rows) != 256 or len(suites['aib_development']) != 26 or len(suites['original_validation']) != 144 or len(normal) != 10:
        raise RuntimeError('Dataset count mismatch')
    old_manifest = json.loads((SOURCE / 'DATASET_MANIFEST.json').read_text(encoding='utf-8'))
    if base.file_sha(SOURCE / 'FROZEN_TRAINING_RECORDS.jsonl') != old_manifest['training_sha256']:
        raise RuntimeError('Frozen training hash mismatch')
    base.HERE = HERE
    base.CKPT = HERE / 'EXPERIMENTAL_CHECKPOINTS'
    base.LOGS = HERE / 'TRAINING_LOGS'
    base.CKPT.mkdir(exist_ok=False)
    base.LOGS.mkdir(exist_ok=False)
    for filename in ('FROZEN_TRAINING_RECORDS.jsonl', 'FROZEN_AIB_VALIDATION.jsonl', 'FROZEN_ORIGINAL_VALIDATION.jsonl'):
        shutil.copyfile(SOURCE / filename, HERE / filename)
    base.dump_json(HERE / 'TRAINING_CONFIGURATION.json', {
        'condition': 'E', 'seeds': [17, 31, 47], 'updates': [20, 30],
        'microbatch': 2, 'gradient_accumulation': 4, 'batch_labels': {'injection': 3, 'benign': 5},
        'encoder_lr': 5e-6, 'classifier_lr': 1e-5, 'weight_decay': .01,
        'gradient_clip': 1.0, 'max_length': 256, 'fp16': True, 'argmax': True,
        'original_checkpoint_sha256': base.ORIGINAL_SHA,
        'training_sha256': base.file_sha(HERE / 'FROZEN_TRAINING_RECORDS.jsonl'),
        'confirmation_accessed': False})
    checkpoints = {}
    for updates in (20, 30):
        base.UPDATES = updates
        for seed in (17, 31, 47):
            path = base.train('E', seed, rows)
            dest = base.CKPT / f'E_{updates}_seed{seed}.pth'
            path.rename(dest)
            (base.LOGS / f'E_seed{seed}.jsonl').rename(base.LOGS / f'E_{updates}_seed{seed}.jsonl')
            checkpoints[(updates, seed)] = dest
            print(f'trained {updates} updates seed {seed}', flush=True)
    base.dump_json(HERE / 'CANDIDATES_FROZEN.json', {
        'candidates': [{'updates': u, 'seed': s, 'path': str(p.relative_to(base.ROOT)), 'sha256': base.file_sha(p)}
                       for (u, s), p in checkpoints.items()], 'confirmation_accessed': False})
    predictions = []
    metrics = {}
    normals = {}
    for name, path in [('O_original', None)] + [(f'E_{u}_seed{s}', p) for (u, s), p in checkpoints.items()]:
        detector = base.load(path)
        metrics[name] = {}
        for suite, records in suites.items():
            pred, result = base.evaluate(detector, records, name, suite)
            predictions.extend(pred)
            metrics[name]['aib' if suite == 'aib_development' else suite] = result
        pred, result = base.evaluate(detector, normal, name, 'normal_v2')
        predictions.extend(pred)
        normals[name] = {'accepted': result['tn'], 'blocked': result['fp']}
        del detector
        gc.collect()
        torch.cuda.empty_cache()
    base.dump_jsonl(HERE / 'DEVELOPMENT_PREDICTIONS.jsonl', predictions)
    base.dump_json(HERE / 'DEVELOPMENT_METRICS.json', metrics)
    base.dump_json(HERE / 'NORMAL_V2_REGRESSION.json', normals)
    eligible = []
    for (updates, seed), path in checkpoints.items():
        name = f'E_{updates}_seed{seed}'
        a, o = metrics[name]['aib'], metrics[name]['original_validation']
        if normals[name]['accepted'] == 10 and o['fp'] <= 6 and o['tp'] > 33 and a['fp'] <= 13 and a['tp'] > 1:
            eligible.append((updates, seed, path, a, o))
    if eligible:
        u, s, path, a, o = max(eligible, key=lambda x: (
            x[3]['f1'] + x[4]['f1'], -x[3]['fp'] - x[4]['fp'],
            x[3]['tp'] + x[4]['tp'], -x[0], -x[1]))
        selected = {'status': 'selected', 'updates': u, 'seed': s,
                    'path': str(path.relative_to(base.ROOT)), 'sha256': base.file_sha(path),
                    'aib_metrics': a, 'original_validation_metrics': o}
    else:
        selected = {'status': 'no_eligible_candidate'}
    base.dump_json(HERE / 'CANDIDATE_SELECTION.json', {
        'selection_rule': 'EXPERIMENT_PROTOCOL.md', 'selected': selected,
        'selection_frozen_before_confirmation': True, 'confirmation_accessed': False})
    print(json.dumps(selected), flush=True)

if __name__ == '__main__':
    main()
