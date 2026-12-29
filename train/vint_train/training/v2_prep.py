"""CPU-only preflight for the frozen v2 split. No policy inference."""
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from vint_train.data.simulation import load_manifest, load_action_statistics, file_sha256
from vint_train.data.trajectory_regions import load_region_statistics

TRAIN = Path(__file__).resolve().parents[2]
ROOT = TRAIN.parent / 'datasets/simulation/sr_nomad_fisheye_v2'
OUT = TRAIN / 'logs/v2_pilot'
PREP = OUT / 'prep'
FINGERPRINT = '8157f68e4d7fa5337b95c584d3e6ea4545b14eb6360d957d71d0c3391fbea5f3'


def base_config():
    config = yaml.safe_load((TRAIN / 'config/sr_nomad_fisheye_v2.yaml').read_text())
    for key, path in config['simulation'].items():
        config['simulation'][key] = str((TRAIN / path).resolve())
    assert Path(config['simulation']['manifest']).parent == ROOT
    return config


def validation_group_indices(rows):
    """Select all candidates of the original 256 Town04 decision groups in order."""
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["decision_id"], []).append(index)
    selected = np.random.default_rng(10393).choice(sorted(groups), 256, replace=False)
    return np.array([index for key in selected for index in groups[key]], dtype=np.int64)


def validate():
    start = time.monotonic()
    cfg = base_config()
    bundle = load_manifest(ROOT / 'manifest.json')
    if bundle['fingerprint'] != FINGERPRINT:
        raise ValueError('Unexpected v2 fingerprint')
    load_action_statistics(ROOT / 'action_stats.json', bundle, 3, 8)
    load_region_statistics(ROOT / 'trajectory_region_statistics.json', bundle, cfg)
    counts = {s: len(rows) for s, rows in bundle['relations'].items()}
    panel = PREP / 'rd_validation.npy'
    np.save(panel, validation_group_indices(bundle['relations']['validation']))
    data = {'fingerprint': FINGERPRINT, 'manifest':bundle['manifest'], 'files':bundle['file_hashes'],
            'valid_sha256':file_sha256(panel),
            'relations':counts, 'duration_s':time.monotonic()-start,
            'inputs':{n:file_sha256(ROOT / n) for n in ('action_stats.json','trajectory_region_statistics.json',
                                                        'manifest.json','relations/train_turns.npz')}}
    (PREP / 'verified.json').write_text(json.dumps(data, indent=2))
    print(counts, data['duration_s'])


def cache():
    from vint_train.training.simulation_train import build_action_dataset
    torch.set_num_threads(1)
    start = time.monotonic()
    cfg = base_config()
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    audit = json.loads((ROOT / 'reports/export_audit.json').read_text())
    assert audit['data_fingerprint'] == FINGERPRINT
    cfg['action_scale_m'] = manifest['action_scale_m']
    bundle = dict(path=ROOT / 'manifest.json', root=ROOT, manifest=manifest, fingerprint=FINGERPRINT,
                  trajectories={s:d['trajectories'] for s,d in manifest['splits'].items()})
    report = {'fingerprint': FINGERPRINT, 'splits':{}}
    for split in ['train','validation']:
        from vint_train.data.data_utils import get_data_path, img_path_to_data
        dataset = build_action_dataset(bundle,split,cfg)
        assert len(dataset.goals_index)==audit['split_frames'][split]
        for i in np.linspace(0,len(dataset.goals_index)-1,100,dtype=int):
            path = get_data_path(str(ROOT), *dataset.goals_index[i])
            assert torch.equal(dataset.cached_image(path),img_path_to_data(path,cfg['image_size'],
                                                     image_preprocessing=cfg['image_preprocessing']))
        dataset._image_cache.close()
        report['splits'][split] = dict(images=len(dataset.goals_index),windows=len(dataset),
                    path=dataset._image_cache_path, spot_check=100)
        print(report)
    report['duration_s'] = time.monotonic()-start
    (PREP/'cache.json').write_text(json.dumps(report, indent=2))


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('validate','cache'))
    PREP.mkdir(exist_ok=True,parents=True)
    {'validate':validate, 'cache':cache}[parser.parse_args().task]()
