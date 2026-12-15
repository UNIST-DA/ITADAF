"""Split files: loading, and generation of the colon / fundus splits.

Source split : {'train_set': [run -> indices], 'val_set': [...], 'test_set': [...]}
Target split : {run -> {stream -> indices}} (thyroid: indices are patient numbers)
"""
import os
import pickle

from sklearn.model_selection import train_test_split

from .frames import source_frame, target_frame


def load_split(cfg, filename):
    path = os.path.join(cfg['paths']['split_dir'], filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f'Split file not found: {path}')
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_source_split(cfg, dataset):
    return load_split(cfg, cfg['datasets'][dataset]['source_split'])


def load_target_split(cfg, task):
    return load_split(cfg, cfg['datasets'][task.dataset]['target_split'].format(label_idx=task.label_idx))


def make_source_splits(df, num_runs, train_ratio, val_ratio, test_ratio, base_seed):
    """Stratified train/val/test splits of the image indices, one per run."""
    indices, labels = df.index.values, df['label'].values
    splits = {'train_set': [], 'val_set': [], 'test_set': []}
    for run in range(num_runs):
        seed = base_seed + run
        train_val, test = train_test_split(indices, test_size=test_ratio, stratify=labels, random_state=seed)
        train, val = train_test_split(train_val, test_size=val_ratio / (train_ratio + val_ratio),
                                      stratify=df.loc[train_val, 'label'].values, random_state=seed + 1000)
        splits['train_set'].append(train.tolist())
        splits['val_set'].append(val.tolist())
        splits['test_set'].append(test.tolist())
    return splits


def make_target_streams(df, num_runs, num_streams, base_seed):
    """Stratified, equally sized image streams, one set per run."""
    indices, labels = df.index.values, df['label'].values
    runs = {}
    for run in range(num_runs):
        seed = base_seed + run * 100
        remaining, remaining_labels = indices.copy(), labels.copy()
        streams = []
        for s in range(num_streams):
            if s == num_streams - 1:
                stream = remaining
            else:
                stream, remaining, _, remaining_labels = train_test_split(
                    remaining, remaining_labels, test_size=1.0 - (1.0 / (num_streams - s)),
                    stratify=remaining_labels, random_state=seed + s)
            streams.append(stream.tolist())
        runs[run] = {s: streams[s] for s in range(num_streams)}
    return runs


def _check(groups, num_images, where):
    sets = [set(g) for g in groups]
    for a in range(len(sets)):
        for b in range(a + 1, len(sets)):
            if sets[a] & sets[b]:
                raise ValueError(f'{where}: overlap detected')
    if any(i > num_images - 1 or i < 0 for g in groups for i in g):
        raise ValueError(f'{where}: index out of bounds')


def _print_distribution(df, class_names, total=False):
    counts = df['label'].value_counts().sort_index()
    if total:
        print(f'Total: {len(df)} images')
    print('Image-level class distribution:')
    for label, count in counts.items():
        name = class_names[label] if label < len(class_names) else 'Unknown'
        print(f'  {name}: {count} images ({count / len(df) * 100:.1f}%)')


def generate_splits(cfg, datasets):
    """Write the source and target split files of `datasets` into paths.split_dir."""
    sp = cfg['splits']
    os.makedirs(cfg['paths']['split_dir'], exist_ok=True)
    for dataset in datasets:
        try:
            print(f'\nProcessing {dataset} dataset...')
            spec = cfg['datasets'][dataset]

            df = source_frame(spec, dataset)
            _print_distribution(df, spec['class_names'], total=True)
            source = make_source_splits(df, sp['num_runs'], sp['train_ratio'], sp['val_ratio'],
                                        sp['test_ratio'], sp['base_seed'])
            for run in range(sp['num_runs']):
                _check([source[k][run] for k in ('train_set', 'val_set', 'test_set')], len(df), f'Run {run}')
            _save(source, os.path.join(cfg['paths']['split_dir'], spec['source_split']))

            df = target_frame(spec, dataset)
            _print_distribution(df, spec['class_names'])
            target = make_target_streams(df, sp['num_runs'], cfg['data']['num_streams'], sp['base_seed'])
            for run, streams in target.items():
                _check(list(streams.values()), len(df), f'Run {run}')
            _save(target, os.path.join(cfg['paths']['split_dir'], spec['target_split']))
        except Exception as e:
            print(f'Error processing {dataset}: {e}')


def _save(splits, path):
    with open(path, 'wb') as f:
        pickle.dump(splits, f)
    print(f'Saved {path}')
