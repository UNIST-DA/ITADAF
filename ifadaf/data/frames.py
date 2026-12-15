"""Image tables (one row per image: path + labels) for the source and target domains."""
import functools
import json
import os

import pandas as pd

IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg')


def _list_images(folder):
    return [f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTENSIONS)]


def _sorted_frame(rows):
    df = pd.DataFrame(rows)
    df = df.sort_values('filename').reset_index(drop=True)
    return df.drop('filename', axis=1)


def subset(df_all, idx):
    """Rows `idx` of `df_all`; indices beyond the table are ignored."""
    safe = [i for i in idx if i < len(df_all)] if idx else []
    return df_all.iloc[safe].reset_index(drop=True) if safe else pd.DataFrame(columns=df_all.columns)


# ----------------------------------------------------------------------------- colon / fundus

def colon_source_frame(spec):
    """EBHI-Seg: <source_root>/<class>/image/*."""
    rows = []
    for category, label in spec['source_classes'].items():
        folder = os.path.join(spec['source_root'], category, 'image')
        if os.path.exists(folder):
            for name in _list_images(folder):
                rows.append({'path': os.path.join(folder, name), 'label': label,
                             'original_category': category, 'filename': name})
    return _sorted_frame(rows)


def colon_target_frame(spec):
    """Chaoyang: images listed in <target_root>/train.json and test.json."""
    root, classes = spec['target_root'], spec['target_classes']
    rows = []
    for subset_name in ('train', 'test'):
        with open(os.path.join(root, f'{subset_name}.json'), 'r') as f:
            annotations = json.load(f)
        for ann in annotations:
            path = os.path.join(root, ann['name'])
            if os.path.exists(path):
                rows.append({'path': path, 'label': classes.get(ann['label'], ann['label']),
                             'original_label': ann['label'], 'split': subset_name, 'filename': ann['name']})
    return _sorted_frame(rows)


def fundus_source_frame(spec):
    """Tianchi: <source_root>/<DR grade>/*."""
    rows = []
    for severity, label in spec['source_classes'].items():
        folder = os.path.join(spec['source_root'], str(severity))
        for name in _list_images(folder):
            rows.append({'path': os.path.join(folder, name), 'label': label, 'severity': severity,
                         'pnum': name.split('_')[0], 'filename': name})
    return _sorted_frame(rows)


def fundus_target_frame(spec):
    """BiDR: <target_root>/<subset>/<class>/*."""
    rows = []
    for subset_name in spec['target_subsets']:
        for class_dir, label in spec['target_classes'].items():
            folder = os.path.join(spec['target_root'], subset_name, class_dir)
            for name in _list_images(folder):
                rows.append({'path': os.path.join(folder, name), 'label': label, 'split': subset_name,
                             'original_category': class_dir, 'filename': name})
    return _sorted_frame(rows)


_SOURCE_FRAMES = {'colon': colon_source_frame, 'colon_binary': colon_source_frame, 'fundus': fundus_source_frame}
_TARGET_FRAMES = {'colon': colon_target_frame, 'colon_binary': colon_target_frame, 'fundus': fundus_target_frame}


def source_frame(spec, dataset):
    return _SOURCE_FRAMES[dataset](spec)


def target_frame(spec, dataset):
    return _TARGET_FRAMES[dataset](spec)


def source_frames(spec, dataset, idx_train, idx_val, idx_test):
    df_all = source_frame(spec, dataset)
    return subset(df_all, idx_train), subset(df_all, idx_val), subset(df_all, idx_test)


# ----------------------------------------------------------------------------- thyroid

@functools.lru_cache(maxsize=None)
def _read_excel(path):
    return pd.read_excel(path)


def _label_table(path, left_key, right_key):
    table = _read_excel(path)
    left = [c for c in table.columns if left_key in c and 'MG' in c]
    right = [c for c in table.columns if right_key in c and 'MG' in c]
    return table, left, right


def _labeled_row(table, left, right, name, pnum, path, labels, columns, reset_index=False):
    if 'left' in name:
        row = table[table['p_num'] == pnum][left]
    elif 'right' in name:
        row = table[table['p_num'] == pnum][right]
    else:
        raise ValueError(f"Thyroid image name must contain 'left' or 'right': {name}")
    if reset_index:
        row = row.reset_index(drop=True)
    row.columns = labels
    row['path'] = path
    row['pnum'] = pnum
    return row[columns]


def _image_names(folder, pnum_position):
    names = [n for n in os.listdir(folder) if os.path.isfile(os.path.join(folder, n))]
    return sorted(names, key=lambda x: int(x.split(sep='_')[pnum_position]))


def thyroid_source_frames(spec, region, idx_train, idx_val, idx_test):
    """DSLR images of one region (`eye` / `eyelid`), split by patient number."""
    table, left, right = _label_table(spec['source_labels'], 'left', 'right')
    labels = list(spec['labels'])
    columns = ['path', *labels, 'pnum']
    frames = [pd.DataFrame(columns=columns) for _ in range(3)]
    folder = os.path.join(spec['image_dir'], 'DSLR', region)
    for name in _image_names(folder, 0):
        pnum = int(name.split(sep='_')[0])
        row = _labeled_row(table, left, right, name, pnum, os.path.join(folder, name), labels, columns,
                           reset_index=True)
        for k, patients in enumerate((idx_train, idx_val, idx_test)):
            if pnum in patients:
                frames[k] = pd.concat([frames[k], row], ignore_index=True)
                break
    return tuple(frames)


def thyroid_target_frames(spec, region, idx_train, idx_val, idx_test):
    """Smartphone images of one region, split by patient number (train rows follow the order of idx_train)."""
    table, left, right = _label_table(spec['target_labels'], 'Left', 'Right')
    labels = list(spec['labels'])
    columns = ['path', *labels, 'pnum']
    train_df, val_df, test_df = (pd.DataFrame(columns=columns) for _ in range(3))
    folder = os.path.join(spec['image_dir'], 'Smartphone', region)
    names = _image_names(folder, 1)
    names_by_patient = pd.DataFrame([names], columns=[int(x.split(sep='_')[1]) for x in names])

    for name in names_by_patient[idx_train].values[0]:
        pnum = int(name.split(sep='_')[1])
        row = _labeled_row(table, left, right, name, pnum, os.path.join(folder, name), labels, columns)
        train_df = pd.concat([train_df, row], ignore_index=True)

    for name in names_by_patient.drop(idx_train, axis=1).values[0]:
        pnum = int(name.split(sep='_')[1])
        row = _labeled_row(table, left, right, name, pnum, os.path.join(folder, name), labels, columns)
        if pnum in idx_val:
            val_df = pd.concat([val_df, row], ignore_index=True)
        elif pnum in idx_test:
            test_df = pd.concat([test_df, row], ignore_index=True)
    return train_df, val_df, test_df


def thyroid_patient_labels(spec, label_idx):
    """Patient number -> label of either eye (left or right) in the smartphone label table."""
    table, left, right = _label_table(spec['target_labels'], 'Left', 'Right')
    return {int(table.iloc[j]['p_num']): table[left].iloc[j, label_idx] or table[right].iloc[j, label_idx]
            for j in range(len(table))}
