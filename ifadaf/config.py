"""YAML configuration loading and the per-run settings derived from it."""
import os
import re
from dataclasses import dataclass
from typing import Optional, Tuple

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, 'configs', 'original.yaml')

DATASETS = ('thyroid', 'colon_binary', 'fundus', 'colon')
METRIC_KEYS = ('accuracy', 'f1', 'sensitivity', 'specificity', 'ppv', 'npv',
               'negative_f1', 'macro_f1', 'micro_f1', 'weighted_f1')
METRIC_NAMES = ('Accuracy', 'F1-score', 'Sensitivity', 'Specificity', 'PPV', 'NPV',
                'Negative_F1', 'Macro_F1', 'Micro_F1', 'Weighted_F1')

FIX_KEYS = ('sampler_label', 'class_weights', 'exclude_labeled', 'cumulative_rounds')

_PATH_KEYS = ('split_dir', 'output_dir', 'image_dir', 'source_labels', 'target_labels',
              'source_root', 'target_root')
_SCIENTIFIC = re.compile(r'^[+-]?(\d+(\.\d*)?|\.\d+)[eE][+-]?\d+$')


def load_config(path=None, overrides=()):
    """Read the YAML file (merged over the file it names as `base`), apply `key.sub=value` overrides,
    resolve relative paths and fill t_max: null with the number of epochs."""
    cfg = _read_yaml(path or DEFAULT_CONFIG)
    for item in overrides:
        _apply_override(cfg, item)
    cfg = _coerce_numbers(cfg)
    for section in [cfg['paths'], *cfg['datasets'].values()]:
        for key in _PATH_KEYS:
            if isinstance(section.get(key), str) and not os.path.isabs(section[key]):
                section[key] = os.path.normpath(os.path.join(PROJECT_ROOT, section[key]))
    for name in ('source', 'adapt'):
        if cfg[name]['t_max'] is None:
            cfg[name]['t_max'] = cfg[name]['epochs']
    _validate(cfg)
    return cfg


def _read_yaml(path):
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop('base', None)
    if base is None:
        return cfg
    return _merge(_read_yaml(os.path.join(os.path.dirname(os.path.abspath(path)), base)), cfg)


def _merge(base, override):
    merged = dict(base)
    for key, value in override.items():
        nested = isinstance(value, dict) and isinstance(merged.get(key), dict)
        merged[key] = _merge(merged[key], value) if nested else value
    return merged


def config_notes(cfg):
    """Settings that reproduce known problems of the original implementation."""
    notes = []
    for name in ('source', 'adapt'):
        if cfg[name]['eta_min'] > cfg[name]['lr']:
            notes.append(f"{name}.eta_min ({cfg[name]['eta_min']:g}) > {name}.lr ({cfg[name]['lr']:g}): "
                         f"the cosine schedule raises the learning rate")
    # cumulative_rounds=false is the setting of the paper (Algorithm 1), not a known problem.
    disabled = [key for key in FIX_KEYS if key != 'cumulative_rounds' and not cfg['fixes'][key]]
    if disabled:
        notes.append(f"fixes disabled (original behaviour): {', '.join(disabled)}")
    return notes


def _validate(cfg):
    allowed = {
        'cnn': (cfg['cnn'], ('ResNet18', 'ResNet34', 'ResNet50')),
        'adapt.mode': (cfg['adapt']['mode'], ('iterative', 'non-iterative')),
        'adapt.da_strat': (cfg['adapt']['da_strat'], ('mme_f1', 'mme', 'dann', 'ft', 'allft')),
        'adapt.al_strat': (cfg['adapt']['al_strat'], ('CLUE',)),
        'adapt.sampling': (cfg['adapt']['sampling'], ('weighted', 'random', 'oversample')),
    }
    for key, (value, options) in allowed.items():
        if value not in options:
            raise ValueError(f"Invalid {key}: '{value}' (expected one of {', '.join(options)})")
    for name, spec in cfg['datasets'].items():
        if spec['metric'] not in METRIC_KEYS:
            raise ValueError(f"Invalid datasets.{name}.metric: '{spec['metric']}'")
    for key in FIX_KEYS:
        if not isinstance(cfg.get('fixes', {}).get(key), bool):
            raise ValueError(f'fixes.{key} must be true or false')


def _apply_override(cfg, item):
    key, sep, text = item.partition('=')
    if not sep:
        raise ValueError(f"Overrides must look like key=value, got '{item}'")
    node, parts = cfg, key.split('.')
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            raise KeyError(f"Unknown config entry '{key}'")
        node = node[part]
    if parts[-1] not in node:
        raise KeyError(f"Unknown config entry '{key}'")
    node[parts[-1]] = yaml.safe_load(text)


def _coerce_numbers(value):
    """PyYAML reads values such as 1e-5 as strings; convert them to floats."""
    if isinstance(value, dict):
        return {k: _coerce_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_coerce_numbers(v) for v in value]
    if isinstance(value, str) and _SCIENTIFIC.match(value):
        return float(value)
    return value


@dataclass(frozen=True)
class Task:
    """A dataset and, for thyroid, the one binary label being predicted."""
    dataset: str
    num_classes: int
    label_idx: Optional[int]
    metric_idx: int                     # index into METRIC_NAMES used for model selection
    f1_class: int                       # class whose F1 score the F1 loss maximises
    label_columns: Tuple[str, ...] = ()

    @property
    def is_thyroid(self):
        return self.dataset == 'thyroid'

    @property
    def tag(self):
        """Label part of result file names: 'lbl_<idx>' for thyroid, the dataset name otherwise."""
        return f'lbl_{self.label_idx}' if self.is_thyroid else self.dataset


def make_task(cfg, dataset, label_idx=None):
    spec = cfg['datasets'][dataset]
    metric = spec['metric']
    if label_idx is not None:
        metric = spec.get('metric_per_label', {}).get(label_idx, metric)
    return Task(dataset=dataset,
                num_classes=spec['num_classes'],
                label_idx=label_idx,
                metric_idx=METRIC_KEYS.index(metric),
                f1_class=0 if metric == 'negative_f1' else 1,
                label_columns=tuple(spec.get('labels', ())))


def task_labels(cfg, dataset, label_idx=None):
    """Thyroid labels to run (all, in `label_order`, unless one is given); [None] for other datasets."""
    if dataset != 'thyroid':
        return [None]
    spec = cfg['datasets']['thyroid']
    if label_idx is None:
        return list(spec['label_order'])
    if label_idx not in range(len(spec['labels'])):
        raise ValueError(f'label_idx must be in range 0-{len(spec["labels"]) - 1}, received: {label_idx}')
    return [label_idx]


def region_of(cfg, label_idx):
    """Thyroid image region ('eye' or 'eyelid') that a label is annotated on."""
    for region, labels in cfg['datasets']['thyroid']['regions'].items():
        if label_idx in labels:
            return region
    raise ValueError(f'No region configured for thyroid label {label_idx}')


@dataclass(frozen=True)
class Fixes:
    """Which corrections of the original implementation are on (see `fixes` in the config)."""
    sampler_label: bool
    class_weights: bool
    exclude_labeled: bool
    cumulative_rounds: bool


@dataclass(frozen=True)
class AdaptContext:
    """Settings shared by the active DA strategy, the solvers and the Ray workers."""
    task: Task
    fixes: Fixes
    seed: int
    cnn: str
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    t_max: int
    eta_min: float
    da_strat: str
    al_strat: str
    sampling: str
    src_sup_wt: float
    unsup_wt: float
    cent_wt: float
    clue_softmax_t: float
    num_workers: int
    image_size: int
    rotation: float
    strategy_rotation: float


def make_adapt_context(cfg, task):
    hp, data = cfg['adapt'], cfg['data']
    return AdaptContext(
        task=task, fixes=Fixes(**{key: cfg['fixes'][key] for key in FIX_KEYS}), seed=cfg['seed'], cnn=cfg['cnn'],
        batch_size=hp['batch_size'], epochs=hp['epochs'], lr=hp['lr'], weight_decay=hp['weight_decay'],
        t_max=hp['t_max'], eta_min=hp['eta_min'], da_strat=hp['da_strat'], al_strat=hp['al_strat'],
        sampling=hp['sampling'], src_sup_wt=hp['src_sup_wt'], unsup_wt=hp['unsup_wt'], cent_wt=hp['cent_wt'],
        clue_softmax_t=hp['clue_softmax_t'], num_workers=data['num_workers'], image_size=data['image_size'],
        rotation=data['rotation'], strategy_rotation=data['strategy_rotation'])
