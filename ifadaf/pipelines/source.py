"""Step 0: supervised training on the source domain, then evaluation on the final target test stream."""
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

from ..adapt.losses import F1Loss
from ..config import METRIC_NAMES, config_notes, make_task, region_of, task_labels
from ..data.dataset import build_transform
from ..data.frames import source_frames, subset, target_frame, thyroid_source_frames, thyroid_target_frames
from ..data.loaders import make_loader, weighted_sampler
from ..data.splits import load_source_split, load_target_split
from ..engine import evaluate, train_supervised
from ..models import get_model
from ..utils import get_device, save_json, timestamp


def source_checkpoint(cfg, task, run):
    label = f'_lbl_{task.label_idx}' if task.is_thyroid else ''
    name = f"{task.dataset}_{cfg['cnn']}_source_f1_loss_weighted{label}_run_{run}.pth"
    return os.path.join(cfg['paths']['output_dir'], 'checkpoints', 'source', task.dataset, name)


def source_loaders(cfg, task, region, idx_train, idx_val, idx_test):
    """Weighted-sampled train loader and val/test loaders (None when empty) for one source split."""
    spec = cfg['datasets'][task.dataset]
    batch_size, num_workers = cfg['source']['batch_size'], cfg['data']['num_workers']
    train_tf = build_transform(cfg['data']['image_size'], cfg['data']['rotation'])
    test_tf = build_transform(cfg['data']['image_size'])
    if task.is_thyroid:
        train_df, val_df, test_df = thyroid_source_frames(spec, region, idx_train, idx_val, idx_test)
        label_column, shuffle_eval = task.label_columns[task.label_idx], True
    else:
        train_df, val_df, test_df = source_frames(spec, task.dataset, idx_train, idx_val, idx_test)
        label_column, shuffle_eval = 'label', False

    sampler = weighted_sampler(train_df[label_column], by_label=cfg['fixes']['class_weights'])
    return {
        'train': make_loader(train_df, train_tf, task, batch_size, num_workers, sampler=sampler),
        'val': make_loader(val_df, test_tf, task, batch_size, num_workers, shuffle=shuffle_eval)
        if len(val_df) > 0 else None,
        'test': make_loader(test_df, test_tf, task, batch_size, num_workers, shuffle=shuffle_eval)
        if len(test_df) > 0 else None,
    }


def evaluate_on_target(cfg, task, region):
    """Mean metrics of all source checkpoints on the final target test stream (rounded to 3 decimals)."""
    device = get_device()
    spec = cfg['datasets'][task.dataset]
    split = load_target_split(cfg, task)
    final_stream = cfg['data']['num_streams'] - 1
    batch_size, num_workers = cfg['source']['batch_size'], cfg['data']['num_workers']
    test_tf = build_transform(cfg['data']['image_size'])
    if not task.is_thyroid:
        print(f'\n[{task.dataset.upper()}] Evaluating target domain performance')

    results = []
    for run in range(cfg['source']['num_runs']):
        idx_test = split[run][final_stream]
        model = get_model(cfg['cnn'], num_cls=task.num_classes).to(device)
        model.load_state_dict(torch.load(source_checkpoint(cfg, task, run), map_location=device, weights_only=True),
                              strict=False)
        if task.is_thyroid:
            _, _, test_df = thyroid_target_frames(spec, region, [], [], idx_test)
            loader = make_loader(test_df, test_tf, task, batch_size, num_workers, shuffle=True)
        else:
            test_df = subset(target_frame(spec, task.dataset), idx_test)
            loader = make_loader(test_df, test_tf, task, batch_size, num_workers) if len(test_df) > 0 else None
        if loader is not None:
            results.append(evaluate(model, device, loader, task)[0])

    table = pd.DataFrame([np.round(np.mean(np.array(results), axis=0), 3).tolist()] if results else [],
                         columns=METRIC_NAMES)
    print(table)
    print(f'Label {task.label_idx} evaluation completed' if task.is_thyroid
          else f'{task.dataset} evaluation completed')
    return table.values.tolist()


def run_source(cfg, dataset, label_idx=None, resume=0, eval_only=False):
    device = get_device()
    src, out = cfg['source'], cfg['paths']['output_dir']
    log_dir = os.path.join(out, 'logs', dataset)
    os.makedirs(log_dir, exist_ok=True)
    for note in config_notes(cfg):
        print(f'Note: {note}')
    run_args = {'dataset': dataset, 'label_idx': label_idx, 'resume': resume, 'eval_only': eval_only}
    used = {key: cfg[key] for key in ('seed', 'cnn', 'paths', 'fixes', 'data', 'source')}
    save_json({**run_args, **used, 'datasets': {dataset: cfg['datasets'][dataset]}},
              os.path.join(log_dir, f'args_{dataset}_{timestamp()}.json'))

    labels = task_labels(cfg, dataset, label_idx)
    split = load_source_split(cfg, dataset)
    os.makedirs(os.path.join(out, 'checkpoints', 'source', dataset), exist_ok=True)

    performance = {'source_test': [], 'target_test': []}
    trained = False
    for label in labels:
        task = make_task(cfg, dataset, label)
        region = region_of(cfg, label) if task.is_thyroid else None

        if not eval_only:
            for run in range(resume, src['num_runs']):
                loaders = source_loaders(cfg, task, region, split['train_set'][run], split['val_set'][run],
                                         split['test_set'][run])
                model = get_model(cfg['cnn'], num_cls=task.num_classes).to(device)
                optimizer = optim.AdamW(model.parameters(), lr=src['lr'], weight_decay=src['weight_decay'])
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=src['t_max'], eta_min=src['eta_min'])
                criterion = F1Loss(f1_class=task.f1_class).to(device)
                model = train_supervised(model, loaders['train'], loaders['val'], optimizer, scheduler,
                                         src['epochs'], criterion, task)

                if loaders['test'] is not None:
                    metrics = evaluate(model, device, loaders['test'], task)[0]
                    performance['source_test'].append(metrics)
                    print(f'\n[SOURCE TEST] Run {run + 1}:')
                    for name, value in zip(METRIC_NAMES, metrics):
                        print(f'{name}: {value:.3f}')

                torch.save(model.state_dict(), source_checkpoint(cfg, task, run))
                trained = True

        if trained or eval_only:
            performance['target_test'].extend(evaluate_on_target(cfg, task, region))

    save_json(performance, os.path.join(log_dir, f'performance_{dataset}_{time.strftime("%Y%m%d_%H%M%S")}.json'))
