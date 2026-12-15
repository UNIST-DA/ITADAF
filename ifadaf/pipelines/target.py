"""Steps 1..n: active domain adaptation on the target image stream.

iterative     : one step per target stream (0..3); each step adds the next stream to the target pool
                and is evaluated on the following stream. Step i starts from the best model of step i-1.
non-iterative : streams 0..3 are merged into a single step, evaluated on the final stream.
Every step runs `num_rounds` active learning rounds in parallel and keeps the best one on validation.
"""
import copy
import json
import os
import traceback
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split
from tqdm import trange

from ..adapt.sampling import get_strategy
from ..config import METRIC_NAMES, config_notes, make_adapt_context, make_task, region_of, task_labels
from ..data.dataset import build_transform
from ..data.frames import (source_frames, target_frame, thyroid_patient_labels, thyroid_source_frames,
                           thyroid_target_frames)
from ..data.loaders import make_loader, weighted_sampler
from ..data.splits import load_source_split, load_target_split
from ..engine import evaluate
from ..models import get_model
from ..utils import close_logging, extract_timestamp, get_device, save_json, save_pickle, setup_logging, timestamp
from .rounds import Best, attach_predictions, result_suffix, run_active_learning
from .source import source_checkpoint


def perf_file(run_dir, da_strat, task, run):
    return os.path.join(run_dir, f'perf_iterative_{da_strat}_resnet34_{task.tag}_run_{run}.json')


def label_tag(task):
    return f'_lbl_{task.label_idx}' if task.is_thyroid else ''


def make_run_dirs(cfg, day=None):
    """results/<tag>/<day>/experiment_<r>/step_<s>/round_<k>/ and checkpoints/adapt/<tag>/<day>/."""
    day = day or timestamp()
    out, tag = cfg['paths']['output_dir'], cfg['paths']['experiment_tag']
    result_dir = os.path.join(out, 'results', tag, day)
    ckpt_dir = os.path.join(out, 'checkpoints', 'adapt', tag, day)
    if not os.path.exists(ckpt_dir):
        os.makedirs(ckpt_dir)
        os.makedirs(result_dir)
        for run in range(cfg['adapt']['num_runs']):
            for step in range(1, cfg['data']['num_streams'] + 1):
                os.makedirs(os.path.join(result_dir, f'experiment_{run}', f'step_{step}'))
                if step > 1:
                    for r in range(cfg['adapt']['num_rounds'] + 1):
                        os.makedirs(os.path.join(result_dir, f'experiment_{run}', f'step_{step}', f'round_{r}'))
    return day, ckpt_dir, result_dir


def run_adaptation(cfg, dataset, label_idx=None, resume=0, run_dir=None):
    os.environ['RAY_DEDUP_LOGS'] = '0'
    day = None
    if resume > 0:
        if not run_dir:
            raise ValueError('--run-dir is required when --resume > 0')
        if not os.path.exists(run_dir):
            raise ValueError(f'Run directory does not exist for resume: {run_dir}')
        day = extract_timestamp(run_dir)
    day, ckpt_dir, result_dir = make_run_dirs(cfg, day)

    out = cfg['paths']['output_dir']
    setup_logging(os.path.join(out, 'log', 'target', dataset, day, 'result.log'), dataset,
                  os.path.join(result_dir, 'result.log'))
    used = {key: cfg[key] for key in ('seed', 'cnn', 'paths', 'fixes', 'data', 'adapt')}
    used['datasets'] = {dataset: cfg['datasets'][dataset]}
    config_dump = yaml.safe_dump(used, sort_keys=False, default_flow_style=None, width=120)
    print(f'Run: dataset={dataset} label_idx={label_idx} resume={resume}\nConfiguration:\n{config_dump}')
    for note in config_notes(cfg):
        print(f'Note: {note}')
    config_path = os.path.join(result_dir, 'config.yaml')
    if not os.path.exists(config_path):
        with open(config_path, 'w') as f:
            f.write(config_dump)

    try:
        labels = task_labels(cfg, dataset, label_idx)
        for label in labels:
            _adapt_task(cfg, make_task(cfg, dataset, label), resume, ckpt_dir, result_dir)
        summarize(cfg, dataset, result_dir, labels)
    except Exception as e:
        print(f'Error during execution: {e}')
        traceback.print_exc()
    finally:
        close_logging()


def _adapt_task(cfg, task, resume, ckpt_dir, result_dir):
    device = get_device()
    ctx = make_adapt_context(cfg, task)
    hp = cfg['adapt']
    iterative = hp['mode'] == 'iterative'
    region = region_of(cfg, task.label_idx) if task.is_thyroid else None
    split_src = load_source_split(cfg, task.dataset)
    split_tgt = load_target_split(cfg, task)
    y_by_patient = thyroid_patient_labels(cfg['datasets']['thyroid'], task.label_idx) if task.is_thyroid else {}
    num_steps = cfg['data']['num_streams'] - 1 if iterative else 1

    for run in trange(resume, hp['num_runs']):
        print(f"\n--- Run {run + 1}/{hp['num_runs']} ---")
        target_accs = defaultdict(list)
        src_loader = _source_train_loader(cfg, ctx, region, split_src, run)
        final_loader, first_loader, first_df = _target_test_loaders(cfg, ctx, region, split_tgt, run)
        model, discriminator = _load_source_model(cfg, ctx, run, device)

        # Step 1: the source model before any adaptation.
        target_accs['Step1'].append(evaluate(model, device, final_loader, task)[0])
        result_round = defaultdict(list)
        perf, _, preds, trues, embs, scores = evaluate(model, device, first_loader, task)
        result_round['test'].append(copy.deepcopy(perf))
        attach_predictions(first_df, preds, trues, embs, scores)
        result_round['test'].append(copy.deepcopy(first_df))
        save_pickle(result_round, os.path.join(result_dir, f'experiment_{run}', 'step_1',
                                               f'best_result{label_tag(task)}.pkl'))

        state = {'idxs_lb': None, 'paths': None, 'indices': (None, None, None)}
        for i in range(num_steps):
            model, discriminator = _run_step(cfg, ctx, region, split_tgt, run, i, iterative, y_by_patient, model,
                                             discriminator, src_loader, state, ckpt_dir, result_dir)
            target_accs[f'Step{i + 2}'].append(evaluate(model, device, final_loader, task)[0])

        save_json(target_accs, perf_file(result_dir, hp['da_strat'], task, run))


def _source_train_loader(cfg, ctx, region, split_src, run):
    task = ctx.task
    idx = (split_src['train_set'][run], split_src['val_set'][run], split_src['test_set'][run])
    spec = cfg['datasets'][task.dataset]
    if task.is_thyroid:
        train_df = thyroid_source_frames(spec, region, *idx)[0]
        labels = train_df[task.label_columns[task.label_idx]]
    else:
        train_df = source_frames(spec, task.dataset, *idx)[0]
        labels = train_df['label']
    return make_loader(train_df, build_transform(ctx.image_size, ctx.rotation), task, ctx.batch_size,
                       ctx.num_workers, sampler=weighted_sampler(labels, by_label=ctx.fixes.class_weights),
                       prefetch_factor=1)


def _target_test_loaders(cfg, ctx, region, split_tgt, run):
    """Loaders for the final test stream and for stream 0 (used for the step-1 record)."""
    task = ctx.task
    spec = cfg['datasets'][task.dataset]
    final_idx, first_idx = split_tgt[run][cfg['data']['num_streams'] - 1], split_tgt[run][0]
    if task.is_thyroid:
        final_df = thyroid_target_frames(spec, region, [], [], final_idx)[2]
        first_df = thyroid_target_frames(spec, region, [], [], first_idx)[2]
    else:
        all_df = target_frame(spec, task.dataset)
        final_df = all_df.iloc[final_idx].reset_index(drop=True)
        first_df = all_df.iloc[first_idx].reset_index(drop=True)
    test_tf = build_transform(ctx.image_size)
    final_loader = make_loader(final_df, test_tf, task, ctx.batch_size, ctx.num_workers, prefetch_factor=1)
    first_loader = make_loader(first_df, test_tf, task, ctx.batch_size, ctx.num_workers, prefetch_factor=1)
    return final_loader, first_loader, first_df


def _load_source_model(cfg, ctx, run, device):
    task = ctx.task
    path = source_checkpoint(cfg, task, run)
    model = get_model(ctx.cnn, num_cls=task.num_classes).to(device)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=False)
    else:
        print(f'Warning: Source model not found at {path}, using random initialization')

    discriminator = None
    if ctx.da_strat == 'dann':
        try:
            dann = get_model('AdaptNet', num_cls=task.num_classes, src_weights_init=path, model=ctx.cnn)
            model = dann.tgt_net.to(device)
            discriminator = dann.discriminator.to(device)
        except Exception:
            print('Warning: Could not initialize DANN model, using standard model')
    return model, discriminator


def _stream_frames(cfg, task, region, split_tgt, run, i, iterative, y_by_patient, prev_indices):
    """Target pool of step i (re-split into train/val) and its test stream.

    thyroid       : patient-level split, re-drawn until the validation set has a positive patient;
                    later iterative steps re-split the previous train + val + test patients.
    colon / fundus: image-level stratified split of streams 0..i.
    """
    ratio = cfg['adapt']['train_ratio']
    final_stream = cfg['data']['num_streams'] - 1
    test_stream = i + 1 if iterative else final_stream

    if task.is_thyroid:
        if not iterative:
            pool = np.hstack([split_tgt[run][j] for j in range(final_stream)])
        elif i == 0:
            pool = split_tgt[run][0]
        else:
            pool = np.hstack(prev_indices)
        idx_train, idx_val = train_test_split(pool, shuffle=True, stratify=[y_by_patient[p] for p in pool],
                                              train_size=ratio)
        while 1 not in [y_by_patient[p] for p in idx_val]:
            idx_train, idx_val = train_test_split(pool, shuffle=True, stratify=[y_by_patient[p] for p in pool],
                                                  train_size=ratio)
        idx_test = split_tgt[run][test_stream]
        frames = thyroid_target_frames(cfg['datasets']['thyroid'], region, idx_train, idx_val, idx_test)
        return (*frames, (idx_train, idx_val, idx_test))

    pool = []
    for stream in range(i + 1 if iterative else final_stream):
        pool.extend(split_tgt[run][stream])
    all_df = target_frame(cfg['datasets'][task.dataset], task.dataset)
    pool_df = all_df.iloc[pool].reset_index(drop=True)
    train_idx, val_idx = train_test_split(range(len(pool_df)), train_size=ratio, shuffle=True,
                                          stratify=pool_df['label'].values)
    train_df = pool_df.iloc[train_idx].reset_index(drop=True)
    val_df = pool_df.iloc[val_idx].reset_index(drop=True)
    test_df = all_df.iloc[split_tgt[run][test_stream]].reset_index(drop=True)
    return train_df, val_df, test_df, (None, None, None)


def _run_step(cfg, ctx, region, split_tgt, run, i, iterative, y_by_patient, model, discriminator, src_loader,
              state, ckpt_dir, result_dir):
    """One step: build the target pool, carry over earlier labels, run the rounds, keep the best model."""
    task, device = ctx.task, get_device()
    num_rounds = cfg['adapt']['num_rounds']
    train_df, val_df, test_df, state['indices'] = _stream_frames(cfg, task, region, split_tgt, run, i, iterative,
                                                                 y_by_patient, state['indices'])
    train_idx = np.arange(0, train_df.shape[0])
    print(f'num_train: {train_df.shape[0]}\n num_test: {test_df.shape[0]}')
    curr_model = copy.deepcopy(model)

    # Labels acquired in the previous step stay labeled when their images are still in the train pool.
    if i == 0:
        idxs_lb = np.zeros(len(train_idx), dtype=bool)
        state['paths'] = copy.deepcopy(train_df['path'].values)
        sampling_ratio = [(train_df.shape[0] // num_rounds) * n for n in range(num_rounds + 1)]
    else:
        previous_lb = copy.deepcopy(state['idxs_lb'])
        paths = train_df['path'].values
        labeled_mask = np.isin(paths, state['paths'][previous_lb])
        idxs_lb = np.zeros(len(train_idx), dtype=bool)
        idxs_lb[labeled_mask] = 1
        state['paths'] = copy.deepcopy(paths)
        num_unlabeled = len(labeled_mask) - labeled_mask.sum()
        sampling_ratio = [(num_unlabeled // num_rounds) * n for n in range(num_rounds + 1)]

    strategy = get_strategy(ctx.al_strat, train_df, train_idx, curr_model, discriminator, device, ctx)
    test_tf = build_transform(ctx.image_size)
    train_eval_loader = make_loader(train_df, test_tf, task, ctx.batch_size, ctx.num_workers, prefetch_factor=1)
    val_loader = make_loader(val_df, test_tf, task, ctx.batch_size, ctx.num_workers, prefetch_factor=1)
    test_loader = make_loader(test_df, test_tf, task, ctx.batch_size, ctx.num_workers, prefetch_factor=1)

    test_perf, _, test_pred, test_true, test_emb, test_score = evaluate(model, device, test_loader, task)
    val_perf, _, val_pred, val_true, val_emb, val_score = evaluate(model, device, val_loader, task)
    train_perf, _, train_pred, train_true, train_emb, train_score = evaluate(model, device, train_eval_loader, task)

    name_prefix = f'iterative_{ctx.da_strat}_resnet34_{task.dataset}{label_tag(task)}_run_{run}'
    score = val_perf[task.metric_idx]
    best = Best(model=copy.deepcopy(model), discriminator=copy.deepcopy(discriminator), score=score,
                name=f'{name_prefix}_no_update_at_step{i + 2}_{round(score, 3)}',
                idxs_lb=copy.deepcopy(idxs_lb), result=None)

    train_df['labelled'] = idxs_lb
    attach_predictions(train_df, train_pred, train_true, train_emb, train_score)
    attach_predictions(val_df, val_pred, val_true, val_emb, val_score)
    attach_predictions(test_df, test_pred, test_true, test_emb, test_score)

    def snapshot():
        return {'train': [copy.deepcopy(train_perf), copy.deepcopy(train_df)],
                'val': [copy.deepcopy(val_perf), copy.deepcopy(val_df)],
                'test': [copy.deepcopy(test_perf), copy.deepcopy(test_df)]}

    save_pickle(snapshot(), os.path.join(result_dir, f'experiment_{run}', f'step_{i + 2}', 'round_0',
                                         f'result{result_suffix(task)}.pkl'))
    best.result = snapshot()

    best = run_active_learning(ctx, strategy, idxs_lb, sampling_ratio, train_df, src_loader, val_loader,
                               test_loader, result_dir, run, i, val_df, test_df, best, name_prefix)

    torch.save(best.model.state_dict(), os.path.join(ckpt_dir, best.name + '.pth'))
    model.load_state_dict(best.model.state_dict())
    state['idxs_lb'] = copy.deepcopy(best.idxs_lb)
    return model, copy.deepcopy(best.discriminator)


def summarize(cfg, dataset, run_dir, labels):
    """Mean ± std over runs of the per-step metrics on the final target test stream."""
    hp = cfg['adapt']
    for label in labels:
        task = make_task(cfg, dataset, label)
        title = f'{dataset.upper()} - Label {label}' if task.is_thyroid else dataset.upper()
        per_step = defaultdict(list)
        for run in range(hp['num_runs']):
            path = perf_file(run_dir, hp['da_strat'], task, run)
            try:
                with open(path, 'rb') as f:
                    accs = json.load(f)
            except FileNotFoundError:
                print(f'Warning: results file not found: {path}')
                continue
            for step, values in accs.items():
                per_step[step].append(values[0])

        rows = {}
        for step, values in per_step.items():
            means, stds = np.round(np.mean(values, axis=0), 3), np.round(np.std(values, axis=0), 3)
            rows[step] = [f'{a} ± {b}' for a, b in zip(means, stds)]
        print(f'\n{title} results:')
        print(pd.DataFrame.from_dict(rows, orient='index', columns=list(METRIC_NAMES)) if rows else 'No results found')
