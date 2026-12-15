"""Active DA rounds of one step, run in parallel with Ray (one GPU per round)."""
import copy
import os
import warnings
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import ray
import torch

from ..data.dataset import build_transform
from ..data.loaders import make_loader
from ..engine import evaluate
from ..utils import get_device, save_pickle, seed_everything


@dataclass
class Best:
    """Best model of a step so far (selected on the validation metric)."""
    model: torch.nn.Module
    discriminator: Optional[torch.nn.Module]
    score: float
    name: str
    idxs_lb: np.ndarray
    result: Any


def attach_predictions(df, preds, trues, embeddings, scores):
    df['preds'] = preds
    df['trues'] = trues
    df['emb'] = embeddings
    df['score'] = scores


def result_suffix(task):
    return f'_{task.label_idx}' if task.is_thyroid else ''


@ray.remote(num_gpus=1)
def process_round(ix, ctx, strategy, idxs_lb, sampling_ratio, train_df, src_loader, val_loader, test_loader,
                  result_dir, run, i, val_df, test_df):
    """Candidate `ix`: label new samples on top of the step's starting labeled set, adapt, and evaluate.

    fixes.cumulative_rounds: round ix labels sampling_ratio[ix + 1] = (ix + 1) x budget samples
    (original: sampling_ratio[1] in every round). fixes.exclude_labeled: the query only sees unlabeled
    samples (original: the labels carried into the step were not passed to the strategy before the query).
    """
    seed_everything(ctx.seed + 100000 * run + 1000 * i + ix)
    device = get_device()
    task = ctx.task
    result_round = defaultdict(list)

    ratio = sampling_ratio[ix + 1]
    print(f'# Target labels={int(ratio)}')
    print('\nSelecting instances...')
    if ctx.fixes.exclude_labeled:
        strategy.update(idxs_lb)
    idxs = strategy.query(int(ratio if ctx.fixes.cumulative_rounds else sampling_ratio[1]))
    idxs_lb = idxs_lb.copy()
    idxs_lb[idxs] = True
    strategy.update(idxs_lb)

    best_model, best_discriminator, losses = strategy.train(train_df, da_round=ix + 1, src_loader=src_loader,
                                                             val_loader=val_loader)
    for key, history in zip(('train', 'val', 'test'), losses):
        result_round[key].append(copy.deepcopy(history))

    train_eval_loader = make_loader(train_df, build_transform(ctx.image_size, ctx.rotation), task,
                                    ctx.batch_size, num_workers=0)
    test_perf, _, test_pred, test_true, test_emb, test_score = evaluate(best_model, device, test_loader, task)
    val_perf, _, val_pred, val_true, val_emb, val_score = evaluate(best_model, device, val_loader, task)
    train_perf, _, train_pred, train_true, train_emb, train_score = evaluate(best_model, device,
                                                                             train_eval_loader, task)
    result_round['train'].extend([copy.deepcopy(train_perf), copy.deepcopy(train_df)])
    result_round['val'].extend([copy.deepcopy(val_perf), copy.deepcopy(val_df)])
    result_round['test'].extend([copy.deepcopy(test_perf), copy.deepcopy(test_df)])

    m = task.metric_idx
    print(f'[{task.dataset}] Test performance (Round {ix}, # Target labels={int(ratio)}): {test_perf[m]:.2f}'
          f'\n\tVal performance (Round {ix}, # Target labels={int(ratio)}): {val_perf[m]:.2f}'
          f'\n\tTrain performance (Round {ix}, # Target labels={int(ratio)}): {train_perf[m]:.2f}')

    train_df, val_df, test_df = train_df.copy(), val_df.copy(), test_df.copy()
    train_df['labelled'] = idxs_lb
    attach_predictions(train_df, train_pred, train_true, train_emb, train_score)
    attach_predictions(val_df, val_pred, val_true, val_emb, val_score)
    attach_predictions(test_df, test_pred, test_true, test_emb, test_score)
    save_pickle(result_round, os.path.join(result_dir, f'experiment_{run}', f'step_{i + 2}', f'round_{ix + 1}',
                                           f'result{result_suffix(task)}.pkl'))
    return {
        'val_perf': val_perf[m],
        'test_perf': test_perf[m],
        'best_model': best_model,
        'idxs_lb': idxs_lb,
        'train_perf': train_perf,
        'target_train_df': train_df,
        'target_val_df': val_df,
        'target_test_df': test_df,
        'ratio': ratio,
        'best_discriminator': best_discriminator,
    }


def run_active_learning(ctx, strategy, idxs_lb, sampling_ratio, train_df, src_loader, val_loader, test_loader,
                        result_dir, run, i, val_df, test_df, best, name_prefix):
    """Run all rounds of step `i` and update `best` with any round that beats it on validation."""
    task = ctx.task
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=UserWarning)
        ray.init(num_gpus=torch.cuda.device_count(), include_dashboard=False, log_to_driver=False)
        refs = [ray.put(obj) for obj in (strategy, idxs_lb, train_df, src_loader, val_loader, test_loader,
                                         val_df, test_df)]
        strategy_ref, idxs_lb_ref, train_df_ref, src_ref, val_loader_ref, test_loader_ref, val_df_ref, test_df_ref = refs
        results = ray.get([
            process_round.remote(ix, ctx, strategy_ref, idxs_lb_ref, sampling_ratio, train_df_ref, src_ref,
                                 val_loader_ref, test_loader_ref, result_dir, run, i, val_df_ref, test_df_ref)
            for ix in range(len(sampling_ratio) - 1)
        ])

        for result in results:
            if result['val_perf'] > best.score:
                best.score = result['val_perf']
                best.model = result['best_model']
                best.discriminator = result['best_discriminator']
                best.name = (f"{name_prefix}_step_{i + 2}_al_{int(result['ratio'])}"
                             f"_score_{round(result['test_perf'], 3)}")
                best.idxs_lb = result['idxs_lb']
                best.result = {
                    'train': [result['train_perf'], result['target_train_df']],
                    'val': [result['val_perf'], result['target_val_df']],
                    'test': [result['test_perf'], result['target_test_df']],
                }

        save_pickle(best.result, os.path.join(result_dir, f'experiment_{run}', f'step_{i + 2}',
                                              f'best_result{result_suffix(task)}.pkl'))
        ray.shutdown()
    return best
