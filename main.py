"""ITADAF command line.

  python main.py splits                                          # colon / colon_binary / fundus split files
  python main.py source    --dataset thyroid                     # step 0: source training + target evaluation
  python main.py adapt     --dataset thyroid --mode iterative     # steps 1..n: active DA on the target stream
  python main.py adapt     --dataset thyroid --mode non-iterative
  python main.py summarize --dataset thyroid --run-dir <output_dir>/results/<experiment_tag>/<timestamp>

Every command takes --config (default: configs/original.yaml) and --set key=value overrides.
"""
import argparse
import warnings

import pandas as pd
import torch

from ifadaf.config import DATASETS, load_config, task_labels
from ifadaf.data.splits import generate_splits
from ifadaf.pipelines.source import run_source
from ifadaf.pipelines.target import run_adaptation, summarize
from ifadaf.utils import seed_everything

SPLIT_DATASETS = ('colon', 'colon_binary', 'fundus')
DA_STRATEGIES = ('mme_f1', 'mme', 'dann', 'ft', 'allft')


def parse_args():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--config', default=None, help='YAML config file (default: configs/original.yaml)')
    common.add_argument('--set', nargs='+', action='extend', default=[], metavar='KEY=VALUE',
                        help='override config entries, e.g. --set adapt.epochs=5 paths.output_dir=/tmp/out')

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)

    p = commands.add_parser('splits', parents=[common], help='generate the colon / colon_binary / fundus splits')
    p.add_argument('--dataset', nargs='+', choices=SPLIT_DATASETS, default=list(SPLIT_DATASETS))

    p = commands.add_parser('source', parents=[common], help='step 0: source training + target evaluation')
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--label-idx', type=int, default=None, help='thyroid: train one label (0-4) instead of all')
    p.add_argument('--resume', type=int, default=0, help='first run index to train')
    p.add_argument('--eval-only', action='store_true', help='only evaluate saved checkpoints on the target stream')

    p = commands.add_parser('adapt', parents=[common], help='steps 1..n: active domain adaptation')
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--mode', choices=('iterative', 'non-iterative'), help='overrides adapt.mode')
    p.add_argument('--da-strat', choices=DA_STRATEGIES, help='overrides adapt.da_strat')
    p.add_argument('--label-idx', type=int, default=None, help='thyroid: adapt one label (0-4) instead of all')
    p.add_argument('--resume', type=int, default=0, help='first run index (needs --run-dir)')
    p.add_argument('--run-dir', default=None, help='results/<experiment_tag>/<timestamp> directory to resume')

    p = commands.add_parser('summarize', parents=[common], help='mean ± std over runs of an adaptation run')
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--run-dir', required=True, help='results/<experiment_tag>/<timestamp> directory')
    p.add_argument('--da-strat', choices=DA_STRATEGIES, help='overrides adapt.da_strat')
    p.add_argument('--label-idx', type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    overrides = list(args.set)
    if getattr(args, 'mode', None):
        overrides.append(f'adapt.mode={args.mode}')
    if getattr(args, 'da_strat', None):
        overrides.append(f'adapt.da_strat={args.da_strat}')
    cfg = load_config(args.config, overrides)

    warnings.filterwarnings('ignore')
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    seed_everything(cfg['seed'])
    pd.set_option('mode.chained_assignment', None)

    if args.command == 'splits':
        generate_splits(cfg, args.dataset)
    elif args.command == 'source':
        run_source(cfg, args.dataset, args.label_idx, args.resume, args.eval_only)
    elif args.command == 'adapt':
        run_adaptation(cfg, args.dataset, args.label_idx, args.resume, args.run_dir)
    else:
        summarize(cfg, args.dataset, args.run_dir, task_labels(cfg, args.dataset, args.label_idx))


if __name__ == '__main__':
    main()
