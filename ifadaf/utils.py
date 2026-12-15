"""Seeding, device selection, console/file logging and small file helpers."""
import json
import os
import pickle
import random
import re
import sys
import time
from datetime import datetime

import numpy as np
import torch

TIMESTAMP_FORMAT = '%Y.%m.%d_%H.%M.%S'
TIMESTAMP_PATTERN = r'\d{4}\.\d{2}\.\d{2}_\d{2}\.\d{2}\.\d{2}'


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def timestamp():
    return time.strftime(TIMESTAMP_FORMAT)


def extract_timestamp(path):
    """Return the 'YYYY.MM.DD_HH.MM.SS' component of a run directory."""
    if not path:
        raise ValueError('The run directory cannot be empty')
    for part in reversed(path.split('/')):
        if re.match(TIMESTAMP_PATTERN, part):
            return part
    raise ValueError(f'No timestamp found in run directory: {path}')


def save_pickle(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def save_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=4)


class Tee:
    """Write a text stream to several files at once (console + log files)."""

    def __init__(self, *files):
        self.files = files

    def write(self, text):
        for f in self.files:
            f.write(text)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()

    def isatty(self):
        return any(hasattr(f, 'isatty') and f.isatty() for f in self.files)

    def fileno(self):
        for f in self.files:
            if hasattr(f, 'fileno'):
                try:
                    return f.fileno()
                except (AttributeError, OSError):
                    continue
        raise OSError('No file descriptor available')

    def readable(self):
        return False

    def writable(self):
        return True

    def seekable(self):
        return False


def setup_logging(log_path, dataset, extra_log_path=None):
    """Mirror stdout and stderr to `log_path` (and `extra_log_path`)."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    files = [sys.stdout, open(log_path, 'a', encoding='utf-8')]
    if extra_log_path:
        os.makedirs(os.path.dirname(extra_log_path), exist_ok=True)
        files.append(open(extra_log_path, 'a', encoding='utf-8'))
    sys.stdout = sys.stderr = Tee(*files)

    print('=' * 80)
    print(f"Logging started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f'Dataset: {dataset}')
    print(f'Primary log file: {log_path}')
    if extra_log_path:
        print(f'Additional log file: {extra_log_path}')
    print(f"{'=' * 80}\n")


def close_logging():
    """Close the log files and restore the original stdout/stderr."""
    if not hasattr(sys.stdout, 'files'):
        return
    print(f"\n{'=' * 80}")
    print(f"Logging ended at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print('=' * 80)
    for f in sys.stdout.files:
        if f != sys.__stdout__:
            f.close()
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
