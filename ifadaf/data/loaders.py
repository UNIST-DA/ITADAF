"""DataLoader construction and class-balanced samplers."""
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset import ImageDataset


def make_loader(df, transform, task, batch_size, num_workers, *, shuffle=False, sampler=None,
                prefetch_factor=None):
    extra = {} if prefetch_factor is None else {'prefetch_factor': prefetch_factor}
    return DataLoader(ImageDataset(df, transform, task), batch_size=batch_size, shuffle=shuffle,
                      sampler=sampler, num_workers=num_workers, **extra)


def _class_counts(labels, by_label):
    """(count of each sample's class, class counts most frequent first).

    by_label=False reproduces the original code, which indexed the frequency-ranked counts with the
    label value: the counts are swapped when class 1 is the majority, and a set holding only class 1
    raises IndexError.
    """
    ranked = labels.value_counts().to_list()
    train_labels = labels.to_list()[:sum(ranked)]
    if by_label:
        count_of = {label: int(count) for label, count in labels.value_counts().items()}
        return [count_of[y] for y in train_labels], ranked
    return [ranked[y] for y in train_labels], ranked


def weighted_sampler(labels, by_label=True):
    """Draw N samples, sample i with weight N / count(class of i): every class equally often."""
    counts, ranked = _class_counts(labels, by_label)
    num_samples = sum(ranked)
    weights = [num_samples / count for count in counts]
    return WeightedRandomSampler(torch.DoubleTensor(weights), int(num_samples))


def oversampling_sampler(labels, by_label=True):
    """Draw max_count * num_classes samples with weight max_count / count(class of i)."""
    counts, ranked = _class_counts(labels, by_label)
    max_samples = max(ranked)
    weights = [max_samples / count for count in counts]
    return WeightedRandomSampler(torch.DoubleTensor(weights), int(max_samples * len(ranked)))


def labeled_sampler(labels, method, by_label=True):
    """(sampler, shuffle) for the labeled target loader: weighted | random | oversample."""
    if method == 'weighted':
        return weighted_sampler(labels, by_label), False
    if method == 'random':
        return None, True
    if method == 'oversample':
        return oversampling_sampler(labels, by_label), False
    raise ValueError(f'Unknown sampling method: {method}')
