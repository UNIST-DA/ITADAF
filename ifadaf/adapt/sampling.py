"""Active learning strategy (CLUE) and the domain adaptation training it drives.

CLUE: Clustering via Uncertainty-weighted Embeddings (https://arxiv.org/abs/2010.08666),
adapted from https://github.com/virajprabhu/CLUE.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
from torch.utils.data import DataLoader
from torch.utils.data.sampler import Sampler

from ..data.dataset import ImageDataset, build_transform, encode_labels
from ..data.loaders import labeled_sampler
from ..engine import compute_metrics
from .solvers import get_solver

EMBEDDING_DIMS = {'ResNet18': 512, 'ResNet34': 512, 'ResNet50': 2048}

STRATEGIES = {}


def register_strategy(name):
    def decorator(cls):
        STRATEGIES[name] = cls
        return cls
    return decorator


def get_strategy(name, *args):
    if name not in STRATEGIES:
        raise NotImplementedError(f'Unknown active learning strategy: {name}')
    return STRATEGIES[name](*args)


class ActualSequentialSampler(Sampler):
    """Yield the given indices in their original order."""

    def __init__(self, data_source):
        self.data_source = data_source

    def __iter__(self):
        return iter(self.data_source)

    def __len__(self):
        return len(self.data_source)


def validate(model, device, loader, task):
    """Metrics and summed cross-entropy loss on a validation loader."""
    model.eval()
    val_loss = 0
    with torch.no_grad():
        trues, preds = np.array([]), np.array([])
        for data, target in loader:
            index, one_hot = encode_labels(target, task)
            index = index.to(device)
            data, one_hot = data.to(device), one_hot.to(device)
            output = model(data)
            loss = nn.CrossEntropyLoss()(output, one_hot)
            val_loss += loss.item()
            pred = torch.argmax(output, dim=1)
            trues = np.append(trues, index.int().cpu().detach().numpy())
            preds = np.append(preds, pred.cpu().detach().numpy())
    return compute_metrics(trues, preds, task.num_classes), val_loss


def get_embedding(model, loader, device, task, batch_size, emb_dim):
    """Logits, labels, predictions and penultimate-layer embeddings for every sample of `loader`."""
    model.eval()
    probe = next(iter(loader))[0][:1].to(device)
    with torch.no_grad():
        output_dim = model(probe, with_emb=True)[0].shape[1]

    n = len(loader.sampler)
    embedding = torch.zeros([n, output_dim])
    embedding_pen = torch.zeros([n, emb_dim])
    labels = torch.zeros(n)
    preds = torch.zeros(n)
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(loader):
            index, one_hot = encode_labels(target, task)
            index = index.to(device)
            data, one_hot = data.to(device), one_hot.to(device)
            e1, e2 = model(data, with_emb=True)
            start = batch_idx * batch_size
            embedding_pen[start:start + min(batch_size, e2.shape[0]), :] = e2.cpu()
            embedding[start:start + min(batch_size, e1.shape[0]), :] = e1.cpu()
            labels[start:start + min(batch_size, e1.shape[0])] = index.cpu()
            preds[start:start + min(batch_size, e1.shape[0])] = e1.argmax(dim=1, keepdim=True).squeeze().cpu()
    return embedding, labels, preds, embedding_pen


class SamplingStrategy:
    """Holds the target pool and the model; `query` picks samples to label, `train` adapts the model."""

    def __init__(self, dset, train_idx, model, discriminator, device, ctx):
        self.dset = dset
        self.train_idx = np.array(train_idx)
        self.model = model
        self.discriminator = discriminator
        self.device = device
        self.ctx = ctx
        self.transform = build_transform(ctx.image_size, ctx.strategy_rotation)
        self.idxs_lb = np.zeros(len(self.train_idx), dtype=bool)

    def query(self, n):
        raise NotImplementedError

    def update(self, idxs_lb):
        self.idxs_lb = idxs_lb

    def train(self, train_df, da_round, src_loader, val_loader):
        """Adapt the model on the current labeled set; keep the epoch with the best validation metric.

        Returns (model, discriminator, (train_losses, val_losses, test_losses)); test_losses is always
        empty and only kept for the layout of the result files.
        """
        ctx, task = self.ctx, self.ctx.task
        labeled = train_df.iloc[self.idxs_lb]
        if task.is_thyroid:
            # fixes.sampler_label off: the original code balanced on column 1 (Red_conj_MG) for every label.
            column = task.label_columns[task.label_idx if ctx.fixes.sampler_label else 1]
        else:
            column = 'label'
        sampler, shuffle = labeled_sampler(labeled[column], ctx.sampling, by_label=ctx.fixes.class_weights)

        tgt_sup_loader = DataLoader(ImageDataset(labeled, self.transform, task), sampler=sampler, shuffle=shuffle,
                                    num_workers=ctx.num_workers, prefetch_factor=1, batch_size=ctx.batch_size,
                                    drop_last=False)
        tgt_unsup_loader = DataLoader(ImageDataset(train_df, self.transform, task), shuffle=True,
                                      num_workers=ctx.num_workers, prefetch_factor=1, batch_size=ctx.batch_size,
                                      drop_last=False)

        optimizer = optim.AdamW(self.model.parameters(), lr=ctx.lr, weight_decay=ctx.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=ctx.t_max, eta_min=ctx.eta_min)
        solver = get_solver(ctx.da_strat, self.model, src_loader, tgt_sup_loader, tgt_unsup_loader, optimizer,
                            da_round, self.device, ctx)

        train_losses, val_losses, test_losses = [], [], []
        best_model = copy.deepcopy(self.model)
        best_discriminator = copy.deepcopy(self.discriminator)
        best_perf = validate(self.model, self.device, val_loader, task)[0][task.metric_idx]

        for epoch in range(ctx.epochs):
            if ctx.da_strat == 'dann':
                disc_opt = optim.AdamW(self.discriminator.parameters(), lr=ctx.lr, weight_decay=ctx.weight_decay)
                train_losses.append(solver.solve(epoch, self.discriminator, disc_opt))
            elif ctx.da_strat in ('ft', 'mme', 'mme_f1', 'allft'):
                train_losses.append(solver.solve(epoch, val_loader))
            else:
                raise NotImplementedError(f'Unknown DA strategy: {ctx.da_strat}')

            perf, val_loss = validate(self.model, self.device, val_loader, task)
            val_losses.append(val_loss)
            if perf[task.metric_idx] > best_perf:
                best_perf = perf[task.metric_idx]
                best_model = copy.deepcopy(self.model)
                if ctx.da_strat == 'dann':
                    best_discriminator = copy.deepcopy(self.discriminator)
            scheduler.step()

        self.model.load_state_dict(best_model.state_dict())
        if ctx.da_strat == 'dann':
            self.discriminator.load_state_dict(best_discriminator.state_dict())
        return self.model, self.discriminator, (train_losses, val_losses, test_losses)


@register_strategy('CLUE')
class CLUESampling(SamplingStrategy):
    """Weighted K-means on penultimate embeddings (weights = predictive entropy); query the samples
    closest to the cluster centres."""

    def query(self, n):
        ctx = self.ctx
        idxs_unlabeled = np.arange(len(self.train_idx))[~self.idxs_lb]
        loader = DataLoader(ImageDataset(self.dset, self.transform, ctx.task),
                            sampler=ActualSequentialSampler(self.train_idx[idxs_unlabeled]),
                            num_workers=ctx.num_workers, batch_size=ctx.batch_size, drop_last=False)
        self.model.eval()
        tgt_emb, _, _, tgt_pen_emb = get_embedding(self.model, loader, self.device, ctx.task, ctx.batch_size,
                                                   EMBEDDING_DIMS[ctx.cnn])
        tgt_pen_emb = tgt_pen_emb.cpu().numpy()
        tgt_scores = nn.Softmax(dim=1)(tgt_emb / ctx.clue_softmax_t)
        tgt_scores += 1e-8
        sample_weights = -(tgt_scores * torch.log(tgt_scores)).sum(1).cpu().numpy()

        km = KMeans(n)
        km.fit(tgt_pen_emb, sample_weight=sample_weights)
        dists = euclidean_distances(km.cluster_centers_, tgt_pen_emb)
        sort_idxs = dists.argsort(axis=1)
        q_idxs = []
        ax, rem = 0, n
        while rem > 0:
            q_idxs.extend(list(sort_idxs[:, ax][:rem]))
            q_idxs = list(set(q_idxs))
            rem = n - len(q_idxs)
            ax += 1
        return idxs_unlabeled[q_idxs]
