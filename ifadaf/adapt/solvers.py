"""Domain adaptation solvers. `solve()` trains the network for one epoch and returns its losses."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.dataset import encode_labels
from .losses import ConditionalEntropyLoss, F1Loss, GradientReversal

SOLVERS = {}


def register_solver(name):
    def decorator(cls):
        SOLVERS[name] = cls
        return cls
    return decorator


def get_solver(name, *args):
    return SOLVERS[name](*args)


class BaseSolver:

    def __init__(self, net, src_loader, tgt_sup_loader, tgt_unsup_loader, optimizer, da_round, device, ctx):
        self.net = net
        self.src_loader = src_loader
        self.tgt_sup_loader = tgt_sup_loader
        self.tgt_unsup_loader = tgt_unsup_loader
        self.tgt_opt = optimizer
        self.da_round = da_round
        self.device = device
        self.ctx = ctx

    def targets(self, labels):
        return encode_labels(labels, self.ctx.task)[1]

    def solve(self, epoch, *args):
        raise NotImplementedError


@register_solver('ft')
class TargetFTSolver(BaseSolver):
    """Fine-tune on the labeled target data only."""

    def solve(self, epoch, tgt_val_loader=None):
        train_loss = 0
        self.net.train()
        if self.da_round > 0:
            tgt_sup_iter = iter(self.tgt_sup_loader)
        info_str = f'[Train target finetuning] Epoch: {epoch}'
        while True:
            try:
                data_t, target_t = next(tgt_sup_iter)
                target_t = self.targets(target_t)
                data_t, target_t = data_t.to(self.device), target_t.to(self.device)
            except Exception:
                break

            self.tgt_opt.zero_grad()
            output = self.net(data_t)
            loss = nn.CrossEntropyLoss(label_smoothing=0.1)(output, target_t)
            info_str = f'[Train target finetuning] Epoch: {epoch} Target Sup. Loss: {loss.item():.3f}'
            loss.backward()
            self.tgt_opt.step()
            train_loss += loss.item()

        if epoch % 10 == 0:
            print(info_str)
        return [train_loss]


@register_solver('allft')
class AllFTSolver(BaseSolver):
    """Supervised training on the source data and on all target data, labels included."""

    def solve(self, epoch, tgt_val_loader=None):
        self.net.train()
        if self.da_round == 0:
            src_sup_wt = 1.0
        else:
            src_sup_wt = self.ctx.src_sup_wt
            # Unused, but creating the iterator draws from the RNG: kept for reproducibility.
            iter(self.tgt_sup_loader)

        train_loss = 0
        for (data_s, label_s), (data_tu, label_tu) in zip(self.src_loader, self.tgt_unsup_loader):
            label_s = self.targets(label_s)
            label_tu = self.targets(label_tu)
            data_s, label_s = data_s.to(self.device), label_s.to(self.device)
            data_tu, label_tu = data_tu.to(self.device), label_tu.to(self.device)

            self.tgt_opt.zero_grad()
            xeloss_src = src_sup_wt * nn.CrossEntropyLoss()(self.net(data_s), label_s)
            xeloss_tgt = nn.CrossEntropyLoss()(self.net(data_tu), label_tu)
            info_str = (f'[Train] Epoch: {epoch} Src Sup loss: {xeloss_src.item():.3f}'
                        f' Tgt Sup loss: {xeloss_tgt.item():.3f}')
            xeloss = xeloss_src + xeloss_tgt
            train_loss += xeloss.item()
            xeloss.backward()
            self.tgt_opt.step()

        if epoch % 10 == 0:
            print(info_str)
        return [train_loss]


@register_solver('dann')
class DANNSolver(BaseSolver):
    """DANN (https://arxiv.org/abs/1409.7495): supervised loss on source (+ labeled target from round 2),
    domain-adversarial loss and conditional entropy minimisation on unlabeled target."""

    def solve(self, epoch, disc, disc_opt):
        gan_criterion = nn.CrossEntropyLoss()
        cent = ConditionalEntropyLoss().to(self.device)
        self.net.train()
        disc.train()

        src_sup_wt, lambda_unsup, lambda_cent = self.ctx.src_sup_wt, self.ctx.unsup_wt, self.ctx.cent_wt
        if self.da_round > 0:
            tgt_sup_iter = iter(self.tgt_sup_loader)

        train_loss = 0
        for (data_s, label_s), (data_tu, label_tu) in zip(self.src_loader, self.tgt_unsup_loader):
            label_s = self.targets(label_s)
            data_s, label_s = data_s.to(self.device), label_s.to(self.device)
            data_tu = data_tu.to(self.device)

            if self.da_round > 1:
                try:
                    data_ts, label_ts = next(tgt_sup_iter)
                    label_ts = self.targets(label_ts)
                    data_ts, label_ts = data_ts.to(self.device), label_ts.to(self.device)
                except Exception:
                    break

            self.tgt_opt.zero_grad()
            disc_opt.zero_grad()

            score_s = self.net(data_s)
            xeloss_src = src_sup_wt * nn.CrossEntropyLoss()(score_s, label_s)
            info_str = f'[Train DANN] Epoch: {epoch} Src Sup loss: {xeloss_src.item():.3f}'

            xeloss_tgt = 0
            if self.da_round > 1:
                score_ts = self.net(data_ts)
                xeloss_tgt = nn.CrossEntropyLoss()(score_ts, label_ts)
                info_str += f' Tgt Sup loss: {xeloss_tgt.item():.3f}'

            score_tu = self.net(data_tu)
            features = torch.cat((score_s, score_tu), 0)
            pred_concat = disc(GradientReversal.apply(features))
            domain_s = torch.ones(len(data_s)).long().to(self.device)
            domain_t = torch.zeros(len(data_tu)).long().to(self.device)
            loss_domain = gan_criterion(pred_concat, torch.cat((domain_s, domain_t), 0))
            loss_cent = cent(score_tu)

            loss_final = (xeloss_src + xeloss_tgt) + (lambda_unsup * loss_domain) + (lambda_cent * loss_cent)
            loss_final.backward()
            self.tgt_opt.step()
            disc_opt.step()

            info_str += f' DANN loss: {lambda_unsup * loss_domain.item():.3f}'
            info_str += f' Ent Loss: {lambda_cent * loss_cent.item():.3f}'
            train_loss += loss_final.item()

        if epoch % 10 == 0:
            print(info_str)
        return [train_loss]


@register_solver('mme')
class MMESolver(BaseSolver):
    """MME (https://arxiv.org/abs/1904.06487): supervised loss on source + labeled target,
    adversarial entropy on unlabeled target. Supervised loss: cross-entropy."""

    def __init__(self, *args):
        super().__init__(*args)
        self.criterion = self.make_criterion()

    def make_criterion(self):
        return F1Loss(w_ce=1.0, w_f1=0)

    def solve(self, epoch, tgt_val_loader=None):
        self.net.train()
        lambda_adent = self.ctx.unsup_wt
        if self.da_round == 0:
            src_sup_wt = 1.0
        else:
            src_sup_wt = self.ctx.src_sup_wt
            tgt_sup_iter = iter(self.tgt_sup_loader)

        train_src, train_tgt, train_adv = 0, 0, 0
        for (data_s, label_s), (data_tu, label_tu) in zip(self.src_loader, self.tgt_unsup_loader):
            label_s = self.targets(label_s)
            data_s, label_s = data_s.to(self.device), label_s.to(self.device)
            data_tu = data_tu.to(self.device)

            if self.da_round > 0:
                try:
                    data_ts, label_ts = next(tgt_sup_iter)
                    label_ts = self.targets(label_ts)
                    data_ts, label_ts = data_ts.to(self.device), label_ts.to(self.device)
                except Exception:
                    break

            self.tgt_opt.zero_grad()
            xeloss_src = src_sup_wt * self.criterion(self.net(data_s), label_s)
            train_src += xeloss_src.item()

            xeloss_tgt = 0
            if self.da_round > 0:
                xeloss_tgt = self.criterion(self.net(data_ts), label_ts)
            train_tgt += xeloss_tgt.item()

            xeloss = xeloss_src + xeloss_tgt
            xeloss.backward()
            self.tgt_opt.step()

            self.tgt_opt.zero_grad()
            probs_tu = F.softmax(self.net(data_tu, reverse_grad=True), dim=1)
            loss_adent = lambda_adent * torch.mean(torch.sum(probs_tu * (torch.log(probs_tu + 1e-5)), 1))
            loss_adent.backward()
            self.tgt_opt.step()
            train_adv += loss_adent.item()

        return [train_src, train_tgt, train_adv]


@register_solver('mme_f1')
class MMESolverF1(MMESolver):
    """MME with the F1 loss as the supervised loss (the method of the paper)."""

    def make_criterion(self):
        return F1Loss(f1_class=self.ctx.task.f1_class)
