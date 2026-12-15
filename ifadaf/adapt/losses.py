"""Loss functions and the gradient reversal layer."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class F1Loss(nn.Module):
    """Soft F1 loss computed from softmax scores, optionally mixed with cross-entropy.

    loss = w_f1 * (1 - F1[f1_class]) + w_ce * CE
    f1_class=0 optimises the negative class (used when the selection metric is the negative F1).
    Adapted from Michal Haltuf's Kaggle kernel
    (https://www.kaggle.com/rejpalcz/best-loss-function-for-f1-score-metric).
    """

    def __init__(self, epsilon=1e-7, w_ce=0.0, w_f1=1.0, f1_class=1):
        super().__init__()
        self.epsilon = epsilon
        self.w_ce = w_ce
        self.w_f1 = w_f1
        self.ce_loss = nn.CrossEntropyLoss()
        self.f1_class = f1_class

    def forward(self, y_pred, y_true):
        ce_loss = self.ce_loss(y_pred, y_true)
        y_pred_softmax = torch.softmax(y_pred, dim=1)

        tp = (y_true * y_pred_softmax).sum(dim=0).to(torch.float32)
        fp = ((1 - y_true) * y_pred_softmax).sum(dim=0).to(torch.float32)
        fn = (y_true * (1 - y_pred_softmax)).sum(dim=0).to(torch.float32)

        precision = tp / (tp + fp + self.epsilon)
        recall = tp / (tp + fn + self.epsilon)
        f1 = 2 * (precision * recall) / (precision + recall + self.epsilon)
        f1 = f1.clamp(min=self.epsilon, max=1 - self.epsilon)
        return self.w_f1 * (1 - f1[self.f1_class]) + self.w_ce * ce_loss


class ConditionalEntropyLoss(nn.Module):

    def forward(self, x):
        b = F.softmax(x, dim=1) * F.log_softmax(x, dim=1)
        b = b.sum(dim=1)
        return -1.0 * b.mean(dim=0)


class GradientReversal(Function):
    """Identity in the forward pass, negated gradient in the backward pass."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg(), None
