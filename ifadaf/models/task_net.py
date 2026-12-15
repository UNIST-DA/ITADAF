"""ImageNet-pretrained ResNet classifiers (adapted from https://github.com/jhoffman/cycada_release).

Attribute names (conv_params / fc_params / classifier) match the saved checkpoints.
"""
import torch
import torch.nn as nn
from torch.nn import init
from torchvision import models

from ..adapt.losses import GradientReversal
from .registry import register_model


class TaskNet(nn.Module):
    num_channels = 3
    image_size = 32
    name = 'TaskNet'

    def __init__(self, num_cls=10):
        super().__init__()
        self.num_cls = num_cls
        self.setup_net()

    def setup_net(self):
        raise NotImplementedError

    def forward(self, x, with_emb=False, reverse_grad=False):
        x = self.conv_params(x)
        x = x.view(x.size(0), -1)
        x = x.clone()
        emb = self.fc_params(x)
        if reverse_grad:
            emb = GradientReversal.apply(emb)
        score = self.classifier(emb)
        return (score, emb) if with_emb else score

    def load(self, init_path):
        self.load_state_dict(torch.load(init_path), strict=False)


class _ResNet(TaskNet):
    arch = None
    feature_dim = None

    def setup_net(self):
        model = getattr(models, self.arch)(pretrained=True)
        model.fc = nn.Identity()
        self.conv_params = model
        self.fc_params = nn.Identity()

        self.classifier = nn.Linear(self.feature_dim, self.num_cls)
        init.xavier_normal_(self.classifier.weight)
        self.classifier.bias.data.zero_()


@register_model('ResNet18')
class ResNet18(_ResNet):
    name, arch, feature_dim = 'ResNet18', 'resnet18', 512


@register_model('ResNet34')
class ResNet34(_ResNet):
    name, arch, feature_dim = 'ResNet34', 'resnet34', 512


@register_model('ResNet50')
class ResNet50(_ResNet):
    name, arch, feature_dim = 'ResNet50', 'resnet50', 2048
