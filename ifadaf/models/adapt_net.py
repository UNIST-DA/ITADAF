"""Source/target networks plus a domain discriminator, used by DANN
(adapted from https://github.com/jhoffman/cycada_release)."""
import copy

import torch
import torch.nn as nn

from .registry import get_model, register_model


@register_model('AdaptNet')
class AdaptNet(nn.Module):

    def __init__(self, num_cls=10, model='ResNet34', src_weights_init=None, weights_init=None,
                 weight_sharing='full'):
        super().__init__()
        self.name = 'AdaptNet'
        self.base_model = model
        self.num_cls = num_cls
        self.weight_sharing = weight_sharing
        self.setup_net()
        if weights_init is not None:
            self.load(weights_init)
        elif src_weights_init is not None:
            self.load_src_net(src_weights_init)
        else:
            raise Exception('AdaptNet must be initialized with weights.')

    def custom_copy(self, src_net, weight_sharing):
        """Share no weights, only the classifier, or the full network between source and target."""
        tgt_net = copy.deepcopy(src_net)
        if weight_sharing != 'None':
            if weight_sharing == 'classifier':
                tgt_net.classifier = src_net.classifier
            elif weight_sharing == 'full':
                tgt_net = src_net
        return tgt_net

    def setup_net(self):
        self.src_net = get_model(self.base_model, num_cls=self.num_cls)
        self.tgt_net = self.custom_copy(self.src_net, self.weight_sharing)
        self.discriminator = nn.Sequential(
            nn.Linear(self.num_cls, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, 2),
        )
        self.image_size = self.src_net.image_size
        self.num_channels = self.src_net.num_channels

    def load(self, init_path):
        self.load_state_dict(torch.load(init_path, map_location=torch.device('cpu')), strict=False)

    def load_src_net(self, init_path):
        """Initialise source and target networks with the source weights."""
        self.src_net.load(init_path)
        self.tgt_net.load(init_path)
