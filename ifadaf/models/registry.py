import torch

MODELS = {}


def register_model(name):
    def decorator(cls):
        MODELS[name] = cls
        return cls
    return decorator


def get_model(name, num_cls=2, **kwargs):
    net = MODELS[name](num_cls=num_cls, **kwargs)
    if torch.cuda.is_available():
        net = net.cuda()
    return net
