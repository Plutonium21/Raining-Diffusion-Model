import torch


def get_optimizer(config, parameters):
    if config.optim.optimizer == 'Adam':
        return torch.optim.Adam(
            parameters,
            lr=config.optim.lr,
            weight_decay=config.optim.weight_decay,
            betas=(0.9, 0.999),
            amsgrad=config.optim.amsgrad,
            eps=config.optim.eps,
        )
    elif config.optim.optimizer == 'RMSProp':
        return torch.optim.RMSprop(
            parameters,
            lr=config.optim.lr,
            weight_decay=config.optim.weight_decay,
        )
    elif config.optim.optimizer == 'SGD':
        return torch.optim.SGD(
            parameters,
            lr=config.optim.lr,
            momentum=0.9,
        )
    else:
        raise NotImplementedError(f"Optimizer {config.optim.optimizer} not supported.")