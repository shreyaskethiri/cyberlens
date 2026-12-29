"""Minimal PyTorch-only compatibility shim replacing legacy basicsr helpers for M9."""

from __future__ import annotations

import logging
from torch import nn
from torch.nn import init


class _Registry:
    def register(self, obj=None):
        if obj is not None:
            return obj
        return lambda cls: cls


ARCH_REGISTRY = _Registry()


def get_root_logger(logger_name: str = "m9_standalone.arch", log_level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(logger_name)
    logger.setLevel(log_level)
    return logger


def default_init_weights(module_list, scale: float = 1.0, bias_fill: float = 0.0, **kwargs) -> None:
    if not isinstance(module_list, list):
        module_list = [module_list]
    for module in module_list:
        for m in module.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                init.kaiming_normal_(m.weight, **kwargs)
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.fill_(bias_fill)
