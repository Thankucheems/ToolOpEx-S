"""Numerical controls. Tiling touches no parameters or sequence positions."""
from contextlib import contextmanager
import torch
from torch import nn


def install_tiling(model):
    # Keep sequence length, KV and positions untouched. Use a 16-row GEMM for
    # singleton projections; discard only the 15 added zero rows immediately.
    def before(layer, args):
        x = args[0]
        if x.numel() == x.size(-1):
            layer._single_shape = x.shape[:-1]
            return (torch.nn.functional.pad(x.reshape(1,-1),(0,0,0,15)),)
        layer._single_shape = None

    def after(layer, args, result):
        if layer._single_shape is not None:
            return result[:1].reshape(*layer._single_shape,-1)
    handles = []
    for layer in model.modules():
        if isinstance(layer,nn.Linear):
            handles += [layer.register_forward_pre_hook(before),layer.register_forward_hook(after)]
    return handles


@contextmanager
def tiled_linear(model):
    handles = install_tiling(model)
    try:
        yield
    finally:
        for hook in handles:
            hook.remove()


def calibrate_backend(model,blocks,prompt,ids,trace,out,compare):
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from .io import save
    from contextlib import nullcontext
    for label,math,tiled in (("math",True,False),("tiled",False,True),("math_tiled",True,True)):
        with sdpa_kernel(SDPBackend.MATH) if math else nullcontext():
            with tiled_linear(model) if tiled else nullcontext():
                save(out/(label+".json"),compare(model,blocks,prompt,ids,trace))
