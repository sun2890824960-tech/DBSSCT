import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from torchvision.utils import make_grid
from einops import rearrange

from models.network import ChannelWeight, Channel3DWeight, CAW


def get_conv_weights(module):
    weights = []
    for m in module.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Conv3d)):
            w = m.weight.detach().cpu().numpy()
            if w.ndim == 4:
                w = np.mean(np.abs(w), axis=1)
            elif w.ndim == 5:
                w = np.mean(np.abs(w), axis=1)
                w = np.mean(w, axis=1)
            weights.append(w)

    return weights


def get_channel_attention_weights(model, x):
    attn_weights = []

    def hook_fn(module, input, output):
        if isinstance(module, (ChannelWeight, Channel3DWeight)):
            attn = module.forward(input[0]).detach().cpu().numpy()
            attn_weights.append(attn)

    hooks = []
    for m in model.modules():
        if isinstance(m, (ChannelWeight, Channel3DWeight)):
            hook = m.register_forward_hook(hook_fn)
            hooks.append(hook)

    with torch.no_grad():
        _ = model(x)

    for hook in hooks:
        hook.remove()

    return attn_weights


def get_transformer_attention(model, x):
    attn_weights = []

    def save_attn(module, input, output):
        if isinstance(module, CAW):
            attn = module.attn_map.detach().cpu().numpy()
            attn_weights.append(attn)

