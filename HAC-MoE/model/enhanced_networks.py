"""
Enhanced networks for HAC-MoE with Morphology-Aware Mixture of Experts (MoE).
Designed for planetary remote sensing: Adaptively handles diverse terrain types
(flat plains, rugged craters, etc.) in blind super-resolution tasks.

This module provides a drop-in replacement for the standard `skip` network in HAC-MoE,
incorporating MoE layers for spatially adaptive feature representation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .common import *
from .fdconv import FDConv


class MorphologyAwareMoE(nn.Module):
    """
    Refactored Morphology-Aware MoE using FDConv (Frequency Dynamic Convolution).

    FDConv provides frequency-diverse dynamic convolution, achieving MoE-like behavior
    by generating multiple frequency-adaptive weights without explicit gating or experts.

    Motivation for Planetary Remote Sensing:
    - Leverages frequency domain diversity to handle multi-scale terrain features (e.g., low-frequency plains, high-frequency craters).
    - Uses FDW (Fourier Disjoint Weight) to create diverse kernel responses, adapted dynamically to input content.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size (int): Kernel size for convolution.
        num_experts (int, optional): Number of frequency-diverse weights (mapped to FDConv's kernel_num). Default: 4.
        gate_kernel_size (int, optional): Unused (legacy). Default: 1.
        bias (bool, optional): Whether to use bias in convolutions. Default: True.
        padding (int, optional): Padding mode. Default: 0.
    """
    def __init__(self, in_channels, out_channels, kernel_size, num_experts=4,
                 gate_kernel_size=1, bias=True, padding=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_experts = num_experts

        # Use FDConv as the dynamic convolution core, providing frequency diversity without manual MoE
        # FDConv handles expert selection and modulation internally using frequency-based techniques
        self.fdconv = FDConv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            kernel_num=num_experts,  # This controls the number of frequency-diverse "experts"
            padding=padding if isinstance(padding, int) else 0,
            bias=bias,
            reduction=0.0625,  # Standard FDConv reduction for attention channels
            temp=1.0,  # Temperature for attention
            ksm_global_act='sigmoid',  # Activation for global modulation
            ksm_local_act='sigmoid'    # Activation for local modulation
        )

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input features (B, C_in, H, W).

        Returns:
            torch.Tensor: Output features (B, C_out, H, W).
        """
        # FDConv handles dynamic convolution internally, providing frequency-based expert selection
        return self.fdconv(x)


def enhanced_skip(
        num_input_channels=3, num_output_channels=3,
        num_channels_down=[16, 32, 64, 128, 128], num_channels_up=[16, 32, 64, 128, 128],
        num_channels_skip=[4, 4, 4, 4, 4],
        filter_size_down=3, filter_size_up=3, filter_skip_size=1,
        need_sigmoid=True, need_bias=True,
        pad='zero', upsample_mode='nearest', downsample_mode='stride', act_fun='LeakyReLU',
        need1x1_up=True, num_experts_in_deeper=4):
    """
    Enhanced U-Net with Morphology-Aware MoE layers.

    Assembles an encoder-decoder network with skip connections, incorporating
    MoE blocks in deeper layers for adaptive terrain representation.

    Modifications from original:
    - Replaces standard convolutions in the deepest encoder layer with MoE blocks.
    - This allows spatial-adaptive processing tailored to planetary morphology.

    Args:
        Same as original skip(...) plus:
        num_experts_in_deeper (int, optional): Number of experts in MoE blocks. Default: 4.

    Returns:
        nn.Sequential: The enhanced network.
    """
    assert len(num_channels_down) == len(num_channels_up) == len(num_channels_skip)

    n_scales = len(num_channels_down)

    if not (isinstance(upsample_mode, list) or isinstance(upsample_mode, tuple)):
        upsample_mode = [upsample_mode] * n_scales

    if not (isinstance(downsample_mode, list) or isinstance(downsample_mode, tuple)):
        downsample_mode = [downsample_mode] * n_scales

    if not (isinstance(filter_size_down, list) or isinstance(filter_size_down, tuple)):
        filter_size_down = [filter_size_down] * n_scales

    if not (isinstance(filter_size_up, list) or isinstance(filter_size_up, tuple)):
        filter_size_up = [filter_size_up] * n_scales

    last_scale = n_scales - 1

    model = nn.Sequential()
    model_tmp = model

    input_depth = num_input_channels
    for i in range(len(num_channels_down)):

        deeper = nn.Sequential()
        skip = nn.Sequential()

        if num_channels_skip[i] != 0:
            model_tmp.add(Concat(1, skip, deeper))
        else:
            model_tmp.add(deeper)

        model_tmp.add(nn.BatchNorm2d(num_channels_skip[i] + (num_channels_up[i + 1] if i < last_scale else num_channels_down[i])))

        if num_channels_skip[i] != 0:
            conv_blk = nn.Conv2d(input_depth, num_channels_skip[i], filter_skip_size, bias=need_bias, padding=0)
            skip.add(conv_blk)
            skip.add(nn.BatchNorm2d(num_channels_skip[i]))
            skip.add(nn.LeakyReLU(0.2, inplace=True) if act_fun == 'LeakyReLU' else getattr(nn, act_fun)())

        # Encoder block
        if downsample_mode[i] == 'stride':
            downsampler = nn.Conv2d(input_depth, num_channels_down[i], filter_size_down[i], 2, bias=need_bias, padding=1)
        else:
            raise NotImplementedError(f"Only 'stride' downsampling implemented for now.")

        deeper.add(downsampler)
        deeper.add(nn.BatchNorm2d(num_channels_down[i]))
        deeper.add(nn.LeakyReLU(0.2, inplace=True) if act_fun == 'LeakyReLU' else getattr(nn, act_fun)())

        # Non-local attention for deeper layers (if i > 1)
        if i > 1:
            from .non_local_dot_product import EfficientAttention2d
            deeper.add(EfficientAttention2d(in_channels=num_channels_down[i]))

        # Deep encoder convolution or MoE
        if i >= len(num_channels_down) - 6:  # Apply MoE in the deepest layers (bottleneck)
            moe_blk = MorphologyAwareMoE(num_channels_down[i], num_channels_down[i], filter_size_down[i],
                                          num_experts=num_experts_in_deeper, bias=need_bias, padding=1)
            deeper.add(moe_blk)
        else:
            conv_blk = nn.Conv2d(num_channels_down[i], num_channels_down[i], filter_size_down[i], bias=need_bias, padding=1)
            deeper.add(conv_blk)
        deeper.add(nn.BatchNorm2d(num_channels_down[i]))
        deeper.add(nn.LeakyReLU(0.2, inplace=True) if act_fun == 'LeakyReLU' else getattr(nn, act_fun)())

        if i == len(num_channels_down) - 1:
            k = num_channels_down[i]
        else:
            deeper.add(nn.Sequential())
            k = num_channels_up[i + 1]

        deeper.add(nn.Upsample(scale_factor=2, mode=upsample_mode[i]))

        model_tmp.add(nn.Conv2d(num_channels_skip[i] + k, num_channels_up[i], filter_size_up[i], 1, bias=need_bias, padding=1 if filter_size_up[i] % 2 != 0 else 0))
        model_tmp.add(nn.BatchNorm2d(num_channels_up[i]))
        model_tmp.add(nn.LeakyReLU(0.2, inplace=True) if act_fun == 'LeakyReLU' else getattr(nn, act_fun)())

        if need1x1_up:
            conv_blk = nn.Conv2d(num_channels_up[i], num_channels_up[i], 1, bias=need_bias, padding=0)
            model_tmp.add(conv_blk)
            model_tmp.add(nn.BatchNorm2d(num_channels_up[i]))
            model_tmp.add(nn.LeakyReLU(0.2, inplace=True) if act_fun == 'LeakyReLU' else getattr(nn, act_fun)())

        input_depth = num_channels_down[i]
        if i < last_scale:
            model_tmp = deeper[-2]  # deeper_main nn.Sequential()
        else:
            model_tmp = model_tmp  # Stay with the main model

    # Stack the blocks properly (original logic)
    model.add(nn.Conv2d(num_channels_up[0], num_output_channels, 1, bias=need_bias))
    if need_sigmoid:
        model.add(nn.Sigmoid())

    return model


def enhanced_fcn(num_input_channels=2, num_output_channels=3, num_hidden=1000):
    """
    Enhanced FCN (Kernel Prior) - Currently unchanged.
    If needed, MoE could be integrated here too for adaptive kernel prediction.
    """
    from .networks import fcn  # Import original if needed
    return fcn(num_input_channels, num_output_channels, num_hidden)
