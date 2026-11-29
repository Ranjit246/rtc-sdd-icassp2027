"""MamBo backend — the authors' own implementation, behind our frontend.

Source: github.com/saki-ciallo/XLSR-MamBo (XLSR-MamBo, arXiv 2601.02944), vendored under
src/mambo/. We use their RMS_InputProj -> StackedMamba2 -> GatedAttentionPool -> classifier
and keep OUR frontend, so layer selection, input normalisation and SpecAugment-off all
still apply, and the condition head still has a hook.

Topology names map to the paper as their own train_multiple.sh documents:
    No4_Mix-n_Mamba-1MLP                -> MamBo-1
    No5_Mix-n_Mamba-1MHA                -> MamBo-2
    No12_Mix_n_Mamba_1MLP_1MHA_1MLP     -> MamBo-3   <- the paper's best (ITW 4.97)
    No9_Mix-n_Mamba-1MLP-n_Mamba-1MHA   -> MamBo-4

RULES: trained from scratch. The released checkpoints are ASVspoof-trained, i.e. external
spoofing data, which FAQ Q4 forbids.
"""
from __future__ import annotations
import os
import sys

import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
_MAMBO = os.path.join(_HERE, "mambo")
if _MAMBO not in sys.path:
    sys.path.insert(0, _MAMBO)          # their modules/ import each other as top-level

MAMBO_TOPOLOGY = {
    "mambo1": "No4_Mix-n_Mamba-1MLP",
    "mambo2": "No5_Mix-n_Mamba-1MHA",
    "mambo3": "No12_Mix_n_Mamba_1MLP_1MHA_1MLP",      # paper's best
    "mambo4": "No9_Mix-n_Mamba-1MLP-n_Mamba-1MHA",
}


class MamBoBackend(nn.Module):
    """Their backend, taking (B, T, 1024) SSL features from our frontend."""

    def __init__(self, in_dim=1024, d_model=128, d_state=64, d_conv=7,
                 variant="mambo3", block_cls="Hydra", n_mamba=3, block_layers=5,
                 n_classes=2):
        super().__init__()
        from model_build import Mamba2Config, StackedMamba2
        import modules.step1_feature_ptm as step1
        import modules.step3_pooling_outputs as step3

        cfg = Mamba2Config(
            d_model=d_model, d_state=d_state, d_conv=d_conv, expand=2, headdim=32,
            mlp_type="SwiGLU", mha_num_heads=4, mha_mlp_dim=0, mha_d_conv=4,
            gdn_num_heads=4, gdn_head_dim=32,
            residual_in_fp32=True, fused_add_norm=True, use_mem_eff_path=True,
        )
        seq = MAMBO_TOPOLOGY[variant]
        self.input_proj = step1.RMS_InputProj(d_model, dropout=0.0)
        if in_dim != 1024:                                  # their proj hardcodes 1024
            self.input_proj.input_proj = nn.Linear(in_dim, d_model, bias=False)
        self.stacked = StackedMamba2(config=cfg, block_sequence=seq,
                                     n_mamba=n_mamba, block_layers=block_layers,
                                     block_cls=block_cls)
        self.attention_pool = step3.GatedAttentionPool(d_model)
        # named out_layer so the condition-head hook in model.py finds it
        self.out_layer = nn.Linear(d_model, n_classes)
        nn.init.kaiming_normal_(self.out_layer.weight, mode="fan_in", nonlinearity="linear")

    def forward(self, feat):                                # (B, T, in_dim)
        x = self.input_proj(feat)
        x = self.stacked(x)
        x = self.attention_pool(x)
        return self.out_layer(x)
