"""XLS-R frontend (HuggingFace) + the baseline's AASIST backend, with layer selection.

The backend is reused verbatim from `baseline/xlsr_aasist/model/model.py` so that our
AASIST is byte-identical to the official one -- only the frontend is swapped. That keeps
the E1.0 reproduction meaningful.

The frontend differs from the baseline in two ways, both deliberate:
  1. HuggingFace `Wav2Vec2Model` instead of fairseq. Same XLS-R weights; avoids a pinned
     git install of fairseq against torch 2.5. Documented as a known deviation.
  2. A learned weighted sum over SELECTED hidden layers instead of the last layer alone.
     Anti-spoofing cues sit in low/mid layers -- the last layer has abstracted them away
     (XLSR-53 layer 5 beats SincNet; Beheshti et al. select {6,7,17,19}).
"""
from __future__ import annotations

import sys, types, os
import torch
import torch.nn as nn

_BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "baseline", "xlsr_aasist")


def _load_baseline_module():
    """Import the baseline's model module with fairseq stubbed out.

    The baseline imports fairseq only to build its SSLModel, which we replace entirely.
    Stubbing lets us reuse the AASIST backend without installing fairseq.
    """
    if "fairseq" not in sys.modules:
        fake = types.ModuleType("fairseq")
        fake.checkpoint_utils = types.SimpleNamespace(
            load_model_ensemble_and_task=lambda p: ([nn.Identity()], None, None))
        sys.modules["fairseq"] = fake
    # Load by file path under a unique name: `src/model.py` (this file) would otherwise
    # shadow the baseline's `model` package on sys.path.
    import importlib.util
    if "baseline_aasist" in sys.modules:
        return sys.modules["baseline_aasist"]
    path = os.path.join(_BASE, "model", "model.py")
    spec = importlib.util.spec_from_file_location("baseline_aasist", path)
    M = importlib.util.module_from_spec(spec)
    sys.modules["baseline_aasist"] = M
    spec.loader.exec_module(M)
    return M


DEFAULT_LAYERS = (6, 7, 17, 19)


def parse_layers(spec):
    """'24' / '6,7,17,19' / '1-24' / 'last' -> tuple of hidden-state indices.

    'last' is -1, i.e. the final transformer layer whatever the depth: 24 on XLS-R-300M,
    48 on XLS-R-1B, 12 on mHuBERT-147. A literal '24' on the 1B would silently pick a
    MIDDLE layer. 'a-b' is an inclusive range: '1-24' feeds every transformer layer of the
    300M through the learned softmax weights (SLS-style), letting training pick the layers.
    """
    out = []
    for t in str(spec).split(","):
        t = t.strip().lower()
        if t == "last":
            out.append(-1)
        elif "-" in t[1:]:
            a, b = t.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(t))
    return tuple(out)


class _SSLAdapter(nn.Module):
    """Presents a HuggingFace SSL encoder through the baseline's `extract_feat` API.

    Any raw-waveform HF speech encoder loads (AutoModel): Wav2Vec2Model for XLS-R-300M/1B,
    HubertModel for mHuBERT-147. Input normalisation follows the checkpoint's own
    preprocessor config (`do_normalize`), so each encoder sees input the way it was
    pretrained: True for XLS-R (unchanged from exp1/exp2), whatever mHuBERT ships with.
    """

    def __init__(self, name="facebook/wav2vec2-xls-r-300m", layers=DEFAULT_LAYERS,
                 freeze=False, grad_ckpt=False):
        super().__init__()
        from transformers import AutoModel, AutoFeatureExtractor
        self.model = AutoModel.from_pretrained(name)
        try:
            self.normalize = bool(AutoFeatureExtractor.from_pretrained(name).do_normalize)
        except Exception:               # no preprocessor config shipped: XLS-R convention
            self.normalize = True
        self.model.config.output_hidden_states = True
        # The baseline calls fairseq with `mask=False`. HuggingFace defaults to
        # apply_spec_augment=True with mask_time_prob=0.075, so it silently replaces 7.5 %
        # of time steps with a learned mask embedding on every training step -- noise the
        # baseline never sees, applied on top of RawBoost. Verified: in train mode two
        # identical inputs gave different outputs until this was disabled.
        self.model.config.apply_spec_augment = False
        # The feature-extractor CNN is always frozen: it is a fixed filterbank in practice
        # and fine-tuning it is unstable at these learning rates.
        self.model.feature_extractor._freeze_parameters()
        n = self.model.config.num_hidden_layers
        bad = [i for i in layers if not -(n + 1) <= i <= n]
        if bad:
            raise ValueError(f"layers {bad} out of range for {name} ({n} layers; use 'last')")
        self.layers = tuple(layers)
        self.out_dim = self.model.config.hidden_size
        if grad_ckpt:
            # recompute activations in backward: ~30 % slower, a large memory saving --
            # what lets XLS-R-1B (48 x 1280) train at a useful batch on one 80 GB card
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        # learned softmax weights over the selected layers
        self.layer_w = nn.Parameter(torch.zeros(len(self.layers)))
        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False

    def extract_feat(self, x):
        if x.ndim == 3:
            x = x[:, :, 0]
        # Zero-mean unit-variance input. XLS-R's own feature extractor sets
        # `do_normalize: True`, so it was pretrained this way.
        #
        # NOTE this is a DEVIATION from the baseline, not a bug fix. Verified against a
        # real fairseq install: the baseline normalises nowhere, and fairseq and HF produce
        # numerically IDENTICAL features for the same input (per-frame cosine 1.000000,
        # max abs diff 6.7e-06). An earlier comment here claimed this was a bug; it was
        # based on comparing fairseq-on-raw against HF-on-normalised. Normalising changes
        # the features substantially (cosine 0.935 raw vs normalised, identically in both
        # frameworks) and its effect on final accuracy has NOT been isolated.
        if self.normalize:
            x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-7)
        out = self.model(x, output_hidden_states=True)
        hs = out.hidden_states                      # tuple length = n_layers + 1
        sel = torch.stack([hs[i] for i in self.layers], dim=0)   # (L, B, T, D)
        w = torch.softmax(self.layer_w, dim=0).view(-1, 1, 1, 1)
        return (sel * w).sum(0)                     # (B, T, D)


class XLSRAasist(nn.Module):
    """XLS-R (or any wav2vec2 checkpoint) + AASIST."""

    def __init__(self, hf_name="facebook/wav2vec2-xls-r-300m", layers=DEFAULT_LAYERS,
                 freeze_ssl=False, lora_r=0, lora_alpha=32, device="cuda",
                 condition_head=False, backend="aasist", mambo_variant="mambo3",
                 grad_ckpt=False):
        """condition_head: add a second output predicting whether the input is degraded.

        The point: the challenge scores clean and noisy separately but forces ONE
        threshold. Our first submission showed the two subsets want different operating
        points (clean 78.7 with 83 % of scores above threshold, noisy 67.2). Reading the
        condition off the evaluation id is forbidden, so the model must infer it from
        audio instead -- which is easy, far easier than detecting spoofing, so the
        auxiliary head is reliable exactly where the primary decision is not.

        One network, two heads: inside the no-ensemble rule.
        """
        super().__init__()
        self.has_condition_head = condition_head
        self.backend_name = backend
        if backend == "mamba":
            # MamBo (XLSR-MamBo), the authors' own backend, vendored under src/mambo/
            # and trained FROM SCRATCH. NOT their released checkpoint: those are
            # ASVspoof-trained, i.e. external spoofing data, which FAQ Q4 forbids.
            from mambo_backend import MamBoBackend

            class _Net(nn.Module):
                def __init__(self, ssl, body):
                    super().__init__()
                    self.ssl_model = ssl
                    self.body = body
                    self.out_layer = body.out_layer   # hook target for the condition head

                def forward(self, x):
                    return self.body(self.ssl_model.extract_feat(x))

            ssl = _SSLAdapter(hf_name, layers, freeze=freeze_ssl, grad_ckpt=grad_ckpt)
            self.net = _Net(ssl, MamBoBackend(in_dim=ssl.out_dim,
                                              variant=mambo_variant)).to(device)
        else:
            M = _load_baseline_module()

            class _Args:                             # the baseline's Model takes args/device
                pass

            self.net = M.Model(_Args(), device)      # builds AASIST with a stub SSLModel
            self.net.ssl_model = _SSLAdapter(hf_name, layers, freeze=freeze_ssl, grad_ckpt=grad_ckpt)
        # the baseline projects 1024 -> 128 before AASIST; keep that, sized to the frontend
        if backend != "mamba" and self.net.ssl_model.out_dim != 1024:
            self.net.LL = nn.Linear(self.net.ssl_model.out_dim, 128)

        if lora_r > 0:
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(
                r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, bias="none",
                target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            )
            self.net.ssl_model.model = get_peft_model(self.net.ssl_model.model, cfg)
            # layer weights stay trainable even when the backbone is adapted
            self.net.ssl_model.layer_w.requires_grad = True

        if condition_head:
            # taps the same pooled representation the spoof head uses
            cond_in = self.net.out_layer.in_features
            self.cond_head = nn.Sequential(
                nn.Linear(cond_in, 64), nn.SELU(), nn.Dropout(0.2),
                nn.Linear(64, 2)).to(device)   # net is already on `device`

    def forward(self, x, return_condition=False):
        if not (self.has_condition_head and return_condition):
            return self.net(x)
        # re-run the backend capturing its penultimate representation
        feat = {}
        h = self.net.out_layer.register_forward_pre_hook(
            lambda m, inp: feat.__setitem__("h", inp[0]))
        try:
            logits = self.net(x)
        finally:
            h.remove()
        return logits, self.cond_head(feat["h"])

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def param_summary(self):
        tot = sum(p.numel() for p in self.parameters())
        tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return f"{tr/1e6:.2f}M trainable / {tot/1e6:.1f}M total ({100*tr/tot:.2f} %)"
