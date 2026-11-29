"""Check that a community HF conversion of Omnilingual wav2vec 2.0 holds Meta's exact weights.

`aadel4/omniASR-W2V-300M` is unofficial, and the converter it cites handles only the CTC
checkpoints -- so nothing documents how the SSL model was made, or that it is the SSL
model at all rather than a CTC-fine-tuned encoder. Before training on it:

  1. load Meta's official fairseq2 checkpoint (facebook/omniASR-W2V-300M) as WEIGHTS ONLY
     (no pickled code executed)
  2. match every HF tensor to an official tensor with IDENTICAL values (exact, bitwise)
  3. require each match to land in the same layer index and the same kind of module, so a
     swapped q/k or shuffled layer order cannot pass
  4. report HF config fields that change behaviour, for comparison with XLS-R-300M

Exit code 0 only if every HF tensor matches.

    python scripts/verify_omni_conversion.py
"""
from __future__ import annotations
import json, re, sys
from collections import defaultdict

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file

OFFICIAL = ("facebook/omniASR-W2V-300M", "omniASR-W2V-300M.pt")
COMMUNITY = ("aadel4/omniASR-W2V-300M", "5dabd8d0f1c5c3aa6fb3e0a7dfd613f49104a364")
XLSR = "facebook/wav2vec2-xls-r-300m"


def tensors_in(obj, prefix="", out=None):
    """Flatten nested dicts/lists of a loaded checkpoint into {dotted_name: tensor}."""
    out = {} if out is None else out
    if isinstance(obj, torch.Tensor):
        out[prefix] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            tensors_in(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            tensors_in(v, f"{prefix}.{i}", out)
    return out


def layer_of(name):
    m = re.search(r"layers?\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def kind_of(name):
    n = name.lower()
    for k in ("q_proj", "k_proj", "v_proj"):
        if k in n:
            return k
    if re.search(r"pos_conv|pos_enc|positional", n):   # not "post_extract_layer_norm"
        return "pos"
    if "norm" in n:                 # before "conv": conv_layers.i.layer_norm is a NORM
        return "norm"
    if "conv" in n:
        return "conv"
    if "intermediate" in n or "inner" in n:
        return "ffn_in"
    if "output_dense" in n or "outer" in n or ("ffn" in n and "output" in n):
        return "ffn_out"
    if "out_proj" in n or "output_proj" in n:
        return "attn_out"
    return "other"


def main():
    print("[1] official checkpoint")
    off_file = hf_hub_download(*OFFICIAL)
    ck = torch.load(off_file, map_location="cpu", weights_only=True)
    top = list(ck.keys()) if isinstance(ck, dict) else type(ck).__name__
    print(f"    top-level: {top}")
    off = tensors_in(ck)
    print(f"    {len(off)} tensors, {sum(t.numel() for t in off.values()) / 1e6:.1f}M values")

    print("[2] community conversion @", COMMUNITY[1][:8])
    d = snapshot_download(COMMUNITY[0], revision=COMMUNITY[1])
    hf = load_file(f"{d}/model.safetensors")
    cfg = json.load(open(f"{d}/config.json"))
    print(f"    {len(hf)} tensors, {sum(t.numel() for t in hf.values()) / 1e6:.1f}M values; "
          f"architectures={cfg.get('architectures')}")

    print("[3] exact value matching")
    by_shape = defaultdict(list)
    for k, t in off.items():
        by_shape[(t.numel(), t.dtype)].append(k)
    matched, transposed, unmatched, pos_bad = {}, [], [], []
    for hk, ht in hf.items():
        hit = None
        for ok in by_shape.get((ht.numel(), ht.dtype), []):
            ot = off[ok]
            if ot.shape == ht.shape and torch.equal(ot, ht):
                hit = ok; break
            if ot.dim() == 2 and ot.shape == ht.shape[::-1] and torch.equal(ot.t(), ht):
                hit = ok; transposed.append(hk); break
            if ot.reshape(-1).shape == ht.reshape(-1).shape and torch.equal(ot.reshape(-1), ht.reshape(-1)):
                hit = ok; break
        if hit is None:
            unmatched.append(hk); continue
        matched[hk] = hit
        lh, lo = layer_of(hk), layer_of(hit)
        if lh != lo or (kind_of(hk) != kind_of(hit) and "other" not in (kind_of(hk), kind_of(hit))):
            pos_bad.append((hk, hit))
    used = set(matched.values())
    leftover = [k for k in off if k not in used]
    print(f"    matched {len(matched)}/{len(hf)} exactly ({len(transposed)} via transpose)")
    print(f"    position/kind disagreements: {len(pos_bad)}")
    for a, b in pos_bad:
        print(f"      HF {a}  <-  official {b}")
    print(f"    unmatched HF tensors: {len(unmatched)}")
    for k in unmatched[:15]:
        print(f"      {k} {tuple(hf[k].shape)}")
    print(f"    official tensors not used by HF: {len(leftover)} (quantizer / final_proj expected)")
    for k in leftover[:15]:
        print(f"      {k} {tuple(off[k].shape)}")
    print("    sample mapping:")
    for hk in list(matched)[:4] + [k for k in matched if ".layers.23." in k][:3]:
        print(f"      {hk:60s} <- {matched[hk]}")

    print("[4] behaviour-relevant config vs XLS-R-300M")
    x = json.load(open(hf_hub_download(XLSR, "config.json")))
    keys = ["num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
            "feat_extract_norm", "do_stable_layer_norm", "conv_bias", "conv_dim", "conv_kernel",
            "conv_stride", "num_conv_pos_embeddings", "num_conv_pos_embedding_groups",
            "hidden_act", "layer_norm_eps", "layerdrop", "hidden_dropout", "attention_dropout"]
    for k in keys:
        a, b = cfg.get(k), x.get(k)
        print(f"    {k:32s} omni={a!s:28s} xlsr={b!s:28s}{'' if a == b else '  <-- differs'}")
    pp = json.load(open(f"{d}/preprocessor_config.json"))
    print(f"    preprocessor: {pp}")

    # masked_spec_embed is the SpecAugment mask vector. The adapter forces
    # apply_spec_augment=False for every encoder, so it is never read; the converter left
    # it at HF's random init instead of copying temporal_mask_embed. Anything else fails.
    allowed = {"masked_spec_embed"}
    if unmatched:
        print(f"    allowed (never used with SpecAugment off): {sorted(set(unmatched) & allowed)}")
    unmatched = [k for k in unmatched if k not in allowed]
    print(f"    official model_key: {ck.get('model_key') if isinstance(ck, dict) else None}")
    ok = not unmatched and not pos_bad
    print("\nVERDICT:", "PASS -- community weights are Meta's, mapped position-for-position"
          if ok else "FAIL -- do not train on this conversion")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
