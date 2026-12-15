"""Model construction, LoRA semantics, checkpoint loading and the shared backbone, all on tiny random configs."""
import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from conftest import tiny_wav2vec2, tiny_wavlm

from rvsd.models import (
    AttnLoraLinear,
    SharedWavLMDualHead,
    SSLDetector,
    frozen_backbone_sha256,
    load_trainable_state,
    trainable_keys,
)
from rvsd.models.backbones import collect_hidden_states

ARCHS = ["mhfa_disp", "sls_aasist", "nes2net_x"]


def _detector(arch, backbone=None, seed=0):
    torch.manual_seed(seed)
    det = SSLDetector(arch=arch, backbone_name="tiny", backbone=backbone or tiny_wavlm(), lora_r=4)
    # LoRA B starts at zero; randomise it so adapters matter in the comparisons below.
    for m in det.modules():
        if isinstance(m, AttnLoraLinear):
            torch.nn.init.normal_(m.lora_B.weight, std=0.05)
    return det.eval()


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("backbone_fn", [tiny_wavlm, tiny_wav2vec2], ids=["wavlm", "wav2vec2"])
def test_forward_shapes_and_finite(arch, backbone_fn, wave_batch):
    wave, mask = wave_batch
    det = _detector(arch, backbone_fn())
    with torch.no_grad():
        out = det(wave, mask)
    assert out["logit"].shape == (2,) and out["mil_logit"].shape == (2,)
    assert torch.isfinite(out["logit"]).all() and torch.isfinite(out["mil_logit"]).all()


@pytest.mark.parametrize("arch", ARCHS)
def test_only_lora_norms_and_head_are_trainable(arch):
    det = _detector(arch)
    keys = trainable_keys(det)
    assert keys and all(k.startswith(("ssl.backbone.", "ssl.per_layer_ln.", "head.")) for k in keys)
    assert all(("lora_" in k) for k in keys if k.startswith("ssl.backbone."))
    assert not any(p.requires_grad for n, p in det.named_parameters() if "base_layer" in n)


def test_lora_weight_property_matches_forward():
    base = torch.nn.Linear(8, 6)
    lin = AttnLoraLinear(base, r=2, alpha=4.0, dropout=0.0)
    torch.nn.init.normal_(lin.lora_B.weight)
    x = torch.randn(3, 8)
    torch.testing.assert_close(lin(x), F.linear(x, lin.weight, lin.bias), atol=1e-6, rtol=1e-5)
    assert lin.weight.shape == base.weight.shape


@pytest.mark.parametrize("arch", ARCHS)
def test_checkpoint_roundtrip_is_exact(arch, wave_batch):
    wave, mask = wave_batch
    base = tiny_wavlm()  # same frozen base on both sides, as when the backbone comes from the hub
    src = _detector(arch, copy.deepcopy(base), seed=1)
    state = {k: v.clone() for k, v in src.state_dict().items() if k in trainable_keys(src)}
    dst = _detector(arch, copy.deepcopy(base), seed=2)  # different head init and different LoRA
    with torch.no_grad():
        assert not torch.allclose(src(wave, mask)["logit"], dst(wave, mask)["logit"])
    load_trainable_state(dst, state)
    with torch.no_grad():
        torch.testing.assert_close(src(wave, mask)["logit"], dst(wave, mask)["logit"])


def test_strict_load_rejects_missing_extra_and_misshaped_keys():
    det = _detector("mhfa_disp")
    state = {k: v.clone() for k, v in det.state_dict().items() if k in trainable_keys(det)}
    load_trainable_state(det, state)  # baseline succeeds

    missing = dict(state)
    missing.pop(next(iter(missing)))
    with pytest.raises(RuntimeError, match="missing"):
        load_trainable_state(det, missing)

    extra = {**state, "head.bogus": torch.zeros(1)}
    with pytest.raises(RuntimeError, match="unexpected"):
        load_trainable_state(det, extra)

    key = next(k for k in state if k.startswith("head.") and state[k].ndim == 2)
    bad = {**state, key: torch.zeros(1, 1)}
    with pytest.raises(RuntimeError, match="shape"):
        load_trainable_state(det, bad)


def test_unknown_arch_rejected():
    with pytest.raises(ValueError):
        SSLDetector(arch="nope", backbone=tiny_wavlm())


def test_collect_hidden_states_pins_final_state():
    hs = (torch.zeros(1), torch.ones(1), torch.full((1,), 7.0))
    out = SimpleNamespace(hidden_states=hs, last_hidden_state=torch.full((1,), 3.0))
    got = collect_hidden_states(out)
    assert len(got) == 3 and got[-1].item() == 3.0 and got[1].item() == 1.0


def test_shared_wavlm_matches_independent_detectors(wave_batch):
    wave, mask = wave_batch
    base = tiny_wavlm()
    left = _detector("mhfa_disp", copy.deepcopy(base), seed=3)
    right = _detector("mhfa_disp", copy.deepcopy(base), seed=4)
    ref_l, ref_r = copy.deepcopy(left), copy.deepcopy(right)
    with torch.no_grad():
        want_l, want_r = ref_l(wave, mask), ref_r(wave, mask)
    assert not torch.allclose(want_l["logit"], want_r["logit"])
    dual = SharedWavLMDualHead(left, right, check_backbone_name=False)
    with torch.no_grad():
        got = dual(wave, mask)
    for slot, want in (("wavlm_0", want_l), ("wavlm_1", want_r)):
        for k in ("logit", "mil_logit"):
            torch.testing.assert_close(got[slot][k], want[k], atol=1e-5, rtol=1e-5)
    assert dual._selector.name == "wavlm_0"  # selector is restored after a pass


def test_shared_wavlm_rejects_mismatched_bases_and_hashes():
    a = _detector("mhfa_disp", tiny_wavlm(), seed=1)
    b = _detector("mhfa_disp", tiny_wavlm(), seed=2)  # independently initialised base
    with pytest.raises(ValueError, match="SHA-256"):
        SharedWavLMDualHead(a, b, check_backbone_name=False)
    base = tiny_wavlm()
    c, d = _detector("mhfa_disp", copy.deepcopy(base)), _detector("mhfa_disp", copy.deepcopy(base))
    with pytest.raises(ValueError, match="SHA-256"):
        SharedWavLMDualHead(c, d, expected_base_sha256="0" * 64, check_backbone_name=False)
    e, f = _detector("sls_aasist", copy.deepcopy(base)), _detector("mhfa_disp", copy.deepcopy(base))
    with pytest.raises(ValueError, match="mhfa_disp"):
        SharedWavLMDualHead(e, f, check_backbone_name=False)


def test_frozen_backbone_hash_ignores_lora_and_is_stable():
    base = tiny_wavlm()
    d1 = _detector("mhfa_disp", copy.deepcopy(base), seed=1)
    d2 = _detector("mhfa_disp", copy.deepcopy(base), seed=2)
    assert frozen_backbone_sha256(d1.ssl.backbone) == frozen_backbone_sha256(d2.ssl.backbone)
