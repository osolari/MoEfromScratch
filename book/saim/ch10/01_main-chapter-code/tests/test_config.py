"""Configuration, schedule, parameter accounting and serialization names."""
from dataclasses import FrozenInstanceError, asdict, replace

import pytest
import torch

from config import (DenseBaselineConfig, MiniDeepSeekMoE16x2Config,
                    MiniDeepSeekMoEConfig, MiniDeepSeekMoESmokeConfig)
from model import DecoderBlock, MiniDeepSeekMoE
from step_01_config import DenseFFN, MiniDeepSeekMoELayer
from step_04_train import smoke
from step_06_compare import parameters


@pytest.mark.parametrize("factory,shape,sizes", [
    (DenseBaselineConfig, (2,2,128,4,64,512), (541184,541184,529536)),
    (MiniDeepSeekMoESmokeConfig, (2,1,128,4,64,512), (640000,541696,530048)),
    (MiniDeepSeekMoE16x2Config, (6,1,512,8,256,3072), (89868288,34818048,34673152))])
def test_variants(factory,shape,sizes):
    cfg = factory()
    assert (cfg.layers,cfg.prefix,cfg.width,cfg.heads,cfg.context,cfg.hidden) == shape
    assert cfg.vocab == 29 and cfg.capacity == 32
    assert cfg.shared*cfg.shared_width + cfg.k*cfg.routed == cfg.hidden
    assert cfg == MiniDeepSeekMoEConfig(**asdict(cfg))
    assert parameters(cfg) == sizes


def test_smoke_override_is_local():
    assert smoke() == replace(MiniDeepSeekMoESmokeConfig(),capacity=4)
    with pytest.raises(FrozenInstanceError):
        smoke().prefix = 0
    assert MiniDeepSeekMoESmokeConfig().capacity == 32


@pytest.mark.parametrize("change", [
    {"width":0},{"width":127},{"layers":0},{"heads":0},{"heads":True},{"heads":1.0},
    {"hidden":-4},{"context":0},{"prefix":-1},{"prefix":3},{"vocab":0},
    {"experts":1},{"shared":0},{"routed":0},{"shared_width":-1},{"capacity":False},
    {"capacity":0},{"k":0},{"k":5},{"balance":"unknown"},{"prefix":2}])
def test_invalid_configs(change):
    with pytest.raises(ValueError):
        MiniDeepSeekMoEConfig(**change)


@pytest.mark.parametrize("prefix", [0,1,2,3])
def test_rebuild_schedule_and_sizes(tiny,prefix):
    cfg = replace(tiny, prefix=prefix, balance="none")
    model = MiniDeepSeekMoE(cfg)
    assert len(model.blocks) == cfg.layers
    for i, block in enumerate(model.blocks):
        assert isinstance(block,DecoderBlock)
        assert isinstance(block.ffn,DenseFFN if i<prefix else MiniDeepSeekMoELayer)
        assert block.attn.qkv.weight.shape == (3*cfg.width,cfg.width)
        assert block.attn.heads == cfg.heads
        if i>=prefix:
            assert block.ffn.c == cfg.capacity
            assert len(block.ffn.bank) == cfg.experts
            assert len(block.ffn.shared.experts) == cfg.shared
    assert parameters(cfg)[0] == sum(p.numel() for p in model.parameters())
    assert model.embed.token.weight is not model.head.weight


def test_registered_layer_buffers(tiny):
    model = MiniDeepSeekMoE(tiny).double()
    tensors = model.state_dict()
    for i in (1,2):
        key = f"blocks.{i}.ffn.bias"
        assert key in tensors and key not in dict(model.named_parameters())
        assert tensors[key].shape == (4,) and tensors[key].dtype == torch.double
        assert not tensors[key].any()
    assert all(not k.endswith(".allowed") for k in tensors)
    a,b = model.blocks[1].ffn.bias,model.blocks[2].ffn.bias
    a[1] = 1.
    assert b[1] == 0.


def test_capacity_changes_no_parameters(tiny):
    assert parameters(tiny) == parameters(replace(tiny, capacity=7))
    assert parameters(tiny)[0]-parameters(tiny)[1] == 2*2*3*8*4


@pytest.mark.parametrize("key", ["alpha", "gamma"])
@pytest.mark.parametrize("value", [-.1, float("inf"), float("nan"), True, "0"])
def test_nonnegative_finite_gain(key, value):
    from reference_model import Design
    for factory in (MiniDeepSeekMoEConfig, Design):
        with pytest.raises(ValueError):
            factory(**{key: value})
