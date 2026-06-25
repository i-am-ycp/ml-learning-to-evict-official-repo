from pathlib import Path

import pytest
from omegaconf import OmegaConf

from kvcompression.hooks.extractors import ExtractAttentionTensors


def make_extractor(tmp_path: Path, **config):
    extractor = object.__new__(ExtractAttentionTensors)
    cfg = OmegaConf.create(config)
    configured_layers = cfg.get("store_layers", None)
    configured_heads = cfg.get("store_kv_heads", None)
    extractor.store_layers = (
        None if configured_layers is None else {int(i) for i in configured_layers}
    )
    extractor.store_kv_heads = (
        None if configured_heads is None else {int(i) for i in configured_heads}
    )
    extractor.output_path = tmp_path
    return extractor


def test_kv_head_filter_defaults_to_all_heads(tmp_path):
    extractor = make_extractor(tmp_path)

    assert list(extractor._kv_head_indices(4)) == [0, 1, 2, 3]


def test_kv_head_filter_selects_requested_heads(tmp_path):
    extractor = make_extractor(tmp_path, store_kv_heads=[3, 1])

    assert extractor._kv_head_indices(4) == [1, 3]


def test_kv_head_filter_rejects_invalid_head(tmp_path):
    extractor = make_extractor(tmp_path, store_kv_heads=[4])

    with pytest.raises(ValueError, match="outside"):
        extractor._kv_head_indices(4)
