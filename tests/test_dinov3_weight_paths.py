"""The directory given to DINOv3 is a literal path, even when it contains glob syntax."""

from contextlib import contextmanager

import numpy as np
import pytest
import safetensors
from safetensors.numpy import save_file


@pytest.mark.parametrize("explicit", [False, True])
def test_dinov3_reads_only_the_selected_weights(tmp_path, monkeypatch, explicit):
    from trellmlx.models.dinov3 import load_dinov3_weights

    chosen = tmp_path / "models[1]"
    for folder, base in ((chosen, 10), (tmp_path / "models1", 20)):
        folder.mkdir()
        for part in (2, 1):
            save_file({"marker": np.array([base + part])}, folder / f"part-{part}.safetensors")

    class ReadWeights(Exception):
        pass

    expected = [12] if explicit else [11, 12]
    seen = []
    open_file = safetensors.safe_open

    @contextmanager
    def observe(filename, **kwargs):
        with open_file(filename, **kwargs) as shard:
            seen.append(int(shard.get_tensor("marker")[0]))
            yield shard
        if len(seen) == len(expected):
            raise ReadWeights

    monkeypatch.setattr(safetensors, "safe_open", observe)
    with pytest.raises(ReadWeights):
        load_dinov3_weights(None, str(chosen / "part-2.safetensors" if explicit else chosen))
    assert seen == expected
