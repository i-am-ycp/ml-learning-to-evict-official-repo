from types import SimpleNamespace

import pytest

from kvcompression.rl.environments.kvsorting_env import KVSortingEnvironmentV2


def test_reset_iterator_restarts_exhausted_dataloader():
    env = object.__new__(KVSortingEnvironmentV2)
    env.dataloader = [SimpleNamespace(value=1), SimpleNamespace(value=2)]
    env.dataloader_iter = iter(env.dataloader)

    assert next(env.dataloader_iter).value == 1
    assert next(env.dataloader_iter).value == 2
    with pytest.raises(StopIteration):
        next(env.dataloader_iter)

    env.reset_iterator()

    assert next(env.dataloader_iter).value == 1
