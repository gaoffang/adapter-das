"""Dispatch contracts and native checks for GLM DSA prefill."""
from types import SimpleNamespace

import pytest
import torch

from hcu_adapter.kernels import glm_prefill_mqa
from hcu_adapter.kernels.glm_prefill_mqa import score, supports


@pytest.mark.parametrize('mode', ['0', '1', None, 'bad'])
def test_lightop_fallback(monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS', raising=False)
    else:
        monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', mode)
    calls = []
    monkeypatch.setattr(glm_prefill_mqa, '_lightop_mqa', lambda: calls.append('probe'))
    monkeypatch.setattr(glm_prefill_mqa, 'score', lambda *args: 'triton')
    if mode == 'bad':
        with pytest.raises(ValueError):
            glm_prefill_mqa.prefill(None, None, None, None, None)
    else:
        assert glm_prefill_mqa.prefill(None, None, None, None, None) == 'triton'
    assert calls == (['probe'] if mode in ('1', None) else [])


def test_prefill_admission(monkeypatch):
    def tensor(shape, dtype):
        return SimpleNamespace(shape=shape, dtype=dtype, device='cuda:0', is_cuda=True)

    query = tensor((65, 32, 128), torch.float8_e4m3fn)
    keys = tensor((2049, 128), query.dtype)
    scales = tensor((2049, 1), torch.float32)
    scales.numel = lambda: 2049
    weights = tensor((65, 32), torch.float32)
    starts = tensor((65,), torch.int32)
    ends = tensor((65,), torch.int32)
    args = query, (keys, scales), weights, starts, ends
    device = SimpleNamespace(gcnArchName='gfx938:sramecc+')
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: device)
    monkeypatch.setattr(torch.version, 'hip', 'test')
    assert supports(*args)
    for target, attr, value in [
        (device, 'gcnArchName', 'gfx936'), (query, 'is_cuda', False),
        (query, 'shape', (65, 64, 128)), (keys, 'dtype', torch.bfloat16),
        (weights, 'dtype', torch.bfloat16), (scales, 'device', 'cuda:1'),
        (starts, 'dtype', torch.int64), (ends, 'shape', (64,)),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(target, attr, value)
            assert not supports(*args)


@pytest.mark.parametrize('native', [False, True])
@pytest.mark.parametrize('rows,width', [(17, 257), (65, 2049), (7, 100020)])
def test_prefill_scores(rows, width, native, monkeypatch):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip('requires gfx938')
    if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx938':
        pytest.skip('requires gfx938')
    torch.manual_seed(53)
    query = torch.randn(rows, 32, 128, device='cuda').to(torch.float8_e4m3fn)
    keys = torch.randn(width, 128, device='cuda').to(query.dtype)
    scales = torch.rand(width, 1, device='cuda')
    weights = torch.randn(rows, 32, device='cuda')
    starts = torch.zeros(rows, dtype=torch.int32, device='cuda')
    ends = torch.arange(width - rows + 1, width + 1, dtype=torch.int32, device='cuda')
    starts[::3] = 137
    ends[::5] = 137
    args = query, (keys, scales), weights, starts, ends
    assert supports(*args)
    if native:
        if glm_prefill_mqa._lightop_mqa() is None:
            pytest.skip('requires LightOp')
        monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
        monkeypatch.setattr(glm_prefill_mqa, 'score', lambda *args: pytest.fail('unexpected fallback'))
        actual = glm_prefill_mqa.prefill(*args)
        dot = torch.einsum('rhd,kd->rhk', query.float(), keys.float())
    else:
        actual = score(*args)
        dot = torch.einsum('rhd,kd->rhk', query.bfloat16(), keys.bfloat16())
    expected = ((dot.float() * scales.flatten()).relu() * weights.unsqueeze(-1)).sum(1)
    columns = torch.arange(width, device='cuda')
    expected.masked_fill_((columns < starts[:, None]) | (columns >= ends[:, None]), -torch.inf)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-3)
