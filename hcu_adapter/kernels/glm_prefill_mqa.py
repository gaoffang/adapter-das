"""GLM 32-head non-paged prefill scorer for gfx938."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _scores(queries, keys, scales, weights, starts, ends, output, width,
            query_stride, weight_stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    begin = tl.load(starts + row)
    end = tl.load(ends + row)
    valid = (columns >= begin) & (columns < end) & (columns < width)
    target = output + row.to(tl.int64) * width + columns
    if (tl.program_id(1) * BLOCK < end) & ((tl.program_id(1) + 1) * BLOCK > begin):
        head = tl.arange(0, 32)
        dim = tl.arange(0, 128)
        query = tl.load(queries + row * query_stride + head[:, None] * 128 + dim[None, :])
        key = tl.load(keys + columns[None, :] * 128 + dim[:, None], columns[None, :] < width, other=0.0)
        scale = tl.load(scales + columns, columns < width, other=0.0)
        weight = tl.load(weights + row * weight_stride + head)
        dot = tl.dot(query, key, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
        logits = tl.sum(tl.maximum(dot * scale[None, :], 0.0) * weight[:, None], axis=0)
        tl.store(target, tl.where(valid, logits, -float('inf')), columns < width)
    else:
        tl.store(target, -float('inf'), columns < width)


def supports(query, kv, weights, starts, ends):
    keys, scales = kv
    rows, width = query.shape[0], keys.shape[0]
    return (
        query.is_cuda and bool(torch.version.hip)
        and query.shape == (rows, 32, 128) and keys.shape == (width, 128)
        and weights.shape == (rows, 32) and scales.numel() == width
        and starts.shape == ends.shape == (rows,)
        and query.dtype == keys.dtype == torch.float8_e4m3fn
        and weights.dtype == scales.dtype == torch.float32
        and starts.dtype == ends.dtype == torch.int32
        and all(tensor.device == query.device for tensor in (keys, scales, weights, starts, ends))
        and torch.cuda.get_device_properties(query.device).gcnArchName.split(':')[0] == 'gfx938'
    )


@lru_cache(maxsize=1)
def _lightop_mqa():
    try:
        from lightop import attention
    except ModuleNotFoundError as exc:
        if exc.name not in ('lightop', 'lightop.attention'):
            raise
        return None
    return getattr(attention, 'mqa_logits', None)


def prefill(query, kv, weights, starts, ends):
    """Use native FP8 math, restoring exact masks even for nonmonotone intervals."""
    from hcu_adapter.infra.hcu_env import vllm_custom_ops_allowed
    from vllm.logger import init_logger

    kernel = _lightop_mqa() if vllm_custom_ops_allowed() else None
    logger = init_logger('vllm.hcu.glm_sparse_indexer')
    if kernel is None:
        logger.info_once('GLM DSA prefill: tiled Triton fallback')
        return score(query, kv, weights, starts, ends)

    from .vllm_prefill_mqa_lightop import _mask_intervals

    keys, scales = kv
    rows, width = query.shape[0], keys.shape[0]
    with torch.cuda.device(query.device):
        output = kernel(query.contiguous(), keys.contiguous(), weights.contiguous(),
                        torch.zeros_like(starts), torch.full_like(ends, width),
                        scales.reshape(-1).contiguous())
        if (output.shape != (rows, width) or output.device != query.device
                or output.dtype != torch.float32 or output.stride(1) != 1
                or output.stride(0) < width):
            raise RuntimeError('Invalid GLM DSA LightOp prefill output')
        _mask_intervals[(rows, triton.cdiv(width, 1024))](
            output, starts.contiguous(), ends.contiguous(), width, output.stride(0),
            1024, num_warps=4,
        )
        logger.info_once('GLM DSA prefill: LightOp FP8 MQA with per-row interval mask')
        return output


def score(query, kv, weights, starts, ends):
    """Score inputs admitted by supports(), without a [heads, rows, width] workspace."""
    keys, scales = kv
    rows, width = query.shape[0], keys.shape[0]
    output = torch.empty((rows, width), device=query.device, dtype=torch.float32)
    if rows and width:
        queries = query.to(torch.bfloat16).contiguous()
        key_values = keys.to(torch.bfloat16).contiguous()
        row_weights = weights.contiguous()
        _scores[(rows, triton.cdiv(width, 128))](
            queries, key_values, scales.contiguous(), row_weights, starts.contiguous(),
            ends.contiguous(), output, width, queries.stride(0), row_weights.stride(0),
            BLOCK=128, num_warps=4, num_stages=1,
        )
    return output
