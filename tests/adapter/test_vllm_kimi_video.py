from types import SimpleNamespace

import numpy as np
import pytest

from hcu_adapter.bridges import vllm_kimi_video as bridge


def _processor(fps=2.0):
    config = dict(temporal_merge_kernel_size=4, sample_fps=fps, timestamp_mode="hh:mm:ss.fff")
    image_processor = SimpleNamespace(media_proc_cfg=config)
    return SimpleNamespace(info=SimpleNamespace(image_processor=image_processor))


def test_timestamp_uses_source_indices_and_preserves_short_tail():
    frames = np.arange(6 * 2 * 3 * 3, dtype=np.uint8).reshape(6, 2, 3, 3)
    metadata = dict(frames_indices=[0, 6, 12, 18, 25, 31], fps=12, total_num_frames=32)
    media = SimpleNamespace(media=(frames, metadata))
    chunks = bridge._split_video_chunks(_processor(8), media)
    assert [len(item['video_chunk']) for item in chunks] == [4, 2]
    assert chunks[1]['prompt'] == '00:00:02.083<|media_begin|>video<|media_content|><|media_pad|><|media_end|>'
    np.testing.assert_array_equal(chunks[1]['video_chunk'][-1], frames[-1])
    slower = bridge._split_video_chunks(_processor(), media)
    assert [len(item['video_chunk']) for item in slower] == [4, 1]
    np.testing.assert_array_equal(slower[-1]['video_chunk'][-1], frames[-1])


def test_raw_frame_sequence_and_invalid_metadata():
    frames = np.zeros((5, 2, 3, 3), dtype=np.uint8)
    assert bridge._split_video_chunks(_processor(), frames)[1]['prompt'].startswith('00:00:02.000')
    with pytest.raises(ValueError, match='metadata'):
        bridge._split_video_chunks(_processor(), (frames, dict(fps=0)))
    with pytest.raises(ValueError, match='at least one'):
        bridge._split_video_chunks(_processor(), frames[:0])


@pytest.mark.parametrize('content,expected', [
    ('<video>\nquestion', False),
    ([{'type': 'image'}, {'type': 'video_url'}], False),
    ([{'type': 'video'}], False),
    ([{'type': 'image'}], True),
    ('text', True),
])
def test_deferred_tokenization_only_for_kimi_video(content, expected):
    config = SimpleNamespace(model_type='kimi_k25', use_unified_vision_chunk=True, video_placeholder='<video>')
    model = SimpleNamespace(hf_config=config)
    renderer = SimpleNamespace(safe_apply_chat_template=lambda *args, **kwargs: kwargs)
    bridge._bind_renderer(renderer)
    render = renderer.safe_apply_chat_template
    bridge._bind_renderer(renderer)
    assert render is renderer.safe_apply_chat_template
    messages = [{'content': content}]
    assert render(model, None, messages, tokenize=True, tools=[]) == {'tokenize': expected, 'tools': []}
    config.model_type = 'other'
    assert render(model, None, messages) == {}


@pytest.mark.parametrize('variables,kwargs,expected', [
    ({'thinking'}, {'enable_thinking': False}, {'enable_thinking': False, 'thinking': False}),
    (set(), {'enable_thinking': False}, {'enable_thinking': False}),
    ({'thinking', 'enable_thinking'}, {'enable_thinking': False}, {'enable_thinking': False}),
    ({'thinking'}, {'enable_thinking': True}, {'enable_thinking': True}),
    ({'thinking'}, {'enable_thinking': False, 'thinking': True}, {'enable_thinking': False, 'thinking': True}),
    ({'thinking'}, {}, {}),
])
def test_kimi_video_respects_declared_template_switches(variables, kwargs, expected):
    config = SimpleNamespace(model_type='kimi_k25', use_unified_vision_chunk=True, video_placeholder='<video>')
    model = SimpleNamespace(hf_config=config)
    renderer = SimpleNamespace(
        safe_apply_chat_template=lambda *args, **options: options,
        resolve_chat_template=lambda *args, **options: 'template',
        _cached_resolve_chat_template_kwargs=lambda template: variables,
    )
    bridge._bind_renderer(renderer)
    assert renderer.safe_apply_chat_template(model, None, [{'content': '<video>'}], **kwargs) == {
        **expected, 'tokenize': False,
    }
    assert renderer.safe_apply_chat_template(model, None, [{'content': 'text'}], **kwargs) == kwargs


def test_native_processor_wins_and_install_is_idempotent(monkeypatch):
    pending = []
    monkeypatch.setattr(bridge.post_import, 'on_module_loaded', lambda *args: pending.append(args))
    native = type('Native', (), {'split_video_chunks': object()})
    original = native.split_video_chunks
    bridge._bind(SimpleNamespace(KimiK25MultiModalProcessor=native))
    assert native.split_video_chunks is original and not pending
    missing = type('Missing', (), {})
    module = SimpleNamespace(KimiK25MultiModalProcessor=missing)
    bridge._bind(module)
    bridge._bind(module)
    assert missing.split_video_chunks is bridge._split_video_chunks
    assert pending == [('vllm.renderers.hf', bridge._bind_renderer)]


def test_disabled(monkeypatch):
    monkeypatch.setattr(bridge, 'op_disabled', lambda name: name == 'vllm_kimi_video')
    monkeypatch.setattr(bridge.post_import, 'on_module_loaded', lambda *args: pytest.fail('hook installed'))
    bridge.install()
