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
    assert pending == [
        ('vllm.renderers.hf', bridge._bind_renderer),
        ('vllm.renderers.chat_utils.item_tracker', bridge._bind_sampling),
    ]


@pytest.mark.parametrize('total,fps,rate,limit,count', [
    (38, 12, 8, 32, 25), (62, 12, 8, 32, 32), (457, 29.706, 8, 32, 32),
    (457, 29.706, 2, 32, 31), (1, 30, 8, -1, 1), (5, 2, 8, 32, 5),
])
def test_video_indices_round_once_in_source_coordinates(total, fps, rate, limit, count):
    indices = bridge._frame_indices(total, fps, rate, limit)
    assert indices == np.linspace(0, total - 1, count).round().astype(int).tolist()
    assert len(set(indices)) == count


@pytest.mark.parametrize('total,fps', [(0, 1), (20, 0), (4, float('nan'))])
def test_video_indices_reject_invalid_source(total, fps):
    with pytest.raises(ValueError, match='metadata'):
        bridge._frame_indices(total, fps, 8, 32)


def test_kimi_sampling_respects_native_and_explicit_settings(monkeypatch):
    import sys

    registry = SimpleNamespace(name2class={}, mappings={})
    registry.get_backend_for_video_processor = registry.mappings.get

    def register(key, video_processor):
        def store(cls):
            registry.name2class[key] = cls
            registry.mappings[video_processor] = key
            return cls
        return store

    registry.register = register
    envs = SimpleNamespace(VLLM_VIDEO_LOADER_BACKEND='opencv')
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(envs=envs))
    monkeypatch.setitem(sys.modules, 'vllm.multimodal.video', SimpleNamespace(
        VIDEO_LOADER_REGISTRY=registry, VideoBackend=object,
    ))

    class Processor:
        split_video_chunks = bridge._split_video_chunks
        info = _processor(8).info

    class Tracker:
        model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type='kimi_k25'))
        use_unified_vision_chunk_modality = True
        mm_processor = Processor()
        media_io_kwargs = None
        video_processor_name = property(lambda self: 'Kimi_K25VideoProcessor')

    module = SimpleNamespace(BaseMultiModalItemTracker=Tracker)
    bridge._bind_sampling(module)
    bridge._bind_sampling(module)
    tracker = Tracker()
    native = 'Kimi_K25VideoProcessor'
    source = SimpleNamespace(total_frames_num=38, original_fps=12)
    target = SimpleNamespace(num_frames=32, fps=-1)
    for rate, expected in ((8, 25), (2, 6)):
        tracker.mm_processor.info.image_processor.media_proc_cfg['sample_fps'] = rate
        sampler = registry.name2class[registry.mappings[tracker.video_processor_name]]
        assert len(sampler.compute_frames_index_to_sample(source, target)) == expected
    tracker.media_io_kwargs = {'video': {'num_frames': 12}}
    assert tracker.video_processor_name == native
    tracker.media_io_kwargs = None
    envs.VLLM_VIDEO_LOADER_BACKEND = 'custom'
    assert tracker.video_processor_name == native
    envs.VLLM_VIDEO_LOADER_BACKEND = 'opencv'
    registry.mappings[native] = 'upstream'
    assert tracker.video_processor_name == native
    registry.mappings.clear()
    tracker.model_config.hf_config.model_type = 'other'
    assert tracker.video_processor_name == native


def test_disabled(monkeypatch):
    monkeypatch.setattr(bridge, 'op_disabled', lambda name: name == 'vllm_kimi_video')
    monkeypatch.setattr(bridge.post_import, 'on_module_loaded', lambda *args: pytest.fail('hook installed'))
    bridge.install()
