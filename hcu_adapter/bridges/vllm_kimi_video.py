"""Supply the missing Kimi vision-chunk contract on vLLM 0.33."""

import math
import time
from functools import wraps

from hcu_adapter.infra import post_import
from hcu_adapter.infra.kill_switch import op_disabled


def _frame_indices(total, fps, sample_fps, limit):
    import numpy as np

    if total < 1 or not all(math.isfinite(rate) and rate > 0 for rate in (fps, sample_fps)):
        raise ValueError('Invalid Kimi video frame metadata')
    count = max(1, round(total * min(fps, sample_fps) / fps))
    if limit > 0:
        count = min(count, limit)
    return np.linspace(0, total - 1, count).round().astype(int).tolist()


def _bind_sampling(module):
    tracker = getattr(module, 'BaseMultiModalItemTracker', None)
    prop = getattr(tracker, 'video_processor_name', None)
    if not isinstance(prop, property) or getattr(prop.fget, '_hcu_kimi_sampling', False):
        return

    from vllm import envs
    from vllm.multimodal.video import VIDEO_LOADER_REGISTRY, VideoBackend

    registered = {}
    for rate in (2, 8):
        name = f'HcuKimiVision{rate}FPS'
        key = f'hcu_kimi_uniform_{rate}fps'
        if key in VIDEO_LOADER_REGISTRY.name2class or VIDEO_LOADER_REGISTRY.get_backend_for_video_processor(name):
            continue

        class KimiUniformSampler(VideoBackend):
            sample_fps = rate

            @classmethod
            def compute_frames_index_to_sample(cls, source, target, **kwargs):
                if target.fps > 0 or source.original_fps <= 0:
                    return super().compute_frames_index_to_sample(source, target, **kwargs)
                return _frame_indices(source.total_frames_num, source.original_fps, cls.sample_fps, target.num_frames)

        VIDEO_LOADER_REGISTRY.register(key, video_processor=name)(KimiUniformSampler)
        registered[rate] = name

    @wraps(prop.fget)
    def processor_name(self):
        native = prop.fget(self)
        config = self.model_config.hf_config
        if (native not in (None, 'Kimi_K25VideoProcessor')
                or VIDEO_LOADER_REGISTRY.get_backend_for_video_processor(native)
                or getattr(config, 'model_type', None) != 'kimi_k25'
                or not self.use_unified_vision_chunk_modality or envs.VLLM_VIDEO_LOADER_BACKEND != 'opencv'
                or (self.media_io_kwargs or {}).get('video')):
            return native
        processor = self.mm_processor
        if getattr(type(processor), 'split_video_chunks', None) is not _split_video_chunks:
            return native
        return registered.get(processor.info.image_processor.media_proc_cfg.get('sample_fps'), native)

    processor_name._hcu_kimi_sampling = True
    tracker.video_processor_name = prop.getter(processor_name)


def _split_video_chunks(self, video):
    import numpy as np
    from PIL import Image

    config = self.info.image_processor.media_proc_cfg
    stride = int(config["temporal_merge_kernel_size"])
    sample_fps = float(config["sample_fps"])
    if stride <= 0 or not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("Invalid Kimi video sampling configuration")
    if config["timestamp_mode"] != "hh:mm:ss.fff":
        raise ValueError("Unsupported Kimi video timestamp format")

    decoded = getattr(video, "media", video)
    frames, metadata = decoded if isinstance(decoded, tuple) else (decoded, {})
    if not len(frames):
        raise ValueError("Kimi requires at least one video frame")
    indices = metadata.get("frames_indices", range(len(frames)))
    fps = float(metadata.get("fps", sample_fps))
    if len(indices) != len(frames) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid Kimi video frame metadata")
    count = len(frames)
    if metadata.get("total_num_frames"):
        target = round(metadata["total_num_frames"] * min(fps, sample_fps) / fps)
        count = min(count, max(1, target))
    selected = np.linspace(0, len(frames) - 1, count).round().astype(int)
    chunks = []
    for start in range(0, count, stride):
        seconds = indices[selected[start]] / fps
        timestamp = time.strftime("%H:%M:%S", time.gmtime(seconds))
        timestamp += f".{int((seconds % 1) * 1000):03d}"
        images = [Image.fromarray(frames[index]) for index in selected[start:start + stride]]
        chunks.append({
            "type": "video_chunk",
            "video_chunk": images,
            "prompt": timestamp + "<|media_begin|>video<|media_content|><|media_pad|><|media_end|>",
        })
    return chunks


def _contains_video(content, placeholder):
    if isinstance(content, str):
        return placeholder in content
    return isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") in ("video", "video_url")
        for part in content
    )


def _bind_renderer(module):
    original = module.safe_apply_chat_template
    if getattr(original, "_hcu_kimi_video", False):
        return

    @wraps(original)
    def render(model_config, tokenizer, conversation, **kwargs):
        config = getattr(model_config, "hf_config", None)
        if (
            getattr(config, "model_type", None) == "kimi_k25"
            and getattr(config, "use_unified_vision_chunk", False)
            and getattr(config, "video_placeholder", None)
            and any(_contains_video(message.get("content"), config.video_placeholder)
                    for message in conversation)
        ):
            kwargs["tokenize"] = False
            if kwargs.get("enable_thinking") is False and "thinking" not in kwargs:
                template = module.resolve_chat_template(
                    tokenizer, kwargs.get("chat_template"), kwargs.get("tools"),
                    model_config=model_config,
                )
                if template:
                    variables = module._cached_resolve_chat_template_kwargs(template)
                    if "thinking" in variables and "enable_thinking" not in variables:
                        kwargs["thinking"] = False
        return original(model_config, tokenizer, conversation, **kwargs)

    render._hcu_kimi_video = True
    module.safe_apply_chat_template = render


def _bind(module):
    processor = getattr(module, "KimiK25MultiModalProcessor", None)
    if isinstance(processor, type) and not hasattr(processor, "split_video_chunks"):
        processor.split_video_chunks = _split_video_chunks
        post_import.on_module_loaded("vllm.renderers.hf", _bind_renderer)
        post_import.on_module_loaded("vllm.renderers.chat_utils.item_tracker", _bind_sampling)


def install():
    if not op_disabled("vllm_kimi_video"):
        post_import.on_module_loaded("vllm.model_executor.models.kimi_k25", _bind)
