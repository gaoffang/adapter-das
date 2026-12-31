"""Keep Kimi's parser in reasoning mode for an always-thinking template."""

from functools import wraps

from hcu_adapter.infra import post_import
from hcu_adapter.infra.kill_switch import op_disabled


def _always_thinks(serving, request):
    config = getattr(serving.model_config, 'hf_config', None)
    if getattr(config, 'model_type', None) != 'kimi_k25':
        return False
    reasoning = getattr(serving.parser_cls, 'reasoning_parser_cls', None)
    engine = getattr(reasoning, '_parser_engine_cls', None)
    if getattr(engine, '__name__', None) != 'KimiK2Parser':
        return False
    if request.chat_template or serving.chat_template:
        return False
    template = getattr(serving.renderer.tokenizer, 'chat_template', None)
    return (
        isinstance(template, str)
        and '<|kimi_k25_video_placeholder|>' in template
        and 'thinking' not in template
        and template.rstrip().endswith('<|im_assistant|>assistant<|im_middle|><think>\n{%- endif -%}')
    )


def _bind(module):
    serving = getattr(module, 'OpenAIServingChat', None)
    original = getattr(serving, '_effective_chat_template_kwargs', None)
    if original is None or getattr(original, '_hcu_kimi_parser', False):
        return

    @wraps(original)
    def effective(self, request):
        options = original(self, request)
        switches = ('thinking', 'enable_thinking')
        if options and any(options.get(key) is False for key in switches) and _always_thinks(self, request):
            return {key: value for key, value in options.items() if key not in switches}
        return options

    effective._hcu_kimi_parser = True
    serving._effective_chat_template_kwargs = effective


def install():
    if not op_disabled('vllm_kimi_parser'):
        post_import.on_module_loaded('vllm.entrypoints.openai.chat_completion.serving', _bind)
