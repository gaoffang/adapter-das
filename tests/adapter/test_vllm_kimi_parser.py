from types import SimpleNamespace

import pytest

from hcu_adapter.bridges import vllm_kimi_parser as bridge


TEMPLATE = '<|kimi_k25_video_placeholder|>\n<|im_assistant|>assistant<|im_middle|><think>\n{%- endif -%}'


def _chat():
    class Chat:
        chat_template = None
        model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type='kimi_k25'))
        renderer = SimpleNamespace(tokenizer=SimpleNamespace(chat_template=TEMPLATE))
        parser_cls = SimpleNamespace(reasoning_parser_cls=SimpleNamespace(
            _parser_engine_cls=type('KimiK2Parser', (), {}),
        ))

        def _effective_chat_template_kwargs(self, request):
            return request.chat_template_kwargs

    module = SimpleNamespace(OpenAIServingChat=Chat)
    bridge._bind(module)
    original = Chat._effective_chat_template_kwargs
    bridge._bind(module)
    assert original is Chat._effective_chat_template_kwargs
    return Chat()


@pytest.mark.parametrize('key', ['thinking', 'enable_thinking'])
def test_only_parser_options_change(key):
    chat = _chat()
    options = {key: False, 'add_generation_prompt': True}
    request = SimpleNamespace(chat_template=None, chat_template_kwargs=options)
    assert chat._effective_chat_template_kwargs(request) == {'add_generation_prompt': True}
    assert options == {key: False, 'add_generation_prompt': True}
    options[key] = True
    assert chat._effective_chat_template_kwargs(request) is options


@pytest.mark.parametrize('override', ['model', 'request', 'server', 'template', 'parser', 'missing'])
def test_upstream_wins(override):
    chat = _chat()
    options = {'enable_thinking': False}
    request = SimpleNamespace(chat_template=None, chat_template_kwargs=options)
    if override == 'model':
        chat.model_config.hf_config.model_type = 'other'
    elif override == 'request':
        request.chat_template = 'custom'
    elif override == 'server':
        chat.chat_template = 'custom'
    elif override == 'template':
        chat.renderer.tokenizer.chat_template = '{% if thinking %}' + TEMPLATE
    elif override == 'parser':
        chat.parser_cls = None
    else:
        chat.renderer.tokenizer.chat_template = None
    assert chat._effective_chat_template_kwargs(request) is options


def test_disabled(monkeypatch):
    monkeypatch.setattr(bridge, 'op_disabled', lambda name: name == 'vllm_kimi_parser')
    monkeypatch.setattr(bridge.post_import, 'on_module_loaded', lambda *args: pytest.fail('hook installed'))
    bridge.install()
