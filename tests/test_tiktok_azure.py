import importlib.util
import logging
import sys
import types
from unittest import mock


def _stub_vlmeval(monkeypatch):
    vlmeval = types.ModuleType('vlmeval')
    vlmeval.__path__ = []
    monkeypatch.setitem(sys.modules, 'vlmeval', vlmeval)

    api = types.ModuleType('vlmeval.api')
    api.__path__ = ['vlmeval/api']
    monkeypatch.setitem(sys.modules, 'vlmeval.api', api)
    vlmeval.api = api

    smp = types.ModuleType('vlmeval.smp')
    smp.get_logger = lambda name: logging.getLogger(name)
    smp.parse_file = lambda x: (None, x)
    smp.concat_images_vlmeval = lambda *args, **kwargs: None
    smp.encode_image_to_base64 = mock.MagicMock(return_value='c3R1Yg==')
    monkeypatch.setitem(sys.modules, 'vlmeval.smp', smp)
    vlmeval.smp = smp

    base_spec = importlib.util.spec_from_file_location(
        'vlmeval.api.base',
        'vlmeval/api/base.py',
    )
    base_mod = importlib.util.module_from_spec(base_spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.api.base', base_mod)
    base_spec.loader.exec_module(base_mod)


def _load_module(monkeypatch):
    _stub_vlmeval(monkeypatch)
    spec = importlib.util.spec_from_file_location(
        'vlmeval.api.tiktok_azure',
        'vlmeval/api/tiktok_azure.py',
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'vlmeval.api.tiktok_azure', mod)
    spec.loader.exec_module(mod)
    return mod


class _Choice:
    def __init__(self, content):
        self.message = types.SimpleNamespace(content=content)


class _Response:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class _FakeCompletions:
    calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _Response('2')


class _FakeAzureOpenAI:
    init_calls = []
    completions = _FakeCompletions()

    def __init__(self, **kwargs):
        self.init_calls.append(kwargs)
        self.chat = types.SimpleNamespace(
            completions=self.completions,
        )


def test_generate_inner_uses_defaults_and_key_conf(monkeypatch, tmp_path):
    mod = _load_module(monkeypatch)
    key_conf = tmp_path / 'key.conf'
    key_conf.write_text('AZURE_GPT_API_KEY="test-key"\n', encoding='utf-8')

    fake_openai = types.ModuleType('openai')
    fake_openai.AzureOpenAI = _FakeAzureOpenAI
    _FakeAzureOpenAI.init_calls = []
    _FakeCompletions.calls = []
    monkeypatch.setitem(sys.modules, 'openai', fake_openai)

    judge = mod.TikTokAzureOpenAIJudge(key_conf=str(key_conf), retry=1)
    ret_code, answer, _ = judge.generate_inner([{'type': 'text', 'value': '1+1?'}])

    assert ret_code == 0
    assert answer == '2'
    assert _FakeAzureOpenAI.init_calls[0]['api_key'] == 'test-key'
    assert _FakeAzureOpenAI.init_calls[0]['api_version'] == '2024-02-01'
    assert _FakeAzureOpenAI.init_calls[0]['azure_endpoint'] == mod.DEFAULT_ENDPOINT
    assert _FakeCompletions.calls[0]['model'] == 'gpt-5.4-mini-2026-03-17'
    assert _FakeCompletions.calls[0]['messages'][0]['content'][0]['text'] == '1+1?'


def test_env_endpoint_and_logid_override(monkeypatch, tmp_path):
    mod = _load_module(monkeypatch)
    monkeypatch.setenv('AZURE_GPT_API_KEY', 'env-key')
    monkeypatch.setenv('TIKTOK_JUDGE_ENDPOINT', 'https://example.test/endpoint')
    monkeypatch.setenv('TIKTOK_JUDGE_LOGID', 'log-123')

    fake_openai = types.ModuleType('openai')
    fake_openai.AzureOpenAI = _FakeAzureOpenAI
    _FakeAzureOpenAI.init_calls = []
    _FakeCompletions.calls = []
    monkeypatch.setitem(sys.modules, 'openai', fake_openai)

    judge = mod.TikTokAzureOpenAIJudge(retry=1)
    judge.generate_inner([{'type': 'text', 'value': 'hello'}], max_tokens=10)

    assert _FakeAzureOpenAI.init_calls[0]['azure_endpoint'] == 'https://example.test/endpoint'
    assert _FakeAzureOpenAI.init_calls[0]['default_headers'] == {'X-TT-LOGID': 'log-123'}
    assert _FakeCompletions.calls[0]['max_tokens'] == 10
