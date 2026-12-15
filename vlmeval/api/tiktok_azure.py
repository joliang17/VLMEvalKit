import os
import uuid
from pathlib import Path

import numpy as np

from vlmeval.smp import encode_image_to_base64, get_logger
from .base import BaseAPI

logger = get_logger(__name__)

DEFAULT_MODEL = 'gpt-5.4-mini-2026-03-17'
DEFAULT_API_VERSION = '2024-02-01'
DEFAULT_ENDPOINT = 'https://aidp-i18ntt-sg.byteintl.net/api/modelhub/online/v2/crawl'
DEFAULT_KEY_CONF = str((Path(__file__).resolve().parents[2].parent / 'config' / 'key.conf').resolve())


def load_key_conf(path=None):
    """Load KEY=VALUE lines into the environment without overriding existing values."""
    path = path or os.environ.get('KEY_CONF') or DEFAULT_KEY_CONF
    conf_path = Path(path)
    if not conf_path.exists():
        return

    for raw_line in conf_path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class TikTokAzureOpenAIJudge(BaseAPI):
    """AzureOpenAI-backed judge for TikTok ModelHub endpoints."""

    is_api: bool = True

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        retry: int = 5,
        wait: int = 5,
        key: str = None,
        verbose: bool = False,
        system_prompt: str = None,
        temperature: float = None,
        timeout: int = 300,
        azure_endpoint: str = None,
        api_version: str = None,
        max_tokens: int = 2048,
        logid: str = None,
        key_conf: str = None,
        stream: bool = False,
        **kwargs,
    ):
        load_key_conf(key_conf)

        self.model = model or DEFAULT_MODEL
        self.key = key or os.environ.get('AZURE_GPT_API_KEY')
        self.azure_endpoint = (
            azure_endpoint
            or os.environ.get('TIKTOK_JUDGE_ENDPOINT')
            or os.environ.get('AZURE_GPT_ENDPOINT')
            or DEFAULT_ENDPOINT
        )
        self.api_version = api_version or os.environ.get('AZURE_GPT_API_VERSION') or DEFAULT_API_VERSION
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.stream = stream
        self.logid = logid or os.environ.get('TIKTOK_JUDGE_LOGID') or f'vlmeval-{uuid.uuid4().hex}'
        self.fail_msg = 'Failed to obtain answer via API. '

        assert self.key, (
            'Please set AZURE_GPT_API_KEY or provide key=. '
            f'Tried loading KEY_CONF={key_conf or os.environ.get("KEY_CONF") or DEFAULT_KEY_CONF}.'
        )

        super().__init__(
            retry=retry,
            wait=wait,
            system_prompt=system_prompt,
            verbose=verbose,
            fail_msg=self.fail_msg,
            **kwargs,
        )
        logger.info(
            f'Using TikTok Azure judge endpoint: {self.azure_endpoint}; '
            f'model: {self.model}; api_version: {self.api_version}'
        )

    def _prepare_content(self, inputs):
        assert np.all([isinstance(x, dict) for x in inputs])
        has_media = any(x['type'] == 'image' for x in inputs)
        if not has_media:
            text = '\n'.join(x['value'] for x in inputs if x['type'] == 'text')
            return [dict(type='text', text=text)]

        content = []
        for item in inputs:
            if item['type'] == 'text' and item['value']:
                content.append(dict(type='text', text=item['value']))
            elif item['type'] == 'image':
                from PIL import Image
                img = Image.open(item['value'])
                b64 = encode_image_to_base64(img)
                content.append(dict(
                    type='image_url',
                    image_url=dict(url=f'data:image/jpeg;base64,{b64}'),
                ))
        return content

    def _prepare_messages(self, inputs):
        messages = []
        if self.system_prompt is not None:
            messages.append(dict(role='system', content=self.system_prompt))

        assert isinstance(inputs, list) and isinstance(inputs[0], dict)
        if 'role' in inputs[0]:
            for item in inputs:
                messages.append(dict(
                    role=item['role'],
                    content=self._prepare_content(item['content']),
                ))
        else:
            messages.append(dict(role='user', content=self._prepare_content(inputs)))
        return messages

    def generate_inner(self, inputs, **kwargs):
        try:
            from openai import AzureOpenAI
        except ImportError as err:
            raise ImportError('openai is required for TikTokAzureOpenAIJudge') from err

        max_tokens = kwargs.pop('max_tokens', self.max_tokens)
        temperature = kwargs.pop('temperature', self.temperature)
        stream = kwargs.pop('stream', self.stream)
        messages = self._prepare_messages(inputs)

        try:
            client = AzureOpenAI(
                api_key=self.key,
                api_version=self.api_version,
                azure_endpoint=self.azure_endpoint,
                default_headers={'X-TT-LOGID': kwargs.pop('logid', self.logid)},
                timeout=self.timeout,
            )
            payload = dict(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                stream=stream,
                **kwargs,
            )
            if temperature is not None:
                payload['temperature'] = temperature

            response = client.chat.completions.create(**payload)
            if stream:
                answer = ''.join(
                    (chunk.choices[0].delta.content or '')
                    for chunk in response
                    if getattr(chunk, 'choices', None)
                ).strip()
            else:
                answer = response.choices[0].message.content.strip()
            return 0, answer, response
        except Exception as err:
            status_code = getattr(err, 'status_code', -1)
            return status_code, self.fail_msg, f'{type(err).__name__}: {err}'
