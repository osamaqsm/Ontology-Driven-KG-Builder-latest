"""One structured, multimodal VLM adapter for OpenAI and Gemini.

Provider endpoints are infrastructure settings; models and documents are selected
by the caller. No prompt or input document depends on a particular provider.
"""
from __future__ import annotations

import os
from typing import Type

try:
    from openai import OpenAI
except ImportError:  # Offline tests may mock the SDK; actual runs require it.
    OpenAI = None
from pydantic import BaseModel

GEMINI_OPENAI_COMPATIBLE_ENDPOINT = 'https://generativelanguage.googleapis.com/v1beta/openai/'


class VLM:
    def __init__(self, provider: str, model: str, *, timeout: float = 300.0):
        if provider not in ('openai', 'gemini'):
            raise ValueError('Provider must be openai or gemini')
        if not model.strip():
            raise ValueError('Model ID cannot be empty')
        key_name = 'OPENAI_API_KEY' if provider == 'openai' else 'GEMINI_API_KEY'
        key = os.getenv(key_name, '')
        if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
            raise RuntimeError(f'{key_name} is missing or contains non-printable characters')
        if OpenAI is None:
            raise RuntimeError('Missing dependency openai: pip install -r requirements.txt')
        self.provider = provider
        self.model = model
        options = dict(api_key=key, timeout=timeout, max_retries=2)
        if provider == 'gemini':
            options['base_url'] = GEMINI_OPENAI_COMPATIBLE_ENDPOINT
        self.client = OpenAI(**options)

    def parse(self, *, system: str, content: list[dict], schema: Type[BaseModel], max_tokens: int) -> BaseModel:
        if self.provider == 'openai':
            response = self.client.responses.parse(
                model=self.model, store=False, max_output_tokens=max_tokens,
                input=[{'role': 'system', 'content': system},
                       {'role': 'user', 'content': content}],
                text_format=schema)
            if response.status != 'completed' or response.output_parsed is None:
                raise RuntimeError(f'Incomplete structured OpenAI response: {response.status}')
            return response.output_parsed
        converted = []
        for part in content:
            if part['type'] == 'input_text':
                converted.append({'type': 'text', 'text': part['text']})
            elif part['type'] == 'input_image':
                image = part['image_url']
                if not image.startswith('data:image/'):
                    raise ValueError('Only locally generated data:image URIs are allowed')
                converted.append({'type': 'image_url', 'image_url': {'url': image}})
            else:
                raise ValueError(f"Unsupported content part {part['type']!r}")
        completion = self.client.beta.chat.completions.parse(
            model=self.model,
            messages=[{'role': 'system', 'content': system},
                      {'role': 'user', 'content': converted}],
            response_format=schema, max_tokens=max_tokens)
        if not completion.choices or completion.choices[0].finish_reason in ('length', 'content_filter'):
            raise RuntimeError('Incomplete/filtered Gemini response')
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raise RuntimeError('Gemini response could not be parsed')
        return parsed if isinstance(parsed, schema) else schema.model_validate(parsed)
