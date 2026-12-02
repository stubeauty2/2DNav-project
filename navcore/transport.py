"""Native DashScope SSE and compatible chat transport; never logs headers."""
import base64
import hashlib
import io
import json
import time
import uuid
from pathlib import Path

import requests
from jsonschema import ValidationError
from PIL import Image

from .io import digest, save_json

DEFAULT_MODEL = 'qwen3.7-flash'
DEFAULT_URL = 'https://maas.qianwenaiapi.com/api/v1/services/aigc/multimodal-generation/generation'


def native_messages(messages):
    converted = []
    for message in messages:
        content = message['content']
        if isinstance(content, str):
            parts = [{'text': content}]
        else:
            parts = []
            for item in content:
                if item['type'] == 'text':
                    parts.append({'text': item['text']})
                elif item['type'] == 'image_url':
                    parts.append({'image': item['image_url']['url']})
        converted.append({'role': message['role'], 'content': parts})
    return converted


def extract_text(body):
    choices = body.get('output', body).get('choices', [])
    if not choices:
        return ''
    content = choices[0].get('message', {}).get('content', '')
    if isinstance(content, str):
        return content
    # Native thinking fields are deliberately not persisted as output evidence.
    return ''.join(part.get('text', '') for part in content)


def consume_native(lines, deadline=None):
    texts, usage = [], None
    for line in lines:
        if deadline is not None and time.monotonic() >= deadline:
            raise requests.Timeout('Native SSE exceeded total response deadline')
        if not line or not line.startswith('data:'):
            continue
        value = line[5:].strip()
        if not value or value == '[DONE]':
            continue
        body = json.loads(value)
        if body.get('code') and not body.get('output'):
            raise ValueError('Native API error code: '+str(body['code']))
        texts.append(extract_text(body))
        if body.get('usage'):
            usage = body['usage']
    return ''.join(texts), usage


def call_model(url, model, key, messages, timeout, protocol='auto', enable_thinking=True,
               thinking_budget=50, max_tokens=4096, temperature=None, response_format=None,
               connect_timeout=20, seed=None, top_k=None, observe_post=None):
    deadline = time.monotonic() + timeout
    native = protocol == 'native' or (protocol == 'auto' and '/multimodal-generation/' in url)
    headers = {'Authorization': 'Bearer '+key, 'Content-Type': 'application/json'}
    if native:
        headers['X-DashScope-SSE'] = 'enable'
        parameters = {'enable_thinking': enable_thinking, 'incremental_output': True,
                      'max_tokens': max_tokens}
        if enable_thinking:
            parameters['thinking_budget'] = thinking_budget
        if temperature is not None:
            parameters['temperature'] = temperature
        if response_format is not None:
            parameters['response_format'] = response_format
        payload = {'model': model, 'input': {'messages': native_messages(messages)},
                   'parameters': parameters}
    else:
        payload = {'model': model, 'messages': messages, 'temperature': 0,
                   'max_tokens': max_tokens, 'stream': False, 'enable_thinking': enable_thinking}
        if enable_thinking:
            payload['thinking_budget'] = thinking_budget
        if response_format is not None:
            payload['response_format'] = response_format
    sampling = payload['parameters'] if native else payload
    if seed is not None:
        sampling['seed'] = seed
    if top_k is not None:
        sampling['top_k'] = top_k
    with requests.post(url, headers=headers, json=payload, timeout=(connect_timeout,timeout), stream=native) as response:
        if observe_post is not None:
            observe_post(response.request.body, response.status_code)
        if response.status_code != 200:
            return {'status': response.status_code, 'text': None, 'usage': None}
        if native and 'event-stream' in response.headers.get('Content-Type',''):
            response.encoding = 'utf-8'
            # Small chunks let heartbeat-only streams reach the deadline check.
            text, usage = consume_native(response.iter_lines(chunk_size=1, decode_unicode=True), deadline)
        else:
            body = response.json()
            if body.get('code') and not body.get('output'):
                raise ValueError('Native API error code: '+str(body['code']))
            text, usage = extract_text(body), body.get('usage')
        if not text.strip():
            raise ValueError('Model returned no final answer text')
        return {'status': response.status_code, 'text': text, 'usage': usage}


MODEL = 'qwen3.7-flash'
SEED = 1234


class InitializationFailure(ValueError):
    """The allowed online format repairs did not produce a valid plan."""


def jpeg_messages(messages):
    packed = []
    for message in messages:
        if not isinstance(message['content'], list):
            packed.append(message)
            continue
        parts = []
        for part in message['content']:
            if part['type'] == 'image_url':
                encoded = part['image_url']['url'].split(',', 1)[1]
                with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                    buf = io.BytesIO()
                    image.convert('RGB').save(buf, format='JPEG', quality=90, subsampling=0)
                url = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
                part = dict(type='image_url', image_url=dict(url=url))
            parts.append(part)
        packed.append(dict(message, content=parts))
    return packed


class LiveCalls:
    def __init__(self, folder, key):
        self.folder = Path(folder)
        self.key = key
        self.phase = 'initialization'
        self.index = 0

    def request(self, url, model, key, messages, **settings):
        if url != DEFAULT_URL or model != MODEL or key != self.key:
            raise ValueError('Unexpected endpoint, model or credential for a baseline request')
        if self.phase == 'navigation':
            messages = jpeg_messages(messages)
        settings.update(enable_thinking=False, temperature=0, seed=SEED, top_k=1)
        settings.setdefault('connect_timeout', 30)
        transient = {429, 500, 502, 503, 504}
        for attempt in range(5):
            call = dict(id=uuid.uuid4().hex, phase=self.phase, index=self.index, attempt=attempt+1, model=model)

            def observe(body, status):
                body = body if isinstance(body, bytes) else body.encode('utf8')
                payload = json.loads(body)
                parameters = payload['parameters']
                if (payload['model'], parameters.get('temperature'), parameters.get('top_k'),
                        parameters.get('seed'), parameters.get('enable_thinking')) != (MODEL, 0, 1, SEED, False):
                    raise ValueError('Model generation settings differ from the baseline protocol')
                call.update(seed=SEED, top_k=1, temperature=0, request_sha256=hashlib.sha256(body).hexdigest(), http=status)

            try:
                reply = call_model(url, model, key, messages, observe_post=observe, **settings)
            except (requests.RequestException, TimeoutError) as exc:
                call['transport_error'] = type(exc).__name__
                reply = None
            if reply and reply['status'] == 200:
                call.update(response_sha256=digest(reply), text_sha256=hashlib.sha256(reply['text'].encode('utf8')).hexdigest())
            with (self.folder/'wire.jsonl').open('a', encoding='utf8') as journal:
                journal.write(json.dumps(call)+'\n')
            if 'response_sha256' in call:
                self.index += 1
                return reply
            if reply and reply['status'] not in transient:
                raise RuntimeError(f"Online inference returned HTTP {reply['status']}")
            if attempt < 4:
                time.sleep(2**attempt)
        raise RuntimeError('Online transport exhausted its retry allowance')

    def initialize(self, stage, messages, parse, json_output, recover=None):
        original = messages
        for repair in range(5):
            response = self.request(DEFAULT_URL, MODEL, self.key, messages, timeout=120, max_tokens=2048,
                                    response_format={'type':'json_object'} if json_output else None)
            save_json(self.folder/'initialization'/f'{stage}-{repair}.json', response)
            text = response['text']
            try:
                return parse(text)
            except (ValueError, KeyError, TypeError, ValidationError) as exc:
                if repair >= 2 and recover:
                    try:
                        return recover(text)
                    except (ValueError, KeyError, TypeError, ValidationError):
                        pass
                if repair == 4:
                    raise InitializationFailure(stage) from exc
                feedback = 'Correct the format using the original instruction. ' + str(exc).split('\n')[0][:350]
                if repair and not json_output:
                    feedback += (' Return two separate blocks in this exact order: <plan>{"stages":[],'
                                 '"assumptions":[]}</plan> then <answer> with direction, final_target and auxiliary '
                                 'followed by </answer>. Fill in only the stages supported by the instruction.')
                previous = original if repair >= 2 else messages
                messages = [*previous, dict(role='assistant', content=text), dict(role='user', content=feedback)]

