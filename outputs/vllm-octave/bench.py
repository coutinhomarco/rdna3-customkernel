"""Benchmark a fresh vLLM process using the fast-128 prompts and quality graders."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'outputs/vulkan-fast-128/bench'), str(ROOT / 'outputs/draft-width')]
from fixture import snapshot, tasks
from generation import copy_fixture
from holdout import tasks as holdout_tasks
from score import grade

WINDOWS = {64: (63200, 658, 310), 128: (128000, 1324, 453)}


class Client:
    def __init__(self, base):
        self.base = base.rstrip('/')

    def read(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = Request(self.base + path, data, {'Content-Type': 'application/json'})
        with urlopen(req, timeout=7200) as response:
            return response.read()

    def metrics(self):
        counters = {}
        for line in self.read('/metrics').decode().splitlines():
            if not line.startswith('vllm:'):
                continue
            key = line.split('{')[0].split(' ')[0].removeprefix('vllm:')
            if key.endswith(('_sum', '_count', '_total')) and '_per_pos' not in key:
                counters[key] = counters.get(key, 0) + float(line.rsplit(' ', 1)[1])
        return counters

    def request(self, messages, limit, thinking):
        before = self.metrics()
        start = time.monotonic()
        data = json.loads(self.read('/v1/chat/completions', {
            'model': 'fast128', 'messages': messages, 'temperature': 0, 'seed': 42,
            'max_tokens': limit, 'chat_template_kwargs': {'enable_thinking': thinking},
        }))
        wall = time.monotonic() - start
        for _ in range(40):
            after = self.metrics()
            if after.get('request_decode_time_seconds_count', 0) > before.get('request_decode_time_seconds_count', 0):
                break
            time.sleep(0.15)
        else:
            raise RuntimeError('No completed-request timing in vLLM metrics')
        delta = {key: value - before.get(key, 0) for key, value in after.items()
                 if value != before.get(key, 0)}
        return data, delta, wall


def benchmark(window, path, client):
    expected, rows, pad = WINDOWS[window]
    text = snapshot(rows, pad)
    prefix = [{'role':'user', 'content':text}]
    history = prefix + [{'role':'assistant', 'content':'READY'}]
    entries = []
    report = {'window':window*1024, 'target_input_tokens':expected,
              'prompt_sha256':hashlib.sha256(text.encode()).hexdigest(), 'requests':entries}

    def save():
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(path)

    def ask(messages, limit, group, name, thinking=False):
        reply, delta, wall = client.request(messages, limit, thinking)
        choice = reply['choices'][0]
        row = {'group':group, 'name':name, 'answer':choice['message'].get('content') or '',
               'finish':choice['finish_reason'], 'usage':reply['usage'], 'metrics':delta, 'wall_s':wall}
        entries.append(row)
        save()
        return row

    fresh = ask(prefix, 8, 'cold', 'prefix')
    if fresh['usage']['prompt_tokens'] != expected or fresh['metrics'].get('prefix_cache_hits_total', 0):
        raise ValueError('Unexpected input token count or prefix cache hit on the cold request')
    source, question = copy_fixture()
    for repeat in range(3):
        row = ask(history + [{'role':'user', 'content':question}], 512, 'copy', str(repeat))
        row['exact_512_token_copy'] = (bool(row['answer']) and row['usage']['completion_tokens'] == 512
                                       and source.startswith(row['answer']))
        save()
    suites = [('direct', tasks()), ('holdout', holdout_tasks()),
              ('thinking', [t for t in tasks() if t['kind'] == 'json'])]
    for group, suite in suites:
        for task in sorted(suite, key=lambda t: t['kind'] != 'code'):
            thinking = group == 'thinking'
            row = ask(history + [{'role':'user', 'content':task['prompt']}], 2048 if thinking else 1600,
                      group, task['name'], thinking)
            row['kind'] = task['kind']
            row['verdict'] = grade(row, task)
            save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('window', type=int, choices=WINDOWS)
    parser.add_argument('output', type=Path)
    parser.add_argument('--url', default='http://127.0.0.1:18760')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    benchmark(args.window, args.output, Client(args.url))
