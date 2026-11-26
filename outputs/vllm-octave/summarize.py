"""Summarize paired stock llama.cpp and vLLM benchmark JSON from the same prompts."""
import argparse
import json
from pathlib import Path


def quality(direct, holdout, thinking):
    def code_score(rows):
        cases = [r['verdict'] for r in rows if r['kind'] == 'code']
        return [sum(v['passed_cases'] for v in cases), sum(v['total_cases'] for v in cases)]
    def exact_json(rows):
        grades = [r['verdict']['passed'] for r in rows if r['kind'] == 'json']
        return [sum(grades), len(grades)]
    return dict(primary_code=code_score(direct), heldout_code=code_score(holdout),
                direct_json=exact_json(direct), thinking_json=exact_json(thinking),
                handoff=[r['verdict']['passed'] for r in direct if r['kind'] == 'prose'])


def generation(rows):
    # Each input row has delivered tokens, decode seconds, accepted tokens and draft tokens.
    count = sum(n - 1 for n, _, _, _ in rows)
    seconds = sum(s for _, s, _, _ in rows)
    return dict(runs=len(rows), tokens_after_first=count, decode_seconds=seconds,
                pooled_tok_s=count/seconds, accepted=sum(a for _, _, a, _ in rows),
                proposed=sum(p for _, _, _, p in rows))


def stock_stats(direct, holdout, thinking):
    def timings(row):
        t = row['timings']
        return t['predicted_n'], t['predicted_ms']/1000, t['draft_n_accepted'], t['draft_n']
    prefix = direct['prefix']
    assert prefix['cache_n'] == 0
    copies = direct['copy']['runs']
    return dict(prompt_sha256=direct['prompt_sha256'], input_tokens=prefix['prompt_n'],
                prefill_seconds=prefix['prompt_ms']/1000, prefill_tok_s=prefix['prompt_per_second'],
                code=generation([timings(r) for r in direct['tasks'] if r['kind'] == 'code']),
                copy=generation([timings(r) for r in copies]),
                exact_copies=sum(r['exact_source_prefix'] and r['timings']['predicted_n'] == 512 for r in copies),
                quality=quality(direct['tasks'], holdout['tasks'], thinking['tasks'] if thinking else []))


def vllm_stats(report):
    def timings(row):
        m = row['metrics']
        return (row['usage']['completion_tokens'], m['request_decode_time_seconds_sum'],
                m.get('spec_decode_num_accepted_tokens_total', 0), m['spec_decode_num_draft_tokens_total'])
    rows = report['requests']
    cold, = [r for r in rows if r['group'] == 'cold']
    size = cold['usage']['prompt_tokens']
    assert size == report['target_input_tokens'] and cold['metrics'].get('prefix_cache_hits_total', 0) == 0
    seconds = cold['metrics']['request_prefill_time_seconds_sum']
    direct, holdout, thinking, copies = ([r for r in rows if r['group'] == key]
                                         for key in ('direct','holdout','thinking','copy'))
    return dict(prompt_sha256=report['prompt_sha256'], input_tokens=size,
                prefill_seconds=seconds, prefill_tok_s=size/seconds,
                code=generation([timings(r) for r in direct if r['kind'] == 'code']),
                copy=generation([timings(r) for r in copies]), exact_copies=sum(r['exact_512_token_copy'] for r in copies),
                quality=quality(direct, holdout, thinking))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stock', type=Path, required=True)
    parser.add_argument('--vllm64', type=Path, required=True)
    parser.add_argument('--vllm128', type=Path, required=True)
    args = parser.parse_args()
    summary = {}
    for window, candidate in [(64, args.vllm64), (128, args.vllm128)]:
        controls = []
        for phase in ('direct','holdout','thinking'):
            file = args.stock/f'{window}-{phase}.json'
            controls.append(json.loads(file.read_text()) if file.exists() else None)
        control = stock_stats(*controls)
        experiment = vllm_stats(json.loads(candidate.read_text()))
        assert (control['prompt_sha256'], control['input_tokens']) == (experiment['prompt_sha256'], experiment['input_tokens'])
        summary[window] = {'fast-128':control, 'vllm':experiment}
    print(json.dumps(summary, indent=2))
