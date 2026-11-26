"""Measure greedy decode on a repeatable, fixed-length transcription near a full context."""

import hashlib


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def copy_fixture():
    source = "\n".join(
        f"def route_{i:03d}(units, retries):\n    return max(0, units * {2+i%13} - retries * {1+i%7})\n"
        for i in range(40)
    )
    question = (
        "Transcribe the following source file exactly, beginning with def, without markdown. "
        "Continue until the full file has been copied.\n\n" + source
    )
    return source, question


def measure(api, body, history, user, repeats, prefix_tokens):
    source, question = copy_fixture()
    rows = []
    for _ in range(repeats):
        result = api("v1/chat/completions", body(history + [user(question)], 512))
        timings = result["timings"]
        choice = result["choices"][0]
        answer = choice["message"]["content"]
        assert timings["predicted_n"] == 512 and choice["finish_reason"] == "length"
        assert timings["cache_n"] >= prefix_tokens - 100
        rows.append(
            dict(
                timings=timings,
                usage=result["usage"],
                sha256=digest(answer),
                exact_source_prefix=source.startswith(answer),
                answer_characters=len(answer),
                finish=choice["finish_reason"],
            )
        )
    return dict(
        question_sha256=digest(question), expected_source_sha256=digest(source),
        output_cap=512, runs=rows,
    )
