"""Deterministic long-context fixture and predeclared behavioral checks."""

import json
import random

SECTIONS = [
    """# file: deploy/manifest.prod
release = 43
For production, read the active manifest, then the rate and retry tables, then apply the release-43 overrides. Archive entries never apply.
route cedar: rate D9, retry R2, pager tide
route quartz: rate M4, retry R7, pager kiln
# file: tickets/IR-63-open
Incident IR-63 affected the settler worker. A replay generated duplicate ledger entries. Detection was at 02:16 UTC.
""",
    """# file: handbook/billing
For a known route, charge zero for negative retries or retries above its inclusive limit. Subtract free units from units. If the difference is zero or negative, charge zero. Otherwise round the difference UP to a whole number of steps. The charge is setup plus the number of steps times price, capped at the plan cap. All inputs and outputs are integers.
# file: archive/release42
Historical record only. D9 price 4, R7 limit 1. Pager for kiln was May. The settler mitigation used an in-memory cache; this mitigation was temporary.
# file: readers/boundaries
Minutes are UTC minutes since midnight, normalized modulo 1440. Each reader window includes its start and excludes its end. If no window applies, return gray.
""",
    """# file: tables/pricing
D9: free=5, step=4, price=7, setup=3, cap=41
M4: free=2, step=3, price=5, setup=2, cap=30
# file: tables/retries
R2: limit=3, base=5, delay_cap=18
R7: limit=2, base=9, delay_cap=31
For an attempt numbered from zero, return min(delay_cap, base * 2**attempt) if the attempt is within the inclusive limit. Otherwise return -1, including for negative attempts.
# file: readers/windows
reader teal opens at minute 1380, duration 120. Reader amber opens at minute 60, duration 90.
""",
    """# file: pager/rotation
The night rotation starts at minute 1350 and ends at minute 375 the next day. The start is inclusive and the end exclusive. Normalize minutes modulo 1440.
tide daytime=Ora nighttime=Teo
kiln daytime=Ivo nighttime=Uma
# file: tickets/IR-63-analysis
Replay messages lost their request_tag at the durable write boundary. Duplicates were accepted because the retry path skipped the persisted tag check. The release captain is Lia.
""",
    """# file: deploy/release43.overrides
Override only the named fields. Active changes: D9.price=9, M4.cap=24, R7.limit=4.
# file: tickets/IR-63-close
The permanent fix makes retries check the persisted request_tag before posting. Closure was at 03:04 UTC. No estimate of financial impact was recorded.
# file: registry/names
Registered production routes are cedar and quartz. Unknown routes are absent. Neither a staging entry nor an archive is evidence of production configuration.
""",
]


def snapshot(count, padding=0):
    parts = [
        "Read this source tree. I will ask about production release 43.\n# padding"
        + " x" * padding
        + "\n"
    ]
    positions = {0: 0, count // 4: 1, count // 2: 2, 3 * count // 4: 3, count - 1: 4}
    for i in range(count):
        if i in positions:
            parts.append(SECTIONS[positions[i]])
        parts.append(
            f'\n# file: metrics/series_{i:04d}.py\nBUCKET_{i} = {(i * 809 + 29) % 17011}\ndef backlog_{i}(samples: int, lag: int) -> int:\n    """Estimate the queue count for telemetry series {i}."""\n    if samples < {i % 7 + 1}:\n        return 0\n    return max(0, samples * {i % 37 + 2} - lag - BUCKET_{i})\n'
        )
    parts.append("\nEnd of the source tree. Reply with exactly READY.")
    return "".join(parts)


# Expected values never enter the model prompt.
plans = {"cedar": (5, 4, 9, 3, 41, 3, 5, 18), "quartz": (2, 3, 5, 2, 24, 4, 9, 31)}


def charge(route, units, retries):
    free, step, price, setup, cap, limit, _, _ = plans[route]
    if retries < 0 or retries > limit or units <= free:
        return 0
    return min(cap, setup + ((units - free + step - 1) // step) * price)


def delay(route, attempt):
    *_, limit, base, cap = plans[route]
    return min(cap, base * (2**attempt)) if 0 <= attempt <= limit else -1


def reader(minute):
    m = minute % 1440
    if m >= 1380 or m < 60:
        return "teal"
    return "amber" if m < 150 else "gray"


def pager(route, minute):
    night = minute % 1440 >= 1350 or minute % 1440 < 375
    return {"cedar": ["Ora", "Teo"], "quartz": ["Ivo", "Uma"]}[route][night]


def tasks():
    rows = []

    def exact(name, question, answer):
        rows.append(
            dict(
                name=name,
                kind="json",
                prompt=question + " Return only the JSON value.",
                expected=answer,
            )
        )

    exact(
        "effective configuration",
        "In production, list [cedar unit price, quartz cap, quartz retry limit, cedar retry limit].",
        [9, 24, 4, 3],
    )
    q = [
        ["cedar", 5, 0],
        ["cedar", 10, 3],
        ["cedar", 29, 3],
        ["quartz", 18, 4],
        ["quartz", 7, 5],
    ]
    exact(
        "cross-file invoices",
        "In the order shown, give the integer charges for [route, units, retries] "
        + json.dumps(q)
        + ".",
        [charge(*x) for x in q],
    )
    q = [
        ["quartz", -1],
        ["quartz", 0],
        ["quartz", 3],
        ["quartz", 4],
        ["quartz", 5],
        ["cedar", 2],
        ["cedar", 3],
    ]
    exact(
        "retry boundary reasoning",
        "Give the integer delay for each [route, attempt] " + json.dumps(q) + ".",
        [delay(*x) for x in q],
    )
    minutes = [-1, 59, 60, 149, 150, 1379, 1380, 1500]
    exact(
        "midnight handoffs",
        "Give the active reader for each minute " + json.dumps(minutes) + ".",
        [reader(m) for m in minutes],
    )
    q = [
        ["cedar", 374],
        ["cedar", 375],
        ["quartz", 1349],
        ["quartz", 1350],
        ["quartz", -15],
    ]
    exact(
        "pager lookup",
        "Give the pager name at each [production route, minute] " + json.dumps(q) + ".",
        [pager(*x) for x in q],
    )
    exact(
        "missing information",
        "What was the documented financial impact in cents for IR-63? Use null if unknown.",
        None,
    )
    exact(
        "archive conflict",
        "Return [archived D9 unit price, current D9 unit price, actual production release, release captain] in this order.",
        [4, 9, 43, "Lia"],
    )
    exact(
        "incident timeline",
        "How many minutes elapsed between IR-63 detection and closure? Return the integer.",
        48,
    )
    prompt = "Write a short handoff to the next on-call engineer about IR-63. Mention the worker, customer-visible symptom, cause, permanent fix, and whether a dollar impact was established. Keep it under 75 words."
    rows.append(dict(name="incident handoff", kind="prose", prompt=prompt))
    rng = random.Random(22673)
    for name, signature, fn, args in [
        (
            "billing implementation",
            "charge(route, units, retries)",
            charge,
            [
                (r, u, t)
                for r in plans
                for u in [-10, 0, 2, 3, 5, 6, 8, 9, 10, 14, 20, 22, 100]
                for t in [-1, 0, 3, 4, 5]
            ]
            + [
                (rng.choice(list(plans)), rng.randint(-10, 60), rng.randint(-1, 6))
                for _ in range(24)
            ],
        ),
        (
            "retry implementation",
            "delay(route, attempt)",
            delay,
            [(r, a) for r in plans for a in range(-2, 10)],
        ),
        (
            "reader implementation",
            "reader(minute)",
            reader,
            [
                (m,)
                for m in [
                    -2881,
                    -1441,
                    -1380,
                    -1290,
                    -61,
                    -60,
                    -1,
                    0,
                    59,
                    60,
                    61,
                    149,
                    150,
                    151,
                    1379,
                    1380,
                    1381,
                    1439,
                    1440,
                    1499,
                    1500,
                    1590,
                    2819,
                    2820,
                ]
            ]
            + [(rng.randint(-5000, 5000),) for _ in range(32)],
        ),
        (
            "pager implementation",
            "pager(route, minute)",
            pager,
            [
                (r, m)
                for r in plans
                for m in [
                    -1441,
                    -1066,
                    -1065,
                    -91,
                    -90,
                    -89,
                    0,
                    374,
                    375,
                    376,
                    1349,
                    1350,
                    1351,
                    1440,
                    1815,
                    2790,
                ]
            ]
            + [(rng.choice(list(plans)), rng.randint(-5000, 5000)) for _ in range(24)],
        ),
    ]:
        q = f"Implement {signature} as one self-contained Python function following the release-43 source tree exactly. Known routes only. Embed any needed configuration. Return only Python code."
        rows.append(
            dict(
                name=name,
                kind="code",
                prompt=q,
                fn=fn.__name__,
                cases=[(x, fn(*x)) for x in args],
            )
        )
    return rows
