"""Additional code tasks held out during draft-width selection."""
from fixture import charge, delay, plans, reader

def tasks():
    def next_reader_change(minute):
        current = reader(minute)
        return next(t for t in range(1,1441) if reader(minute+t) != current)

    def ledger_total(entries):
        return sum(charge(route,units,retries) for route,units,retries in entries if route in plans)

    def retry_elapsed(route,attempt):
        if route not in plans or not 0 <= attempt <= plans[route][5]:
            return -1
        return sum(delay(route,prior) for prior in range(attempt+1))

    def telemetry(samples,lag):
        def backlog(i):
            if samples < i % 7 + 1:
                return 0
            return max(0,samples*(i%37+2)-lag-((i*809+29)%17011))
        return [backlog(i) for i in (9,317,541)]

    entries=[['cedar',u,r] for u,r in [(3,2),(5,0),(6,1),(20,4),(31,3)]]+[['quartz',u,r] for u,r in [(2,0),(5,1),(33,4),(18,5),(-3,-1)]]+[['juniper',300,0]]
    suites=[
       (next_reader_change,'next_reader_change(minute)', 'Return the smallest strictly positive number of minutes until the release-43 production reader changes. The input may be any signed integer.', [(m+t,) for m in (-1440,0,60,150,1380,1440,2880) for t in (-2,-1,0,1,2)]),
       (ledger_total,'ledger_total(entries)','Each entry is [route, units, retries]. Return the integer sum of the production release-43 charges. Unknown routes contribute zero. Apply the cap per entry.',[(entries[i:j],) for i in range(len(entries)+1) for j in range(i,len(entries)+1)]),
       (retry_elapsed,'retry_elapsed(route, attempt)','Return the cumulative delay through the specified attempt, inclusive, using release-43 retry rules and summing individually capped delays. Return -1 for an unknown route or an out-of-range attempt.',[(route,a) for route in ('cedar','quartz','juniper') for a in range(-2,10)]),
       (telemetry,'telemetry(samples, lag)','Read telemetry series 0009, 0317 and 0541 from the source tree. Return a list of the three backlog values in that order. Inline the needed constants and formulas so the function is self-contained.',[(s,l) for s in (-1,0,1,5,20,200,800,1400) for l in (-17000,-2,0,521,22000)])]
    return [dict(name=fn.__name__,kind='code',fn=fn.__name__,prompt=f"Implement {signature} as a self-contained Python function. {text} Return only Python code.",cases=[(list(a),fn(*a)) for a in cases]) for fn,signature,text,cases in suites]
