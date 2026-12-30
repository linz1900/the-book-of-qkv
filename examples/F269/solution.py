from datetime import date
from statistics import mean


def report(records, cutoff="2025-01-01"):
    boundary = date.fromisoformat(cutoff)
    groups = {
        (period, source): []
        for period in ("old", "new")
        for source in ("web", "manual")
    }
    for stamp, domain, correct in records:
        period = "old" if date.fromisoformat(stamp) < boundary else "new"
        if (period, domain) not in groups or correct not in (0, 1):
            raise ValueError("bad record")
        groups[period, domain].append(correct)
    stats = {k: (len(v), mean(v) if v else None) for k, v in groups.items()}
    rates = [rate for count, rate in stats.values() if count]
    if not rates:
        raise ValueError("no observations")
    worst = [k for k, (n, rate) in stats.items() if n and rate == min(rates)]
    pooled = mean(x for v in groups.values() for x in v)
    return stats, worst, pooled, mean(rates)
