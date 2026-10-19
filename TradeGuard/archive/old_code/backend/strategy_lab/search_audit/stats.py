"""Pure descriptive statistics; missing observations never become zero."""
from math import isfinite, sqrt
from statistics import mean, median


def known(x):
    return x is not None and isfinite(x)


def ranks(values):
    ordered = sorted(range(len(values)), key=values.__getitem__)
    out = [0.] * len(values)
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and values[ordered[j]] == values[ordered[i]]:
            j += 1
        for k in ordered[i:j]:
            out[k] = (i + 1 + j) / 2
        i = j
    return out


def spearman(pairs):
    pairs = [(x, y) for x, y in pairs if known(x) and known(y)]
    n = len(pairs)
    if n < 2:
        return dict(n=n, rho=None)
    x, y = [ranks(list(v)) for v in zip(*pairs)]
    ax, ay = mean(x), mean(y)
    denominator = sqrt(sum((v-ax)**2 for v in x)*sum((v-ay)**2 for v in y))
    return dict(n=n, rho=sum((a-ax)*(b-ay) for a, b in zip(x, y))/denominator if denominator else None)


def describe(values):
    xs = [v for v in values if known(v)]
    return dict(observations=len(values), valid=len(xs), missing=len(values)-len(xs),
                mean=mean(xs) if xs else None, median=median(xs) if xs else None,
                positive_rate=sum(v > 0 for v in xs)/len(xs) if xs else None)


def search_order(rows, key='search_expectancy'):
    return sorted((r for r in rows if known(r.get(key))), key=lambda r: (-r[key], r['hash']))


def quantiles(rows, key):
    """Fixed terciles per cycle; average ranks keep tied values together."""
    result = {'bottom': [], 'middle': [], 'top': []}
    valid = [r for r in rows if known(r.get(key))]
    if len(valid) < 3:
        return result
    rr = ranks([r[key] for r in valid])
    for r, rank in zip(valid, rr):
        index = min(2, int((rank-1)*3/len(valid)))
        result[('bottom', 'middle', 'top')[index]].append(r)
    return result


def forward_rank(rows, selected):
    valid = [r for r in rows if known(r['forward_expectancy'])]
    target = next(r for r in rows if r['hash'] == selected)
    if not known(target['forward_expectancy']):
        return dict(rank=None, count=len(valid), percentile=None)
    rank = ranks([-r['forward_expectancy'] for r in valid])[valid.index(target)]
    return dict(rank=rank, count=len(valid), percentile=100*(len(valid)-rank)/(len(valid)-1) if len(valid)>1 else None)


def gap(search, forward):
    return forward-search if known(search) and known(forward) else None
