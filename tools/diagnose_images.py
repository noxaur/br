# SPDX-License-Identifier: MIT
"""A fixed, signed spatial witness in linear RGB. Coordinates start at bottom left."""
import math
from statistics import mean

from corpus_images import read, compare


def regions(shape, requested):
    w, h = shape
    if requested:
        x, y, a, b = requested
        if min(x, y) < 0 or min(a, b) < 1 or x+a > w or y+b > h:
            raise ValueError("region outside frame")
        yield requested
        return
    # Discover on two streams only. Never search again on validation images.
    for i in range(4):
        for j in range(4):
            x, y = i*w//4, j*h//4
            yield [x, y, (i+1)*w//4-x, (j+1)*h//4-y]


def pixels(pair, width, box, channel):
    x, y, a, b = box
    indices = [3*(v*width+u)+channel for v in range(y, y+b) for u in range(x, x+a)]
    return [[image[i] for i in indices] for image in pair]


def norm(xs):
    return math.sqrt(sum(x*x for x in xs))


def cosine(xs, ys):
    return sum(x*y for x, y in zip(xs, ys)) / max(1e-30, norm(xs)*norm(ys))


def evaluate(folder, count, requested, target=None, suffix=""):
    pairs, scores = [], []
    for i in range(count):
        a, b = [folder / f"{i}-{name}{suffix}.pfm" for name in ("cycles", "br")]
        scores.append(compare(a, b, preview=i == 0))
        shape, ref = read(a)
        pairs.append((ref, read(b)[1]))
    w, h = shape
    if any((s["width"], s["height"]) != shape for s in scores):
        raise ValueError("seed changed frame dimensions")
    if target and list(shape) != target["shape"]:
        raise ValueError("changed frame dimensions")
    if suffix:
        # Auxiliary passes measure geometry in their own units. A red beauty
        # discrepancy says nothing about which component of the normal differs.
        axes = "XYZ" if suffix == "-normal" else "Z"
        components = {}
        for k, axis in enumerate(axes):
            samples = [pixels(p, w, target["region"], k) for p in pairs]
            errors = [[y-x for x, y in zip(a, b)] for a, b in samples]
            components[axis] = dict(effects=list(map(mean, errors)),
                                    rmse=[norm(e)/math.sqrt(len(e)) for e in errors])
        return dict(components=components, metrics=scores), dict(shape=list(shape))
    if not target:
        def rank(item):
            box, channel = item
            samples = [pixels(p, w, box, channel) for p in pairs[:2]]
            errors = [[y-x for x, y in zip(a, b)] for a, b in samples]
            effects = list(map(mean, errors))
            floor = max(.02 + .20*mean(abs(x) for a, _ in samples for x in a),
                        .5*abs(mean(effects)))
            strength = min(map(abs, effects))
            eligible = (effects[0]*effects[1] > 0 and strength >= floor
                        and cosine(*errors) >= .55 and abs(effects[0]-effects[1]) <= abs(mean(effects)))
            return eligible, strength
        region, c = max(((r, k) for r in regions(shape, requested) for k in range(3)), key=rank)
    else:
        region = next(regions(shape, target["region"]))
        c = "RGB".index(target["channel"])
        if len(target["pattern"]) != region[2]*region[3] or target["sign"] not in (-1, 1):
            raise ValueError("invalid replay signature")
    selected = [pixels(p, w, region, c) for p in pairs]
    residuals = [[b-a for a, b in zip(*p)] for p in selected]
    effects = list(map(mean, residuals))
    pattern = list(map(mean, zip(*residuals[:2])))
    power = [[norm(image)/math.sqrt(len(image)) for image in pair] for pair in pairs]
    level = mean(abs(x) for a, _ in selected[:2] for x in a)
    sign = target["sign"] if target else (1 if effects[0] > 0 else -1)
    floor = max(.02 + .20*level, target["floor"] if target else .5*abs(mean(effects[:2])))
    template = target["pattern"] if target else pattern
    correlations = [cosine(template, r) for r in residuals]
    reasons = []
    if min(sign*e for e in effects) < floor:
        reasons.append("signed-effect")
    if min(correlations) < .55 or cosine(residuals[0], residuals[1]) < .55:
        reasons.append("spatial-disagreement")
    if max(effects)-min(effects) > abs(mean(effects)):
        reasons.append("seed-spread")
    if any(x <= 1e-6 for p in power for x in p):
        reasons.append("black-frame")
    if target:
        if any(x < .1*y for p in power for x, y in zip(p, target["power"])):
            reasons.append("lost-signal")
        if target["global_failure"] and any(s["within_limit"] or s["rmse"] <= target["limit"] for s in scores):
            reasons.append("lost-global-failure")
    witness = dict(region=region, channel="RGB"[c], shape=list(shape), sign=sign, floor=floor,
                   pattern=pattern, power=power[0], global_failure=all(not s["within_limit"] for s in scores),
                   limit=min(s["limit"] for s in scores))
    return dict(effects=effects, correlations=correlations, rms=power, metrics=scores,
                rejected=reasons, persistent=not reasons), witness


def historical(reference, candidate, witness):
    """Check the newly discovered witness against one archived pair, never as a fresh seed."""
    shape, a = read(reference)
    other, b = read(candidate)
    if other != shape:
        raise ValueError("inconsistent saved frame dimensions")
    if list(shape) != witness["shape"]:
        return dict(status="different-resolution", shape=shape)
    ref, br = pixels((a, b), shape[0], witness["region"], "RGB".index(witness["channel"]))
    pattern = [y-x for x, y in zip(ref, br)]
    score = cosine(pattern, witness["pattern"])
    effect = mean(pattern)
    same = score >= .55 and effect*witness["sign"] >= witness["floor"]
    return dict(status="consistent" if same else "different-signature", effect=effect, correlation=score)
