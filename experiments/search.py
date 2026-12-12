"""Search only validation data. Lower branch deficits are better."""

import itertools
import json

from mnist import OUT, torch

torch.set_num_threads(1)


def deficits(rows):
    z = rows[:, :3]
    return z.amax(2, keepdim=True) - z


def score(d, spec):
    a, w, cap = spec
    return -(
        a * d[:, 0].clamp_max(cap)
        + (1 - w) * d[:, 1].clamp_max(cap)
        + w * d[:, 2].clamp_max(cap)
    )


def errors(scores, y):
    return (scores.argmax(1) != y).sum().item()


def tune_bias(s, y):
    # Coordinate search with a cost for moving the digit intercepts.
    bias = torch.zeros(10)
    for _ in range(3):
        for j in range(10):
            other = s + bias
            other[:, j] = -torch.inf
            best, idx = other.max(1)
            margins = best - s[:, j]

            def cost(k, margins=margins, j=j, idx=idx):
                bad = torch.where(margins < k / 32, y != j, idx != y)
                return bad.sum().item() + (k / 5) ** 2

            bias[j] = min(range(-12, 13), key=cost) / 32
    return bias


if __name__ == "__main__":
    rows, y, params = torch.load(OUT / "validation.pt", weights_only=True)
    assert torch.equal(params, torch.tensor([8.0, 5.0, 0.45, 0.55]))
    d = deficits(rows)
    print(
        "baseline errors",
        errors(rows[:, 3], y),
        "branches",
        [errors(x, y) for x in rows[:, :3].unbind(1)],
    )
    candidates = list(
        itertools.product(
            [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.6, 1.75, 2, 2.5, 3, 4],
            [0, 0.25, 0.5, 0.55, 0.75, 1],
            [6, 1, 0.5, 0.25],
        )
    )

    def best(n):
        return min(candidates, key=lambda p: errors(score(d[:n], p), y[:n]))

    start = (1.6, 0.55, 6)
    choice = best(7000)
    options = []
    for spec in (start, choice):
        s = score(d, spec)
        for use_bias in [False, True]:
            b = tune_bias(s[:7000], y[:7000]) if use_bias else torch.zeros(10)
            loss = errors(s[7000:] + b, y[7000:])
            print(
                spec,
                use_bias,
                "search",
                errors(s[:7000] + b, y[:7000]),
                "selection",
                loss,
            )
            options.append((loss, spec, use_bias))
    _, spec, use_bias = min(options, key=lambda x: x[0])
    if spec != start:
        spec = best(len(y))
    s = score(d, spec)
    bias = tune_bias(s, y) if use_bias else torch.zeros(10)
    print("frozen", spec, bias, "validation errors", errors(s + bias, y))
    (OUT / "choice.json").write_text(json.dumps({"spec": spec, "bias": bias.tolist()}))
