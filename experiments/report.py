"""Compile the frozen per-stream penalty programs and compare predictions."""

import json
import subprocess
from fractions import Fraction

from mnist import OUT, ROOT, WL, torch
from search import deficits, score


def compile_rule(name, gain, cap):
    src = OUT / (name + ".wl")
    points = [(0, 0)]
    if cap < 6:
        points.append((Fraction(str(cap)) / 6, -gain * cap))
    points.append((1, -gain * cap))
    src.write_text(
        "repeat 0 fold\n"
        + "".join(f"point {x} {Fraction(str(y))}\n" for x, y in points)
    )
    net = subprocess.check_output([WL, "compile", src])
    (OUT / (name + ".json")).write_bytes(net)
    return json.loads(net)


def run(x, net):
    h = x.unsqueeze(-1)
    for i, layer in enumerate(net):

        def tensor(xs):
            return torch.tensor([float(Fraction(v)) for v in xs], dtype=x.dtype)

        weight = torch.stack([tensor(row) for row in layer["weights"]])
        h = h @ weight.T + tensor(layer["bias"])
        if i + 1 < len(net):
            h = h.relu()
    return h.squeeze(-1)


if __name__ == "__main__":
    subprocess.run(["cargo", "build", "--quiet"], cwd=ROOT, check=True)
    cfg = json.loads((OUT / "choice.json").read_text())
    a, w, cap = cfg["spec"]
    nets = [
        compile_rule(name, gain, cap)
        for name, gain in zip(["pyramid", "plain", "whitened"], [a, 1 - w, w])
    ]
    bias = torch.tensor(cfg["bias"], dtype=torch.float64)
    torch.save({"nets": nets, "bias": bias}, OUT / "fusion.pt")
    rows, y, _ = torch.load(OUT / "test.pt", weights_only=True)
    d = deficits(rows.double())
    assert d.min() >= 0 and d.max() <= 6
    result = sum(run(x / 6, n) for x, n in zip(d.unbind(1), nets)) + bias
    torch.testing.assert_close(result, score(d, cfg["spec"]) + bias, rtol=0, atol=1e-12)
    old = rows[:, 3].argmax(1)
    new = result.argmax(1)
    bad = old != y
    fixed = bad & (new == y)
    lost = ~bad & (new != y)
    print("original, edited correct", (~bad).sum().item(), (new == y).sum().item())
    wins = rows[:, :3].argmax(2) == y[:, None]
    print("branch rescues", wins[bad].sum(0), "none", (~wins[bad].any(1)).sum())
    print("fixed, lost", fixed.sum(), lost.sum())
    print(
        "per digit fixed",
        y[fixed].bincount(minlength=10),
        "lost",
        y[lost].bincount(minlength=10),
    )
    print(
        "top confusions",
        [
            (i // 10, i % 10, int(n))
            for n, i in zip(*((10 * y[bad] + old[bad]).bincount(minlength=100).topk(6)))
        ],
    )
    with (OUT / "errors.csv").open("w") as f:
        print("index,true,original,edited,pyramid,plain,whitened", file=f)
        for i in (bad | lost).nonzero().flatten().tolist():
            print(
                i,
                int(y[i]),
                int(old[i]),
                int(new[i]),
                *rows[i, :3].argmax(1).tolist(),
                sep=",",
                file=f,
            )
