"""Run with the sibling mnist-wsp virtual environment."""

import json
import subprocess
import sys
from fractions import Fraction as Q
from pathlib import Path

import torch
from torchvision.datasets import MNIST

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "mnist-wsp"
sys.path.insert(0, str(DATA))
from evaluate import load_model

OUT = ROOT / "target/mnist"
WL = ROOT / "target/debug/wl"


@torch.inference_mode()
def evaluate(model, images, device):
    model.to(device)
    result = []
    for i, batch in enumerate(images.split(256)):
        x = batch.to(device).float().unsqueeze(1) / 255
        result.append(model(x).cpu())
        if i % 10 == 0:
            print(f"{sum(len(r) for r in result)} images", flush=True)
    return torch.cat(result)


def roundtrip(name, net):
    original = OUT / f"{name}.json"
    source = original.with_suffix(".wl")
    rebuilt = OUT / f"{name}.rebuilt.json"
    original.write_text(json.dumps(net))
    source.write_bytes(subprocess.check_output([WL, "lift", original]))
    rebuilt.write_bytes(subprocess.check_output([WL, "compile", source]))
    subprocess.check_output([WL, "verify", original, rebuilt])
    return json.loads(rebuilt.read_text())


class Hinges(torch.nn.Module):
    def __init__(self, shifts, gains):
        super().__init__()
        for key, values in [("shifts", shifts), ("gains", gains)]:
            self.register_buffer(
                key, torch.tensor(values).T.contiguous()[:, None, :, None, None]
            )

    def forward(self, x):
        a, b = self.shifts.unbind()
        u, v = self.gains.unbind()
        return u * torch.relu(x + a) + v * torch.relu(x + b)


@torch.no_grad()
def rebuild(model):
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cargo", "build", "--quiet"], cwd=ROOT, check=True)
    conv = model.conv_edge
    assert isinstance(model.act1, torch.nn.Hardtanh)
    assert (model.act1.min_val, model.act1.max_val) == (0, 1)
    shifts, gains = [], []
    for i, (kernel, bias) in enumerate(zip(conv.weight, conv.bias)):
        # For pixels in [0,1], the unbiased projection p lies in [-4,4].
        # Map p = 8t - 4 so Wλ can analyze the biased clamp on t in [0,1].
        assert sum(abs(Q(w)) for w in kernel.flatten().tolist()) < 4
        b = Q(bias.item())
        hidden, output = roundtrip(
            f"edge_{i}",
            [
                {"weights": [["8"], ["8"]], "bias": [str(b - 4), str(b - 5)]},
                {"weights": [["1", "-1"]], "bias": ["0"]},
            ],
        )
        assert output["bias"] == ["0"] and hidden["weights"] == [["1"], ["1"]]
        # Undo the change of coordinates, retaining the original biased convolution.
        shifts.append([float(4 + 8 * Q(h) - b) for h in hidden["bias"]])
        gains.append([float(Q(w) / 8) for w in output["weights"][0]])
    model.act1 = Hinges(shifts, gains)

    # Decompose each row into scalar contributions. Affine extrapolation
    # preserves signed inputs even outside the compiler's unit interval.
    fc = model.fc
    assert not torch.count_nonzero(fc.bias)
    rebuilt = torch.zeros_like(fc.weight)
    for i, j in fc.weight.nonzero().tolist():
        w = Q(fc.weight[i, j].item())
        hidden, output = roundtrip(
            f"fc_{i}_{j}", [{"weights": [[str(w)]], "bias": ["0"]}]
        )
        assert hidden == {"weights": [["1"]], "bias": ["0"]} and output["bias"] == ["0"]
        rebuilt[i, j] = float(Q(output["weights"][0][0]))
    assert torch.equal(rebuilt, fc.weight)
    print("Verified 9 biased clamps and", rebuilt.count_nonzero().item(), "head terms")
    print(
        "Head [raw, deskewed] by digit:",
        torch.stack([rebuilt.diag(), rebuilt[:, 10:].diag()], 1),
    )
    fc.weight.copy_(rebuilt)


if __name__ == "__main__":
    model, _ = load_model(DATA / "wsp_mnist.pt")
    ds = MNIST(DATA / "data", train=False)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    baseline = evaluate(model, ds.data, device)
    model.cpu()
    rebuild(model)
    result = evaluate(model, ds.data, device)
    a, b = baseline.argmax(1), result.argmax(1)
    print(
        device,
        "original correct",
        (a == ds.targets).sum().item(),
        "rebuilt correct",
        (b == ds.targets).sum().item(),
        "changed",
        (a != b).sum().item(),
        "max logit delta",
        (baseline - result).abs().max().item(),
    )
    torch.testing.assert_close(result, baseline, rtol=0, atol=0)
