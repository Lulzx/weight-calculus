"""Apply the Wλ sidecar to live model inputs without changing the checkpoint."""

from pathlib import Path

from mnist import DATA, MNIST, evaluate, load_model, torch
from report import run
from search import deficits

OUT = Path(__file__).resolve().parent / "frozen"


class Edited(torch.nn.Module):
    def __init__(self, model, sidecar):
        super().__init__()
        self.base = model
        self.rules = torch.load(sidecar, map_location="cpu", weights_only=True)

    def forward(self, x):
        m = self.base
        raw, phi = m.extract_stream_bundle(x)
        upright, psi = m.extract_stream_bundle(m.stn(x))
        a = m._pyramid_match(raw, m.proto_weights_raw)
        b = m._pyramid_match(upright, m.proto_weights_stn)
        pair = torch.cat(
            [
                m.style_pool_raw(a[:, None]).squeeze(1),
                m.style_pool_stn(b[:, None]).squeeze(1),
            ],
            dim=1,
        )
        pyramid = m.fc(pair)
        normalize = torch.nn.functional.normalize
        z = (normalize(torch.cat([phi, psi], 1), dim=1) - m.scat_mu) @ m.scat_proj
        white = m._subspace_logits(
            normalize(z * m.scat_scale_w, dim=1), m.sub_mu_w, m.sub_U_w
        )
        # Only this frozen edit drops the plain stream.
        assert self.rules["nets"][1] == [{"weights": [["0"]], "bias": ["0"]}]
        streams = torch.stack([m._znorm(pyramid), m._znorm(white)], 1)
        d = deficits(streams.cpu().double())
        nets = self.rules["nets"]
        return (
            (run(d[:, 0] / 6, nets[0]) + run(d[:, 1] / 6, nets[2]) + self.rules["bias"])
            .float()
            .to(x.device)
        )


if __name__ == "__main__":
    base, _ = load_model(DATA / "wsp_mnist.pt")
    model = Edited(base, OUT / "fusion.pt").eval()
    ds = MNIST(DATA / "data", train=False)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    y = evaluate(model, ds.data, device).argmax(1)
    print("live correct", int((y == ds.targets).sum()))
    import csv

    expected = ds.targets.clone()
    with (OUT / "errors.csv").open() as f:
        for row in csv.DictReader(f):
            expected[int(row["index"])] = int(row["edited"])
    assert torch.equal(y, expected)
