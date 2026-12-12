"""Capture the three standardized streams before log-softmax fusion."""

from mnist import DATA, MNIST, OUT, load_model, torch


@torch.inference_mode()
def capture(train):
    model, _ = load_model(DATA / "wsp_mnist.pt")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    ds = MNIST(DATA / "data", train=train)
    rows = []
    streams = []
    normalize = model._znorm

    def record(x):
        z = normalize(x)
        streams.append(z)
        return z

    model._znorm = record
    for batch in ds.data[:10000].split(256):
        streams.clear()
        fused = model(batch.to(device).float().unsqueeze(1) / 255)
        assert len(streams) == 3
        rows.append(torch.stack([*streams, fused], 1).cpu())
        if len(rows) % 10 == 0:
            print(sum(len(r) for r in rows), flush=True)
    return torch.cat(rows), ds.targets[:10000], model.fusion_params.cpu()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ["validation", "test"]:
        print(name, flush=True)
        torch.save(capture(name == "validation"), OUT / (name + ".pt"))
