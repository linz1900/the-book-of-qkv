import io
import torch


def save_adapter(model_id, revision, target, a, b, alpha):
    buf = io.BytesIO()
    torch.save(
        dict(
            model=model_id,
            revision=revision,
            target=target,
            rank=a.shape[0],
            alpha=alpha,
            rule="alpha/r",
            A=a.detach().clone(),
            B=b.detach().clone(),
        ),
        buf,
    )
    return buf.getvalue()


def restore(blob, w, model_id, revision, target):
    meta = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    actual = (meta["model"], meta["revision"], meta["target"], meta["rule"])
    if not revision or actual != (model_id, revision, target, "alpha/r"):
        raise ValueError("base or configuration mismatch")
    out, inp = w.shape
    r, a, b = meta["rank"], meta["A"], meta["B"]
    if r < 1 or a.shape != (r, inp) or b.shape != (out, r):
        raise ValueError("invalid factors")
    return w + (meta["alpha"] / r) * (b.to(w) @ a.to(w))
