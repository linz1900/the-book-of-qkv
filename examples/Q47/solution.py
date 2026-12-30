"""Q47 · 原子发布整套文件。Publish immutable checkpoint directories.
Single writer, local filesystem, JSON-compatible training state.
"""
from pathlib import Path
import hashlib
import json
import os
import random
import tempfile


def sync_dir(path):
    # 目录同步。A platform may not expose directory fsync.
    if os.name == "posix":
        fd = os.open(path,os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def durable(path,data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def encode(obj):
    return json.dumps(obj,separators=(",",":"),sort_keys=True,
                      allow_nan=False).encode("utf-8")


def save(root, step, state, rng, cursor, *, before_publish=None):
    """Publish a new step. A writer crash may leave a hidden staging dir."""
    if type(step) is not int or step < 0 or type(cursor) is not int or cursor < 0:
        raise ValueError("nonnegative integer step and data cursor required")
    if not isinstance(state,dict) or type(state.get("step")) is not int or state["step"] != step:
        raise ValueError("state step mismatch")
    root = Path(root)
    root.mkdir(parents=True,exist_ok=True)
    final = root / f"step-{step}"
    if final.exists():
        raise FileExistsError(final)
    pending = Path(tempfile.mkdtemp(prefix=".pending-",dir=root))
    payload = encode(state)
    durable(pending/"state.json",payload)
    manifest = dict(version=1,step=step,cursor=cursor,rng=rng.getstate(),
                    filename="state.json",size=len(payload),complete=True,
                    sha256=hashlib.sha256(payload).hexdigest())
    durable(pending/"manifest.json",encode(manifest))
    sync_dir(pending)
    if before_publish is not None:
        before_publish()
    # 同父目录一次重命名。A reader can see only a complete step directory.
    os.replace(pending,final)
    sync_dir(root)
    return final


def read(folder):
    folder = Path(folder)
    m = json.loads((folder/"manifest.json").read_bytes())
    if (not isinstance(m,dict) or type(m.get("version")) is not int or m["version"] != 1
            or any(type(m.get(k)) is not int or m[k] < 0 for k in ("step","size","cursor")) or m["complete"] is not True
            or folder.name != f"step-{m['step']}" or m["filename"] != "state.json"):
        raise ValueError("bad manifest")
    data = (folder/"state.json").read_bytes()
    if len(data) != m["size"] or hashlib.sha256(data).hexdigest() != m["sha256"]:
        raise ValueError("damaged state")
    state = json.loads(data)
    if not isinstance(state,dict) or type(state.get("step")) is not int or state["step"] != m["step"]:
        raise ValueError("wrong generation")
    rng = random.Random()
    version, vector, spare = m["rng"]
    rng.setstate((version,tuple(vector),spare))
    return state,rng,m["cursor"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        rng = random.Random(7)
        old = save(root,7,{"step":7,"weights":[.5]},rng,14)
        def crash():
            raise InterruptedError("power loss before rename")
        try:
            save(root,8,{"step":8,"weights":[.4]},rng,16,before_publish=crash)
        except InterruptedError:
            pass
        else:
            raise AssertionError("fault injection failed")
        assert list(root.glob("step-*")) == [old]
        new = save(root,8,{"step":8,"weights":[.4]},rng,16)
        assert read(old)[0]["weights"] == [.5]
        state,restored,cursor = read(new)
        assert state["weights"] == [.4] and cursor == 16
        assert restored.random() == rng.random()
        print(old.name,new.name,cursor)
