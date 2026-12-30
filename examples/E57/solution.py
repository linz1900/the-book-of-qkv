"""E57 · 扫描并回退到最近完整的存档。Recover the latest valid checkpoint.
Uses the step directories from Q47 and a finite vector named weights.
"""
from pathlib import Path
import hashlib
import json
import math
import random
import re
import tempfile


def load_one(folder, expected_step, width):
    m = json.loads((folder/"manifest.json").read_bytes())
    if not isinstance(m,dict) or type(m.get("version")) is not int or m["version"] != 1 or m.get("complete") is not True:
        raise ValueError("not committed or unsupported")
    if type(m["step"]) is not int or m["step"] != expected_step:
        raise ValueError("directory step mismatch")
    if m["filename"] != "state.json" or type(m["cursor"]) is not int or m["cursor"] < 0:
        raise ValueError("invalid file or cursor")
    data = (folder/"state.json").read_bytes()
    if type(m.get("size")) is not int or len(data) != m["size"] or not data:
        raise ValueError("length mismatch")
    if hashlib.sha256(data).hexdigest() != m["sha256"]:
        raise ValueError("checksum mismatch")
    state = json.loads(data)
    if not isinstance(state,dict) or type(state.get("step")) is not int or state["step"] != expected_step:
        raise ValueError("bad payload header")
    weights = state["weights"]
    if (not isinstance(weights,list) or len(weights) != width
            or any(type(x) not in (float,int) or not math.isfinite(x)
                   for x in weights)):
        raise ValueError("invalid weight values or shape")
    # 在临时对象中试恢复。Do not mutate the active training RNG.
    version,vec,spare = m["rng"]
    rng = random.Random()
    rng.setstate((version,tuple(vec),spare))
    return state,rng,m["cursor"]


def recover(root, width):
    if type(width) is not int or width <= 0:
        raise ValueError("invalid expected width")
    candidates, failures = [],[]
    for folder in Path(root).iterdir():
        match = re.fullmatch(r"step-(0|[1-9][0-9]{0,18})",folder.name)
        if match and not folder.is_symlink() and folder.is_dir():
            candidates.append((int(match[1]),folder))
    for step,folder in sorted(candidates,reverse=True):
        try:
            return load_one(folder,step,width),failures
        except (OSError,ValueError,TypeError,KeyError,OverflowError,
                IndexError,RecursionError) as exc:
            failures.append((step,str(exc)))
    return None,failures


def fixture(root, step, payload, complete=True):
    folder = root/f"step-{step}"
    folder.mkdir()
    (folder/"state.json").write_bytes(payload)
    meta = dict(step=step,version=1,complete=complete,filename="state.json",
                size=len(payload),sha256=hashlib.sha256(payload).hexdigest(),
                rng=random.Random(step).getstate(),cursor=step*2)
    (folder/"manifest.json").write_text(json.dumps(meta),encoding="utf-8")
    return folder


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        good = fixture(root,9,b'{"step":9,"weights":[1,2]}')
        cut = fixture(root,10,b'{"step":10,"weights":[3,4]}')
        (cut/"state.json").write_bytes(b"short")
        fixture(root,11,b"{}",False)
        fixture(root,12,b'{"step":12,"weights":[1,?]}')
        corrupt = fixture(root,13,b'{"step":13,"weights":[1,2]}')
        (corrupt/"state.json").write_bytes(b'{"step":13,"weights":[1,9]}')
        (root/".pending-new").mkdir()
        restored, failures = recover(root,2)
        assert restored[0]["step"] == 9 and restored[2] == 18
        assert [n for n,_ in failures] == [13,12,11,10]
        (good/"state.json").unlink()
        assert recover(root,2)[0] is None
        print(restored[0],len(failures),"rejected")
