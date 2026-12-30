import json
from hashlib import sha256
import re

TASK = {
    "revision": "sums-v1",
    "model": "units-digit-v1",
    "template": "Compute {a} + {b}.",
    "strategy": "greedy",
    "max_tokens": 1,
    "scorer": "strip-exact-v1",
    "items": [["q1", 2, 3, "5"], ["q2", 7, 5, "12"]],
}


def freeze(task):
    raw = json.dumps(task, sort_keys=True, separators=(",", ":")).encode()
    return raw, sha256(raw).hexdigest()


def replay(raw, digest):
    if sha256(raw).hexdigest() != digest:
        raise ValueError("snapshot changed")
    task = json.loads(raw)
    versions = task["model"], task["strategy"], task["scorer"]
    if versions != ("units-digit-v1", "greedy", "strip-exact-v1"):
        raise ValueError("unsupported protocol")
    if task["max_tokens"] != 1:
        raise ValueError("decoder expects one token")
    log = {}
    for qid, a, b, gold in task["items"]:
        if qid in log:
            raise ValueError("duplicate question")
        prompt = task["template"].format(a=a, b=b)
        x, y = map(int, re.findall(r"[0-9]+", prompt))
        reply = str((x + y) % 10)
        log[qid] = {
            "prompt": prompt,
            "raw": reply,
            "gold": gold,
            "correct": reply.strip() == gold,
        }
    return log
