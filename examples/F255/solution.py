import io
import json
from wsgiref.util import setup_testing_defaults

NEXT = {"red": "blue", "blue": "green", "green": "red"}


def complete(body):
    if type(body) is not dict or type(body.get("prompt")) is not str:
        return 400, {"error": "prompt required"}
    ids = body["prompt"].split()
    n = body.get("max_tokens")
    if not ids or any(w not in NEXT for w in ids):
        return 400, {"error": "invalid prompt"}
    if type(n) is not int or n < 1:
        return 400, {"error": "positive integer required"}
    if len(ids) + n > 6:
        return 400, {"error": "context overflow"}
    out = []
    word = ids[-1]
    for _ in range(n):
        word = NEXT[word]
        out.append(word)
    return 200, {
        "choices": [{"text": " ".join(out)}],
        "usage": {"prompt_tokens": len(ids), "completion_tokens": n},
    }


def app(env, start_response):
    if (env["REQUEST_METHOD"], env["PATH_INFO"]) != (
        "POST",
        "/v1/completions",
    ):
        code, data = 404, {"error": "unknown route"}
    else:
        try:
            size = int(env.get("CONTENT_LENGTH") or 0)
            if not 0 < size <= 4096:
                raise ValueError
            data = json.loads(env["wsgi.input"].read(size))
            code, data = complete(data)
        except (ValueError, RecursionError):
            code, data = 400, {"error": "invalid JSON or size"}
    status = {200: "200 OK", 400: "400 Bad Request", 404: "404 Not Found"}
    start_response(status[code], [("Content-Type", "application/json")])
    return [json.dumps(data).encode()]


def post(prompt, n):
    raw = json.dumps({"prompt": prompt, "max_tokens": n}).encode()
    env = {}
    setup_testing_defaults(env)
    env.update(
        REQUEST_METHOD="POST",
        PATH_INFO="/v1/completions",
        CONTENT_LENGTH=str(len(raw)),
    )
    env["wsgi.input"] = io.BytesIO(raw)
    status = []
    reply = app(env, lambda s, headers: status.append(int(s[:3])))
    return status[0], json.loads(b"".join(reply))
