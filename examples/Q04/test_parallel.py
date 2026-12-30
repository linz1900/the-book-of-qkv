"""Deterministic offline checks of the high-level Q04 download API."""
import errno
import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

import solution as api


def digest(data):
    return hashlib.sha256(data).hexdigest()


def response(data, status=200, **headers):
    r = Mock(status_code=status)
    r.headers = {"Content-Length": str(len(data)), **headers}
    if status >= 400:
        r.raise_for_status.side_effect = requests.HTTPError(str(status))
    r.iter_content = lambda _: iter([data])
    return r


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Even a broken call path cannot contact a server."""
    def deny(*args, **kwargs):
        pytest.fail("unexpected network request")
    monkeypatch.setattr(requests.Session, "send", deny)
    monkeypatch.setattr(api.time, "sleep", Mock())


def test_shards_overlap_keep_separate_mirror_cursors_and_sessions(tmp_path, monkeypatch):
    bodies = {"a": b"a", "nest/b": b"xyz"}
    gate = threading.Barrier(2, timeout=5)
    seen = []

    def get(session, url, **kwargs):
        name = url.split("/main/")[1]
        seen.append((name, session, url))
        if url.startswith("https://one.invalid/"):
            gate.wait()
            if name == "a":
                return response(b"", 503)
        return response(bodies[name])

    monkeypatch.setattr(requests.Session, "get", get)
    result = api.download_model(
        "org/net", cache_dir=tmp_path, mirrors=["one.invalid", "two.invalid"],
        files=list(bodies), sizes={k: len(v) for k, v in bodies.items()},
        checksums={k: digest(v) for k, v in bodies.items()}, max_workers=2, max_retries=1)
    assert list(result) == list(bodies)
    assert {k: p.read_bytes() for k, p in result.items()} == bodies
    assert len({s for _, s, _ in seen}) == 2
    assert len(seen) == 3 and seen[-1][0] == "a"
    assert seen[-1][2] == "https://two.invalid/org/net/resolve/main/a"


def test_two_callers_same_file_download_once(tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()
    both = threading.Barrier(2, timeout=5)

    def get(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return response(b"verified")

    fetch = Mock(side_effect=get)
    monkeypatch.setattr(requests.Session, "get", fetch)

    def run():
        both.wait()
        return api.download_model("net", cache_dir=tmp_path, files=["a"],
                                  checksums={"a": digest(b"verified")})

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run) for _ in range(2)]
        assert started.wait(5)
        release.set()
        first, second = [job.result(timeout=5) for job in jobs]
    assert first == second and first["a"].read_bytes() == b"verified"
    assert fetch.call_count == 1


def test_aggregate_preflight_before_get(tmp_path, monkeypatch):
    monkeypatch.setattr(api.shutil, "disk_usage", lambda _: SimpleNamespace(free=219))
    fetch = Mock()
    monkeypatch.setattr(requests.Session, "get", fetch)
    with pytest.raises(OSError) as error:
        api.download_model("net", cache_dir=tmp_path, files=["a", "b"],
                           sizes={"a": 100, "b": 100})
    assert error.value.errno == errno.ENOSPC
    fetch.assert_not_called()


def test_unknown_size_checks_response_before_reading_body(tmp_path, monkeypatch):
    monkeypatch.setattr(api.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    item = response(b"xyz")
    item.iter_content = Mock()
    fetch = Mock(return_value=item)
    monkeypatch.setattr(requests.Session, "get", fetch)
    with pytest.raises(OSError) as error:
        api.download_model("net", cache_dir=tmp_path, files=["a"])
    assert error.value.errno == errno.ENOSPC
    item.iter_content.assert_not_called()
    item.close.assert_called_once()
    assert fetch.call_count == 1


def test_already_verified_file_needs_no_free_bytes(tmp_path, monkeypatch):
    path = tmp_path / "net/main/a"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"old")
    monkeypatch.setattr(api.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    result = api.download_model("net", cache_dir=tmp_path, files=["a"],
                                sizes={"a": 3}, checksums={"a": digest(b"old")})
    assert result["a"] == path


def test_same_size_cache_is_not_reused_on_size_alone(tmp_path, monkeypatch):
    path = tmp_path / "net/main/a"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"bad")
    fetch = Mock(return_value=response(b"new"))
    monkeypatch.setattr(requests.Session, "get", fetch)
    api.download_model("net", cache_dir=tmp_path, files=["a"], sizes={"a": 3})
    assert path.read_bytes() == b"new"
    fetch.assert_called_once()


def test_short_body_preserves_580_bytes_then_fresh_client_resumes(tmp_path, monkeypatch):
    path = tmp_path / "net/main/a.tmp"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"A" * 400)
    first = response(b"B" * 180, 206, **{"Content-Range": "bytes 400-599/600",
                                        "Content-Length": "200"})
    second = response(b"C" * 20, 206, **{"Content-Range": "bytes 580-599/600"})
    full = b"A" * 400 + b"B" * 180 + b"C" * 20
    fetch = Mock(side_effect=[first, second])
    monkeypatch.setattr(requests.Session, "get", fetch)
    kwargs = dict(cache_dir=tmp_path, files=["a"], sizes={"a": 600}, max_retries=1,
                  mirrors=["one.invalid"], checksums={"a": digest(full)})
    with pytest.raises(RuntimeError):
        api.download_model("net", **kwargs)
    assert path.read_bytes() == full[:580]
    assert not path.with_suffix("").exists()
    assert api.download_model("net", **kwargs)["a"].read_bytes() == full
    assert [call.kwargs["headers"]["Range"] for call in fetch.call_args_list] == [
        "bytes=400-", "bytes=580-"]


@pytest.mark.parametrize("trusted", [False, True])
def test_switch_after_timeout_with_or_without_digest(tmp_path, monkeypatch, trusted):
    initial = response(b"abc", ETag='"origin"')

    def interrupted(_):
        yield b"a"
        raise requests.Timeout("dropped stream")

    initial.iter_content = interrupted
    last = response(b"bc", 206, **{"Content-Range": "bytes 1-2/3"}) if trusted else response(b"abc")
    fetch = Mock(side_effect=[initial, last])
    monkeypatch.setattr(requests.Session, "get", fetch)
    out = api.download_model("net", cache_dir=tmp_path, files=["a"],
                             checksums={"a": digest(b"abc")} if trusted else None,
                             mirrors=["x.invalid", "y.invalid"], max_retries=1)
    assert out["a"].read_bytes() == b"abc"
    headers = fetch.call_args_list[1].kwargs["headers"]
    assert "If-Range" not in headers
    assert ("Range" in headers) == trusted


def test_backoff_per_mirror_then_third_mirror_succeeds(tmp_path, monkeypatch):
    fetch = Mock(side_effect=[response(b"", 404) for _ in range(3)] +
                 [response(b"", 503) for _ in range(3)] + [response(b"done")])
    monkeypatch.setattr(requests.Session, "get", fetch)
    paths = api.download_model("net", cache_dir=tmp_path, files=["x"],
                               mirrors=["a.invalid", "b.invalid", "c.invalid"], timeout=7)
    assert paths["x"].read_bytes() == b"done"
    assert [x.args[0] for x in api.time.sleep.call_args_list] == [1, 2, 1, 2]
    assert all(x.kwargs["timeout"] == 7 for x in fetch.call_args_list)


def test_revision_specific_discovery_on_second_mirror(tmp_path, monkeypatch):
    listing = Mock()
    listing.json.return_value = {"siblings": [{"rfilename": "a", "size": 99}]}
    index = Mock(side_effect=[requests.Timeout(), listing])
    monkeypatch.setattr(requests, "get", index)
    monkeypatch.setattr(api.shutil, "disk_usage", lambda _: SimpleNamespace(free=10))
    with pytest.raises(OSError):
        api.download_model("net", "refs/pr/5", tmp_path, mirrors=["x.invalid", "y.invalid"])
    assert index.call_args.args[0] == "https://y.invalid/api/models/net/revision/refs%2Fpr%2F5?blobs=true"
    listing.close.assert_called_once()


@pytest.mark.parametrize("model, revision, files", [
    ("../net", "main", ["a"]), ("net", "..", ["a"]), ("net", "main", ["../a"]),
    ("net", "main", ["/a"]), ("net", "main", ["a.tmp"]),
    ("net", "main", ["a.lock"]), ("net", "main", ["a", "a"])])
def test_unsafe_paths_or_duplicates_fail_before_get(tmp_path, model, revision, files):
    with pytest.raises(ValueError):
        api.download_model(model, revision, tmp_path, files=files)



def test_process_lock_is_held_through_transfer_then_released(tmp_path, monkeypatch):
    """A separate interpreter must fail a nonblocking lock only during GET."""
    import subprocess
    import sys

    program = """
import os, sys
with open(sys.argv[1], 'a+b') as lock:
    try:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        print('busy')
    else:
        print('available')
"""

    def state():
        path = tmp_path / "net/main/a.lock"
        return subprocess.check_output([sys.executable, "-I", "-S", "-c", program, str(path)],
                                       text=True, timeout=10).strip()

    def get(*args, **kwargs):
        assert state() == "busy"
        return response(b"ready")

    monkeypatch.setattr(requests.Session, "get", get)
    api.download_model("net", cache_dir=tmp_path, files=["a"])
    assert state() == "available"


def test_disk_error_is_descriptive(tmp_path):
    with pytest.raises(OSError, match="disk space"):
        api.ModelDownloader(tmp_path).validate_disk_space(10**20)


def test_preflight_counts_missing_suffix_not_whole_asset(tmp_path, monkeypatch):
    path = tmp_path / "net/main/a.tmp"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"12345678")
    monkeypatch.setattr(api.shutil, "disk_usage", lambda _: SimpleNamespace(free=3))
    suffix = response(b"90", 206, **{"Content-Range": "bytes 8-9/10"})
    monkeypatch.setattr(requests.Session, "get", Mock(return_value=suffix))
    paths = api.download_model("net", cache_dir=tmp_path, sizes={"a": 10},
                               checksums={"a": digest(b"1234567890")}, files=["a"])
    assert paths["a"].read_bytes() == b"1234567890"
