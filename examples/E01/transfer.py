"""Cache coordination for E01. All writers must use these locks.

Local filesystems only. The cache root is controlled by the caller. We reject
symlink components, but do not defend against hostile changes to the root.
"""
import errno
import os
import re
import shutil
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit


def mirror_url(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing mirror")
    base = value.strip().rstrip("/")
    if "://" not in base:
        base = "https://" + base
    parsed = urlsplit(base)
    if (parsed.scheme not in ("https", "http") or not parsed.hostname
            or parsed.query or parsed.fragment or parsed.username is not None):
        raise ValueError("invalid mirror URL")
    return base


def validate_names(model, revision):
    for name in (model, revision):
        if not isinstance(name, str) or any(
                not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", part)
                or part.endswith(".") or ".." in part for part in name.split("/")):
            raise ValueError("invalid model or revision")
    if "--" in model:
        raise ValueError("model name collides with the cache separator")


def checked_target(root, path, name):
    # Reserve lock and temporary suffixes even as directory components.
    if not isinstance(name, str) or any(
            part in ("", ".", "..") or part.lower().endswith((".tmp", ".lock", ".", " "))
            or re.search(r"[:\\\x00-\x1f]", part) for part in name.split("/")):
        raise ValueError("invalid or reserved asset path")
    current = root
    for component in path.relative_to(root).parts:
        current = current / component
        if current.is_symlink():
            raise ValueError("symlinks inside the cache are not supported")
    if any(Path(str(path) + suffix).is_symlink() for suffix in (".tmp", ".lock")):
        raise ValueError("unsafe cache sidecar")
    return path


def require_space(directory, size):
    if type(size) is not int or size < 0:
        raise ValueError("invalid size")
    if not size:
        return True
    directory.mkdir(parents=True, exist_ok=True)
    available = shutil.disk_usage(directory).free
    needed = (6 * size + 4) // 5
    if available < needed:
        raise OSError(errno.ENOSPC,
                      f"Insufficient disk space. Need {needed} bytes including margin, have {available}")
    return True


@contextmanager
def target_lock(path):
    """Hold an advisory lock from cache lookup through atomic replacement.

    Keep the lock file. Unlinking it while a waiter holds its old descriptor
    could create two separate locks for the same target.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(path) + ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        # Closing this descriptor releases its OS lock, also on exceptions.
        yield

