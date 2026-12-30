# Adapted from JonnesLin/mle-leetcode Q04, MLE-Leetcode Contributors (2026).
# CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/
# Changes: verified resume, atomic publication, parallel shards and disk checks.
"""
Production-Grade Model Downloader with Robust Error Handling

Core Design Principles:
1. Data Structure First: Track download state per file, not per session
2. No Special Cases: Uniform retry logic for all failures
3. Simplicity: Linear flow with clear state transitions
4. Zero Breakage: Atomic file operations, never corrupt existing cache
"""

import hashlib
import re
import hmac
import logging
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict, Tuple
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
if __package__:
    from .transfer import checked_target, mirror_url, require_space, target_lock, validate_names
else:
    from transfer import checked_target, mirror_url, require_space, target_lock, validate_names
import requests

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class DownloadConfig:
    """Download configuration - single source of truth"""
    max_retries: int = 3
    timeout: int = 60
    initial_backoff: float = 1.0
    max_backoff: float = 30.0
    chunk_size: int = 8192
    max_workers: int = 4

    def __post_init__(self):
        for count in (self.max_retries, self.chunk_size, self.max_workers):
            if type(count) is not int or count < 1:
                raise ValueError("attempts, chunk size and worker count must be positive integers")
        if not 0 < self.timeout < float("inf"):
            raise ValueError("timeout must be positive and finite")


@dataclass
class FileMetadata:
    """File state tracker - eliminates special case handling"""
    url: str
    local_path: Path
    total_size: int = 0
    downloaded_size: int = 0
    etag: Optional[str] = None
    expected_sha256: Optional[str] = None
    manifest_size: int = 0

    def digest_ok(self, path: Path) -> bool:
        if self.expected_sha256 is None:
            return True
        expected = self.expected_sha256.lower()
        if not re.fullmatch(r"[a-f0-9]{64}", expected):
            raise ValueError("expected_sha256 must contain 64 hex digits")
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        return hmac.compare_digest(digest.hexdigest(), expected)

    @property
    def is_complete(self) -> bool:
        """A trusted digest can validate a nonempty cache before any GET."""
        if not self.local_path.is_file():
            return False
        actual = self.local_path.stat().st_size
        if (not actual or (self.total_size and actual != self.total_size)
                or (self.manifest_size and actual != self.manifest_size)):
            return False
        if self.expected_sha256 is not None:
            return self.digest_ok(self.local_path)
        # With no trusted checksum, only an explicitly known size can match.
        return self.total_size > 0

    @property
    def temp_path(self) -> Path:
        """Atomic operation pattern - write to temp, rename on success"""
        return self.local_path.with_suffix(self.local_path.suffix + '.tmp')


class MirrorManager:
    """Mirror switching logic - no fallback complexity"""

    DEFAULT_MIRRORS = [
        "https://huggingface.co",
        "https://hf-mirror.com",
        "https://hf.co"
    ]

    def __init__(self, custom_mirrors: Optional[List[str]] = None):
        self.mirrors = custom_mirrors or self.DEFAULT_MIRRORS
        self.current_index = 0

    def get_current(self) -> str:
        """Current mirror - simple indexing, no state complexity"""
        return self.mirrors[self.current_index]

    def switch_next(self) -> bool:
        """Move to next mirror - returns False when exhausted"""
        self.current_index += 1
        return self.current_index < len(self.mirrors)

    def build_url(self, model_name: str, revision: str, filename: str) -> str:
        """URL construction - single pattern for all mirrors"""
        base = mirror_url(self.get_current())
        return f"{base}/{model_name}/resolve/{quote(revision, safe='')}/{quote(filename)}"


class RetryStrategy:
    """Exponential backoff - no conditional delays"""

    def __init__(self, config: DownloadConfig):
        self.config = config
        self.attempt = 0

    def wait(self):
        """Calculate and execute wait - single responsibility"""
        if self.attempt > 0:
            delay = min(
                self.config.initial_backoff * (2 ** (self.attempt - 1)),
                self.config.max_backoff
            )
            logger.info(f"Retry attempt {self.attempt}, waiting {delay:.1f}s")
            time.sleep(delay)
        self.attempt += 1

    def should_retry(self) -> bool:
        """Retry decision - single condition"""
        return self.attempt < self.config.max_retries

    def reset(self):
        """Reset for new mirror - no state leakage"""
        self.attempt = 0


class FileDownloader:
    """Core download logic - handles one file, does it right"""

    def __init__(self, config: DownloadConfig):
        self.config = config
        self.session = self._create_session()

    def _create_session(self) -> requests.Session:
        """Session factory - configured once"""
        session = requests.Session()
        session.headers.update({
            'User-Agent': 'ModelDownloader/1.0'
        })
        return session

    def download(self, metadata: FileMetadata) -> bool:
        """Validate one HTTP attempt before atomically publishing its result.

        A supplied digest must come from a trusted, independent manifest.
        A strong ETag permits resume within this metadata object's lifetime.
        """
        m = metadata
        response = None
        tmp = m.temp_path
        # Never turn the length of a failed response into an old-cache hit.
        expected_size = m.manifest_size or m.total_size
        try:
            if m.is_complete:
                m.total_size = m.downloaded_size = m.local_path.stat().st_size
                return True

            offset = tmp.stat().st_size if tmp.exists() else 0
            validator = m.etag if re.fullmatch(r'"[^"]*"', m.etag or '') else None
            headers = {"Accept-Encoding": "identity"}
            if offset and (m.expected_sha256 or validator):
                headers["Range"] = f"bytes={offset}-"
                if validator:
                    headers["If-Range"] = validator
            else:
                # No version evidence for this prefix. Request a fresh object.
                offset = 0
            response = self.session.get(
                m.url, headers=headers, stream=True, timeout=self.config.timeout
            )
            status = response.status_code
            if status != 416:
                response.raise_for_status()
            h = requests.structures.CaseInsensitiveDict(response.headers)
            tag = h.get("ETag")
            interval = h.get("Content-Range", "").strip()
            if h.get("Content-Encoding", "identity").lower() != "identity":
                raise ValueError("encoded representation is not byte-addressable")
            length = h.get("Content-Length")
            if length is not None:
                if not re.fullmatch(r"[0-9]+", length):
                    raise ValueError("invalid Content-Length")
                length = int(length)

            if status == 416:
                # A length alone cannot establish the identity of a complete part.
                match = re.fullmatch(r"bytes [*]/([0-9]+)", interval, re.I)
                if not (offset and match and int(match[1]) == offset
                        and m.expected_sha256 and m.digest_ok(tmp)):
                    raise ValueError("unverified or stale partial file")
                total = offset
            elif status == 206:
                match = re.fullmatch(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)",
                                     interval, re.I)
                if not offset or not match:
                    raise ValueError("unsolicited 206 or invalid Content-Range")
                start, end, total = map(int, match.groups())
                if start != offset or end < start or end != total-1:
                    raise ValueError("unexpected range or total length")
                if length is not None and length != total-start:
                    raise ValueError("Content-Length disagrees with Content-Range")
                if validator and tag != validator:
                    raise ValueError("representation changed during resume")
            elif status == 200:
                if interval:
                    raise ValueError("unexpected range on full response")
                offset = 0
                total = length if length is not None else expected_size
                if length == 0:
                    raise ValueError("unexpected empty asset")
                if not total and not m.expected_sha256:
                    raise ValueError("full response lacks size and trusted digest")
            else:
                raise ValueError(f"unexpected status {status}")

            if expected_size and total != expected_size:
                raise ValueError("size disagrees with expected file size")
            if status != 416:
                # Also check unknown manifest sizes before consuming the HTTP body.
                # When 200 restarts a partial, truncation releases its old blocks.
                reusable = tmp.stat().st_size if tmp.exists() else 0
                require_space(tmp.parent, max(0, total - reusable))
                self._stream_to_file(response, m, offset, total, tag)
            actual = tmp.stat().st_size
            if total and 0 < actual < total and (m.expected_sha256 or
                    re.fullmatch(r'"[^"]*"', m.etag or '')):
                logger.warning("Truncated response at byte %d, retaining prefix", actual)
                return False
            if not actual or (total and actual != total):
                raise ValueError("short or empty body")
            if not m.digest_ok(tmp):
                raise ValueError("SHA-256 mismatch")
            os.replace(tmp, m.local_path)
            m.total_size = m.downloaded_size = actual
            return True

        except requests.exceptions.RequestException as exc:
            # An interrupted, identity-bound prefix can be resumed on retry.
            logger.warning("Request interrupted: %s", exc)
            return False
        except ValueError as exc:
            # Discard an invalid candidate so a retry starts clean.
            tmp.unlink(missing_ok=True)
            m.downloaded_size = 0
            m.etag = None
            logger.warning("Rejected download: %s", exc)
            return False
        finally:
            close = getattr(response, "close", None)
            if close:
                close()

    def _stream_to_file(self, response, m, offset, total, tag):
        m.temp_path.parent.mkdir(parents=True, exist_ok=True)
        with m.temp_path.open('ab' if offset else 'wb') as f:
            if f.tell() != offset:
                raise ValueError("partial length changed before write")
            m.downloaded_size = offset
            m.etag = tag
            for chunk in response.iter_content(self.config.chunk_size):
                if not chunk:
                    continue
                if total and m.downloaded_size + len(chunk) > total:
                    raise ValueError("excess response bytes")
                f.write(chunk)
                m.downloaded_size += len(chunk)
                self._log_progress(m, total)
            f.flush()
            os.fsync(f.fileno())

    def _log_progress(self, metadata: FileMetadata, total: int = 0):
        """Progress logging - no fancy bars, just facts"""
        total = total or metadata.total_size
        if total > 0:
            percent = (metadata.downloaded_size / total) * 100
            mb_done = metadata.downloaded_size / (1024 * 1024)
            mb_total = total / (1024 * 1024)
            if metadata.downloaded_size % (self.config.chunk_size * 100) == 0:
                logger.info(f"Progress: {percent:.1f}% ({mb_done:.1f}/{mb_total:.1f} MB)")


class ModelDownloader:
    """Main orchestrator - coordinates mirrors, retries, files"""

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        mirrors: Optional[List[str]] = None,
        config: Optional[DownloadConfig] = None
    ):
        self.cache_dir = Path(cache_dir) if cache_dir else self._default_cache_dir()
        self.mirror_manager = MirrorManager(mirrors)
        self.config = config or DownloadConfig()
        self.downloader = FileDownloader(self.config)

    def _default_cache_dir(self) -> Path:
        """Default cache location - follows XDG spec"""
        return Path.home() / '.cache' / 'models'

    def download_model(
        self,
        model_name: str,
        revision: str = "main",
        files: Optional[List[str]] = None,
        checksums: Optional[Dict[str, str]] = None,
        *, sizes: Optional[Dict[str, int]] = None
    ) -> Dict[str, Path]:
        """
        Download model files with full retry/mirror logic

        Args:
            model_name: Model identifier (e.g., "gpt2")
            revision: Version/commit hash
            files: Specific files to download, None = infer from model
            checksums: Optional trusted SHA256 values for every requested file

        Returns:
            Dict mapping filename to local path
        """
        validate_names(model_name, revision)
        if isinstance(files, str):
            raise ValueError("files must be a sequence of relative filenames")
        if files is None:
            files, discovered_sizes = self._discover(model_name, revision)
            if sizes is None:
                sizes = discovered_sizes
        names = list(files)
        sizes = {} if sizes is None else dict(sizes)
        paths = {}
        missing_bytes = 0
        for name in names:
            if not isinstance(name, str) or name in paths:
                raise ValueError("filenames must be distinct strings")
            path = self._get_local_path(model_name, revision, name)
            paths[name] = checked_target(self.cache_dir, path, name)
            size = sizes.get(name, 0)
            if name in sizes and (type(size) is not int or size < 1):
                raise ValueError(f"expected a positive byte count for {name}")
            digest = None
            if checksums is not None:
                digest = checksums.get(name)
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                    raise ValueError(f"missing or malformed SHA-256 for {name}")
            if size:
                # Never use a supplied size alone to accept an old file.
                item = FileMetadata("", path, expected_sha256=digest, manifest_size=size)
                with target_lock(path):
                    if not item.is_complete:
                        prefix = item.temp_path.stat().st_size if item.temp_path.exists() else 0
                        missing_bytes += max(0, size - prefix)
        self.validate_disk_space(missing_bytes)

        def fetch(name):
            # The lock covers the second cache check, all retries and os.replace.
            # Different shards never share a requests session or a mirror cursor.
            path = paths[name]
            with target_lock(path):
                isolated = len(names) > 1 and self.config.max_workers > 1
                worker = (ModelDownloader(self.cache_dir, self.mirror_manager.mirrors,
                                          self.config) if isolated else self)
                try:
                    return worker._download_with_mirrors(
                        model_name, revision, name, path,
                        checksums[name] if checksums is not None else None,
                        sizes.get(name, 0))
                finally:
                    if isolated:
                        worker.downloader.session.close()

        if len(names) < 2 or self.config.max_workers == 1:
            return {name: fetch(name) for name in names}
        with ThreadPoolExecutor(max_workers=min(len(names), self.config.max_workers)) as pool:
            return dict(zip(names, pool.map(fetch, names)))

    def _download_with_mirrors(
        self,
        model_name: str,
        revision: str,
        filename: str,
        local_path: Path,
        expected_sha256: Optional[str] = None,
        size: int = 0
    ) -> Path:
        """
        Download single file trying all mirrors with retries
        This is the core retry/mirror switching logic
        """
        self.mirror_manager.current_index = 0  # Reset to first mirror

        while True:
            mirror = self.mirror_manager.get_current()
            logger.info(f"Trying mirror: {mirror}")

            url = self.mirror_manager.build_url(model_name, revision, filename)
            metadata = FileMetadata(url=url, local_path=local_path,
                                    expected_sha256=expected_sha256, manifest_size=size)

            # Try current mirror with retries
            retry_strategy = RetryStrategy(self.config)
            while retry_strategy.should_retry():
                retry_strategy.wait()

                if self.downloader.download(metadata):
                    return local_path

            # All retries exhausted on this mirror
            logger.warning(f"Mirror {mirror} failed after {self.config.max_retries} retries")

            # Try next mirror
            if not self.mirror_manager.switch_next():
                raise RuntimeError(
                    f"Failed to download {filename} from all mirrors"
                )

    def _infer_model_files(self, model_name: str, revision: str) -> List[str]:
        """
        Infer required files from model repository
        In production: query HF API, for now: common patterns
        """
        return self._discover(model_name, revision)[0]

    def _discover(self, model_name, revision):
        validate_names(model_name, revision)
        for mirror in self.mirror_manager.mirrors:
            base = mirror_url(mirror)
            suffix = quote(revision, safe="")
            url = f"{base}/api/models/{model_name}/revision/{suffix}?blobs=true"
            try:
                response = requests.get(url, timeout=self.config.timeout)
                try:
                    response.raise_for_status()
                    entries = response.json()["siblings"]
                    names = [entry["rfilename"] for entry in entries]
                    if names:
                        sizes = {entry["rfilename"]: entry["size"] for entry in entries
                                 if type(entry.get("size")) is int and entry["size"] > 0}
                        return names, sizes
                finally:
                    close = getattr(response, "close", None)
                    if close:
                        close()
            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                logger.warning("File listing unavailable on %s: %s", base, exc)
            except Exception as exc:
                # Some custom transports do not implement requests' exceptions.
                logger.warning("Unexpected listing error on %s: %s", base, exc)
        logger.warning("No listing. Trying conventional filenames only.")
        return ["config.json", "pytorch_model.bin", "tokenizer_config.json", "vocab.txt"], {}

    def _get_local_path(self, model_name: str, revision: str, filename: str) -> Path:
        """Compute local cache path - deterministic, no conflicts"""
        model_dir = self.cache_dir / model_name.replace('/', '--') / quote(revision, safe='')
        return model_dir / filename

    def validate_disk_space(self, required_bytes: int) -> bool:
        """Pre-flight check - fail fast if no space"""
        return require_space(self.cache_dir, required_bytes)


# Public API
def download_model(
    model_name: str,
    revision: str = "main",
    cache_dir: Optional[str] = None,
    mirrors: Optional[List[str]] = None,
    max_retries: int = 3,
    timeout: int = 60,
    checksums: Optional[Dict[str, str]] = None,
    files: Optional[List[str]] = None,
    *, sizes: Optional[Dict[str, int]] = None,
    max_workers: int = 4
) -> Dict[str, Path]:
    """
    Download Hugging Face model with robust error handling

    Args:
        model_name: Model identifier (e.g., "gpt2", "bert-base-uncased")
        revision: Model version/commit hash (default: "main")
        cache_dir: Local cache directory (default: ~/.cache/models)
        mirrors: Custom mirror list (default: HF official + CN mirror)
        max_retries: Max retries per mirror (default: 3)
        timeout: Request timeout in seconds (default: 60)
        checksums: Optional trusted filename-to-SHA256 mapping for all files
        files: Explicit relative filenames. Omits remote file discovery when supplied.
        sizes: Expected byte counts. Known sizes get a combined preflight check.
        max_workers: Number of parallel shard transfers. Set to one for serial use.

    Supply trusted checksums for integrity across mirrors and process restarts.
    Without them, strong ETags only identify a stream on the same mirror during
    this invocation. Length checks alone cannot detect same-length corruption.
    Files publish individually. A shard failure leaves verified peers reusable.

    Returns:
        Dictionary mapping filename to local Path

    Raises:
        RuntimeError: If all mirrors fail
        OSError: If disk space insufficient

    Example:
        >>> paths = download_model("gpt2", revision="main")
        >>> print(paths["config.json"])
        /home/user/.cache/models/gpt2/main/config.json
    """
    config = DownloadConfig(max_retries=max_retries, timeout=timeout, max_workers=max_workers)
    downloader = ModelDownloader(cache_dir, mirrors, config)
    try:
        return downloader.download_model(model_name, revision, files=files, checksums=checksums, sizes=sizes)
    finally:
        downloader.downloader.session.close()


if __name__ == "__main__":
    print("Import download_model to start a transfer. Offline checks: python -m pytest -q")
