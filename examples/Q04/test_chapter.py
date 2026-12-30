"""The ten-byte interruption in the text, with no network calls."""
import hashlib
from unittest.mock import Mock
import pytest
from solution import FileMetadata, FileDownloader, DownloadConfig
from test_fixed import reply


@pytest.mark.parametrize("status, body, interval, publish", [
    (206, b"456789", "bytes 4-9/10", True),
    (206, b"56789", "bytes 5-9/10", False),
    (200, b"0123456789", None, True),
])
def test_four_bytes_saved(tmp_path, status, body, interval, publish):
    original = b"0123456789"
    path = tmp_path / "weights.bin"
    path.write_bytes(b"old")
    item = FileMetadata("https://example.invalid/model", path,
                        expected_sha256=hashlib.sha256(original).hexdigest())
    item.temp_path.write_bytes(original[:4])
    client = FileDownloader(DownloadConfig())
    try:
        client.session.get = Mock(return_value=reply(status, body, interval))
        assert client.download(item) is publish
        assert client.session.get.call_args.kwargs["headers"]["Range"] == "bytes=4-"
        assert path.read_bytes() == (original if publish else b"old")
    finally:
        client.session.close()
