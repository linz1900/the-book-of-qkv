from unittest.mock import Mock
from hashlib import sha256
from solution import DownloadConfig, FileMetadata, FileDownloader


def test_resume_partial_download(tmp_path):
    # Total length is discovered from the 206 Content-Range response.
    _validated_resume(tmp_path, b"12345", b"67890", known_size=0)


def test_resume_from_partial_file(tmp_path):
    _validated_resume(tmp_path, b"A"*50, b"B"*50, known_size=100)


def _validated_resume(tmp_path, prefix, suffix, known_size):
    full=prefix+suffix
    m=FileMetadata("https://example.invalid/file",tmp_path/"partial.bin",
                   expected_sha256=sha256(full).hexdigest(),total_size=known_size)
    m.temp_path.write_bytes(prefix)
    c=FileDownloader(DownloadConfig())
    reply=Mock(status_code=206,headers={"Content-Length":str(len(suffix)),
        "Content-Range":f"bytes {len(prefix)}-{len(full)-1}/{len(full)}"})
    reply.iter_content=lambda chunk_size: [suffix]
    c.session.get=Mock(return_value=reply)
    assert c.download(m)
    assert c.session.get.call_args.kwargs["headers"]["Range"]==f"bytes={len(prefix)}-"
    assert m.local_path.read_bytes()==full
    assert m.downloaded_size == m.total_size == len(full)
    assert not m.temp_path.exists()

def test_large_file_download(tmp_path):
    chunk_size=8192
    total=10*1024*1024
    def chunk_generator(chunk_size):
        for _ in range(total//chunk_size):
            yield b"X"*chunk_size
    reply=Mock(status_code=200,headers={"Content-Length":str(total)})
    reply.iter_content=chunk_generator
    m=FileMetadata("https://example.invalid/large",tmp_path/"large.bin")
    c=FileDownloader(DownloadConfig(chunk_size=chunk_size))
    c.session.get=Mock(return_value=reply)
    assert c.download(m) and m.local_path.stat().st_size==total
