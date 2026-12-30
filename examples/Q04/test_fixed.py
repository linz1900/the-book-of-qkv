"""Offline regression tests. Run beside the patched solution.py."""
import errno
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import Mock, patch

import requests
import solution

FULL = b'ABCDEF'
SHA = hashlib.sha256(FULL).hexdigest()
OLD = b'old'
URL = 'https://example.invalid/weights.bin'
VALID = 'bytes 3-5/6'


def reply(status, data, interval=None, size=None, **headers):
    result = Mock()
    result.status_code = status
    result.headers = {'Content-Length': str(len(data) if size is None else size)}
    if interval is not None:
        result.headers['Content-Range'] = interval
    result.headers.update(headers)
    result.iter_content = lambda chunk_size: (data[:2], data[2:])
    return result


class ResumeTests(TestCase):
    def setUp(self):
        self.assertEqual(Path(solution.__file__).resolve(),
                         Path(__file__).resolve().with_name('solution.py'))
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)/'weights.bin'
        self.out.write_bytes(OLD)
        self.m = solution.FileMetadata(URL, self.out, expected_sha256=SHA)
        self.m.temp_path.write_bytes(b'ABC')
        self.client = solution.FileDownloader(solution.DownloadConfig())
        self.client.session.get = Mock()
        self.addCleanup(self.client.session.close)

    def run_reply(self, r, ok=False):
        self.client.session.get.return_value = r
        self.assertIs(self.client.download(self.m), ok)
        r.close.assert_called_once()
        self.assertEqual(self.out.read_bytes(), FULL if ok else OLD)
        if ok:
            self.assertFalse(self.m.temp_path.exists())
            self.assertEqual((self.m.downloaded_size, self.m.total_size), (6, 6))
        return self.client.session.get.call_args.kwargs['headers']

    def test_200_ignores_requested_range_and_replaces(self):
        headers = self.run_reply(reply(200, FULL), True)
        self.assertEqual(headers['Range'], 'bytes=3-')

    def test_200_old_unbound_partial_restarts(self):
        self.m.expected_sha256 = None
        headers = self.run_reply(reply(200, FULL), True)
        self.assertNotIn('Range', headers)

    def test_200_missing_length_with_trusted_digest(self):
        r = reply(200, FULL)
        del r.headers['Content-Length']
        self.run_reply(r, True)

    def test_200_missing_length_without_digest_is_rejected(self):
        self.m.expected_sha256 = None
        r = reply(200, b'AB')
        del r.headers['Content-Length']
        self.run_reply(r)

    def test_200_wrong_digest_same_length(self):
        self.run_reply(reply(200, b'ABCDEX'))

    def test_200_short(self):
        self.run_reply(reply(200, b'ABCD', size=6))

    def test_200_more_than_declared(self):
        self.run_reply(reply(200, FULL, size=5))

    def test_206_valid_suffix(self):
        hdr = self.run_reply(reply(206, b'DEF', VALID), True)
        self.assertEqual(hdr['Range'], 'bytes=3-')
        self.assertEqual(hdr['Accept-Encoding'], 'identity')

    def test_206_overlap(self):
        self.run_reply(reply(206, b'CDEF', 'bytes 2-5/6'))

    def test_206_gap(self):
        self.run_reply(reply(206, b'EF', 'bytes 4-5/6'))

    def test_206_missing_range(self):
        self.run_reply(reply(206, b'DEF'))

    def test_206_missing_tail(self):
        self.run_reply(reply(206, b'DE', 'bytes 3-4/6'))

    def test_206_short_body(self):
        self.run_reply(reply(206, b'DE', VALID, size=3))

    def test_206_inconsistent_headers(self):
        self.run_reply(reply(206, b'DEF', VALID, size=4))

    def test_206_corrupt_prefix(self):
        self.m.temp_path.write_bytes(b'AXC')
        self.run_reply(reply(206, b'DEF', VALID))
        self.assertFalse(self.m.temp_path.exists())
        headers = self.run_reply(reply(200, FULL), True)
        self.assertNotIn('Range', headers)

    def test_206_corrupt_suffix(self):
        self.run_reply(reply(206, b'DEX', VALID))

    def test_206_wrong_etag(self):
        self.m.etag = '"old"'
        self.m.expected_sha256 = None
        hdr = self.run_reply(reply(206, b'DEF', VALID, ETag='"new"'))
        self.assertEqual(hdr['If-Range'], '"old"')

    def test_206_interrupted_then_matching_strong_etag(self):
        self.m.expected_sha256 = None
        first = reply(200, FULL, ETag='"v1"')
        def interrupted(chunk_size):
            yield b'ABC'
            raise requests.exceptions.Timeout('interrupted')
        first.iter_content = interrupted
        self.run_reply(first)
        self.assertEqual(self.m.temp_path.read_bytes(), b'ABC')
        hdr = self.run_reply(reply(206, b'DEF', VALID, ETag='"v1"'), True)
        self.assertEqual(hdr['If-Range'], '"v1"')

    def test_206_encoded_range(self):
        self.run_reply(reply(206, b'DEF', VALID, **{'Content-Encoding':'gzip'}))

    def test_416_complete_verified_temp(self):
        self.m.temp_path.write_bytes(FULL)
        self.run_reply(reply(416, b'', 'bytes */6'), True)

    def test_416_same_size_corrupt(self):
        self.m.temp_path.write_bytes(b'ABCDEZ')
        self.run_reply(reply(416, b'', 'bytes */6'))

    def test_416_different_size(self):
        self.run_reply(reply(416, b'', 'bytes */6'))

    def test_416_length_without_digest(self):
        self.m.temp_path.write_bytes(FULL)
        self.m.expected_sha256 = None
        self.m.etag = '"v1"'
        self.run_reply(reply(416, b'', 'bytes */6', ETag='"v1"'))

    def test_same_length_old_cache_still_checked(self):
        self.m.total_size = 6
        self.out.write_bytes(b'OLDOLD')
        self.run_reply(reply(200, FULL), True)

    def test_disk_error_does_not_publish(self):
        self.client.session.get.return_value = reply(200, FULL)
        with patch('solution.os.replace', side_effect=OSError("disk error")):
            with self.assertRaises(OSError):
                self.client.download(self.m)
        self.assertEqual(self.out.read_bytes(), OLD)

    def test_unknown_size_verified_cache_skips_get(self):
        self.out.write_bytes(FULL)
        self.assertEqual(self.m.total_size, 0)
        self.assertTrue(self.m.is_complete)
        self.assertTrue(self.client.download(self.m))
        self.client.session.get.assert_not_called()
        self.assertEqual((self.m.total_size, self.m.downloaded_size), (6, 6))
        self.assertEqual(self.out.read_bytes(), FULL)

    def test_unknown_size_same_length_corruption_redownloads(self):
        self.m.temp_path.unlink()
        self.out.write_bytes(b'ABCDEX')
        self.assertEqual(self.m.total_size, 0)
        self.assertFalse(self.m.is_complete)
        headers = self.run_reply(reply(200, FULL), True)
        self.client.session.get.assert_called_once()
        self.assertNotIn('Range', headers)

    def test_disk_full_during_second_write_preserves_published_file(self):
        response = reply(200, FULL)
        self.client.session.get.return_value = response
        original_open = Path.open
        def fake_open(path, mode='r', *args, **kwargs):
            real = original_open(path, mode, *args, **kwargs)
            if path != self.m.temp_path or mode != 'wb':
                return real
            class FullDisk:
                def __enter__(self):
                    return self
                def __exit__(self, exc_type, value, tb):
                    real.close()
                def tell(self):
                    return real.tell()
                def write(self, data):
                    if real.tell() > 0:
                        raise OSError(errno.ENOSPC, 'No space left on device')
                    return real.write(data)
            return FullDisk()
        with patch.object(Path, 'open', fake_open), patch('solution.os.replace') as publish:
            with self.assertRaises(OSError) as caught:
                self.client.download(self.m)
            publish.assert_not_called()
        self.assertEqual(caught.exception.errno, errno.ENOSPC)
        self.assertEqual(self.out.read_bytes(), OLD)
        self.assertEqual(self.m.temp_path.read_bytes(), FULL[:2])
        response.close.assert_called_once()

    def test_public_api_explicit_files_and_verified_cache_are_offline(self):
        path = self.out.parent / 'org--model' / 'rev1' / 'sub' / 'weights.bin'
        path.parent.mkdir(parents=True)
        path.write_bytes(FULL)
        name = 'sub/weights.bin'
        with patch('solution.requests.get') as discovery, patch.object(
                requests.Session, 'get') as fetch:
            paths = solution.download_model(
                'org/model', revision='rev1', cache_dir=str(self.out.parent),
                files=[name], checksums={name: SHA}, max_retries=1)
            discovery.assert_not_called()
            fetch.assert_not_called()
        self.assertEqual(paths, {name: path})

    def test_manifest_is_used_by_model_api(self):
        cfg = solution.DownloadConfig(max_retries=1)
        model = solution.ModelDownloader(str(self.out.parent), [URL], cfg)
        self.addCleanup(model.downloader.session.close)
        model.downloader.session.get = Mock(return_value=reply(200,b'ABCDEZ'))
        with self.assertRaises(ValueError):
            model.download_model('unit', files=['x'], checksums={})
        model.downloader.session.get.assert_not_called()
        with self.assertRaises(RuntimeError):
            model.download_model('unit', files=['x'], checksums={'x':SHA})
        self.assertFalse((self.out.parent/'unit/main/x').exists())


if __name__ == '__main__':
    main(verbosity=2)
