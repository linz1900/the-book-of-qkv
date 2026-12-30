import codecs


def decode_stream(chunks, errors="strict"):
    decoder = codecs.getincrementaldecoder("utf-8")(errors=errors)
    for chunk in chunks:
        piece = decoder.decode(chunk, final=False)
        if piece:
            yield piece
    tail = decoder.decode(b"", final=True)
    if tail:
        yield tail
