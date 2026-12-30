def encode(text, instruction=None):
    body = text.split()
    if not body or (instruction is not None and not instruction.strip()):
        raise ValueError("empty record")
    prefix = ["<bos>"]
    if instruction is not None:
        prefix += ["<user>", *instruction.split(), "<assistant>"]
    suffix = body + ["<end>"]
    tokens = prefix + suffix
    reserved = {"<bos>", "<user>", "<assistant>", "<end>"}
    if any(t in reserved for t in body + (instruction or "").split()):
        raise ValueError("reserved token in content")
    # Return symbolic tokens so the two streams stay readable.
    return tokens, [None] * len(prefix) + suffix
