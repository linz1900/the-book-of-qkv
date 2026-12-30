def render(messages, generate=False):
    if not messages:
        raise ValueError("empty chat")
    stream = [("control", "bos")]
    for index, (role, message) in enumerate(messages):
        if role != ("user", "assistant")[index % 2]:
            raise ValueError("role order")
        if not message.strip():
            raise ValueError("blank turn")
        stream.append(("role", role))
        stream.extend(("text", word) for word in message.split())
        stream.append(("control", "eot"))
    if generate:
        if messages[-1][0] != "user":
            raise ValueError("expected a user prompt")
        stream.append(("role", "assistant"))
    return stream
