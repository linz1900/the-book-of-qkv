def pair(prompts, answers, prompt_id, order, click):
    if len(order) != 2 or click not in ("left", "right"):
        raise ValueError("need a strict two-way vote")
    records = [answers[key] for key in order]
    if any(q != prompt_id for q, _ in records):
        raise ValueError("mixed prompts")
    left, right = (text for _, text in records)
    if left == right:
        raise ValueError("identical texts")
    win, lose = (left, right) if click == "left" else (right, left)
    return dict(prompt=prompts[prompt_id], chosen=win, rejected=lose)
