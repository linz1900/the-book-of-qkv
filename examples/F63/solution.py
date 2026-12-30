import re


def segment(text):
    # A toy lexicon with one city name. Retain every separator.
    pieces = re.findall(r"北京|[A-Za-z]+|\s+|.", text)
    return pieces, list(text), list(text.encode("utf-8"))
