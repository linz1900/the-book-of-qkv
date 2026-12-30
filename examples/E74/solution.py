"""Synchronized rows for multiple layers. Each entry is one scalar (K,V) pair."""
class Cache:
    def __init__(self, names, depth):
        self.ids = list(names)
        try:
            unique = set(self.ids)
        except TypeError as exc:
            raise ValueError("IDs must be hashable") from exc
        if len(unique) != len(self.ids) or type(depth) is not int or depth <= 0:
            raise ValueError("unique IDs and positive depth required")
        self.layers = [[[] for _ in self.ids] for _ in range(depth)]

    def append(self, name, pairs):
        i = self.ids.index(name)
        try:
            pairs = [tuple(pair) for pair in pairs]
        except TypeError as exc:
            raise ValueError("supply one key/value pair per layer") from exc
        if len(pairs) != len(self.layers) or any(len(x) != 2 for x in pairs):
            raise ValueError("supply one key/value pair per layer")
        for layer, pair in zip(self.layers, pairs):
            layer[i].append(pair)

    def truncate(self, name, length):
        i = self.ids.index(name)
        if type(length) is not int or not 0 <= length <= len(self.layers[0][i]):
            raise ValueError("length outside stored prefix")
        for layer in self.layers:
            del layer[i][length:]

    def reorder(self, rows):
        try:
            rows = list(rows)
        except TypeError as exc:
            raise ValueError("expected a permutation") from exc
        if any(type(i) is not int for i in rows) or sorted(rows) != list(range(len(self.ids))):
            raise ValueError("expected a permutation")
        self.ids, self.layers = ([self.ids[i] for i in rows],
                                 [[layer[i] for i in rows] for layer in self.layers])
        return self.ids, self.layers
