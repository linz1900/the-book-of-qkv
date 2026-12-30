import torch


class InferenceAdapter:
    def __init__(self, w, a, b, scale):
        self.w, self.a, self.b = [t.detach().clone() for t in (w, a, b)]
        self.scale = scale
        self.merged = None

    def merge(self):
        if self.merged is None:
            self.merged = self.w + self.scale * (self.b @ self.a)

    def unmerge(self):
        self.merged = None

    def __call__(self, x):
        if self.merged is not None:
            return x @ self.merged.T
        return x @ self.w.T + self.scale * ((x @ self.a.T) @ self.b.T)
