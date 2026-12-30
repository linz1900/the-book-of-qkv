from sklearn.metrics import confusion_matrix


def evaluate(y, pred):
    if not len(y) or len(y) != len(pred):
        raise ValueError("empty or misaligned batch")
    if not (set(y) | set(pred)) <= {0, 1}:
        raise ValueError("expected binary labels")
    cm = confusion_matrix(y, pred, labels=[0, 1])
    (tn, fp), (fn, tp) = cm.tolist()
    accuracy = (tn + tp) / len(y)
    recall = tp / (tp + fn) if tp + fn else None
    return cm.tolist(), accuracy, recall
