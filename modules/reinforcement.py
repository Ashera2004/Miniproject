import os, pickle
import numpy as np
from PIL import Image, ImageFilter
from .extraction import extract
from .validation import validate
from .robustness import wrong_fields
from .samples import make_document


ACTIONS = ["Accept", "Reprocess", "Flag for review"]

def features(x):
    fails = sum(s == "Fail" for _, s in validate(x))
    skips = sum(s == "Skipped" for _, s in validate(x))
    return np.array([1.0, x["confidence"] / 100, fails, skips])

def degrade(img, r):
    a = np.array(img.filter(ImageFilter.GaussianBlur(float(r.uniform(0, 1.8)))), float)
    a += r.normal(0, r.uniform(0, 45), a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

def train_bandit(n=60, seed=0, cache=None):
    """Epsilon-greedy linear contextual bandit on synthetic documents."""
    r = np.random.default_rng(seed)
    data = []
    if cache and os.path.exists(cache):
        data = pickle.load(open(cache, "rb"))
    for i in range(n):
        img, truth = make_document(1000 + i)
        img = degrade(img, r)
        if i < len(data):
            continue
        first, second = extract(img), extract(img, strong=True)
        reward = [1 if not wrong_fields(first, truth) else -1,
                  0.8 if not wrong_fields(second, truth) else -1.2,  # costs 0.2
                  0.3]                                             # manual review
        data.append((features(first), reward))
        if cache:
            pickle.dump(data, open(cache, "wb"))
    A = [np.eye(4) for _ in ACTIONS]
    b = [np.zeros(4) for _ in ACTIONS]
    weights = lambda: np.array([np.linalg.solve(A[k], b[k]) for k in range(3)])
    for step in range(3000):
        f, reward = data[r.integers(len(data))]
        k = int(r.integers(3)) if r.random() < max(0.05, 1 - step / 1500) else int(np.argmax(weights() @ f))
        A[k] += np.outer(f, f)
        b[k] += reward[k] * f
    return weights()

def decide(w, x):
    return ACTIONS[int(np.argmax(w @ features(x)))]
