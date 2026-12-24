"""RL recovery: a contextual bandit ranks image clean-up actions; semantic rules verify."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from .extraction import extract
from .validation import validate
from .samples import make_document

POLICY = Path(__file__).with_name("recovery_policy.npy")
ACTIONS = {
    "No change": lambda g: g,
    "Median 3x3": lambda g: g.filter(ImageFilter.MedianFilter(3)),
    "Median 5x5": lambda g: g.filter(ImageFilter.MedianFilter(5)),
    "Threshold 128": lambda g: g.point(lambda p: 255 if p > 128 else 0),
    "Threshold 90": lambda g: g.point(lambda p: 255 if p > 90 else 0),
    "Gaussian blur": lambda g: g.filter(ImageFilter.GaussianBlur(1)),
}

def features(img):
    a = np.array(img.convert("L"), float) / 255
    share = lambda lo, hi: float(((a >= lo) & (a < hi)).mean()) * 10
    return np.array([1.0, share(0, .2), share(.2, .5), share(.5, .8), share(.8, .97)])

def apply(img, name):
    return ACTIONS[name](img.convert("L"))

def recover(img, w=None):
    """Try actions in policy order until every rule passes. Needs no ground truth."""
    w = np.load(POLICY) if w is None else w
    order = np.argsort(w @ features(img))[::-1]
    names = list(ACTIONS)
    tried = []
    for k in order[:4]:
        out = extract(apply(img, names[k]))
        tried.append((names[k], out))
        if all(status == "Pass" for _, status in validate(out)):
            return names[k], out, True, len(tried)
    return tried[0][0], tried[0][1], False, len(tried)

def perturb(img, eps, r):
    base = np.array(img.convert("L"), np.int16)
    a = base.copy()
    for _ in range(int(r.integers(40, 200))):
        y, x = r.integers(0, a.shape[0] - 8), r.integers(0, a.shape[1] - 8)
        a[y:y+8, x:x+8] = base[y:y+8, x:x+8] + r.choice([-eps, eps])
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

def accuracy(out, truth):
    """Share of correct values: subtotal, tax, total and each line amount."""
    got = [a for *_, a in out["items"]]
    hits = [out[k] == truth[k] for k in ("subtotal", "tax", "total")]
    hits += [i < len(got) and got[i] == a for i, (*_, a) in enumerate(truth["items"])]
    return float(np.mean(hits))

def train(data, steps=3000, seed=0):
    """data: list of (features, reward per action). Only the chosen action is updated."""
    r = np.random.default_rng(seed)
    n, d = len(ACTIONS), len(data[0][0])
    A, b = [np.eye(d) for _ in range(n)], [np.zeros(d) for _ in range(n)]
    w = np.zeros((n, d))
    for step in range(steps):
        f, reward = data[r.integers(len(data))]
        explore = r.random() < max(0.05, 1 - step / (steps / 2))
        k = int(r.integers(n)) if explore else int(np.argmax(w @ f))
        A[k] += np.outer(f, f)
        b[k] += reward[k] * f
        w[k] = np.linalg.solve(A[k], b[k])
    return w
