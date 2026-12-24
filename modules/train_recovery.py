"""Run from the project folder: python -m modules.train_recovery"""
import numpy as np
from . import recovery as R

def build(start, n, seed):
    r = np.random.default_rng(seed)
    rows = []
    for i in range(start, start + n):
        img, truth = R.make_document(i)
        adv = R.perturb(img, int(r.integers(60, 141)), r)
        rows.append((adv, truth, [R.accuracy(R.extract(R.apply(adv, a)), truth) for a in R.ACTIONS]))
    return rows

if __name__ == "__main__":
    train = build(2000, 30, 0)
    w = R.train([(R.features(a), s) for a, _, s in train])
    np.save(R.POLICY, w)
    test = build(3000, 20, 1)
    scores = np.array([s for *_, s in test])
    for name, value in zip(R.ACTIONS, scores.mean(0)):
        print(f"always {name}: {value:.1%}")
    pick = [s[int(np.argmax(w @ R.features(a)))] for a, _, s in test]
    print(f"RL first choice: {np.mean(pick):.1%}")
    res = [(R.recover(a, w), t) for a, t, _ in test]
    print(f"RL + constraints: {np.mean([R.accuracy(x[1], t) for x, t in res]):.1%}")
    ok = [(x, t) for x, t in res if x[2]]
    print(f"passed rules: {len(ok)}/20, of which wrong: {sum(R.accuracy(x[1], t) < 1 for x, t in ok)}")
