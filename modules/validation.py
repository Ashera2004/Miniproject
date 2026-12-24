

def validate(x):
    """Returns (rule, status) pairs: Pass, Fail or Skipped."""
    s, t, tot, items = x["subtotal"], x["tax"], x["total"], x["items"]
    ok = lambda c: "Pass" if c else "Fail"
    return [
        ("Total is present", ok(tot is not None)),
        ("Items add up to subtotal",
         ok(abs(sum(a for *_, a in items) - s) <= 1) if items and s is not None else "Skipped"),
        ("Subtotal + tax = total",
         ok(abs(s + (t or 0) - tot) <= 1) if s is not None and tot is not None else "Skipped"),
        ("Quantities and prices are positive",
         ok(all(q > 0 and a > 0 for _, q, a in items)) if items else "Skipped"),
    ]
