"""Run: .venv\\Scripts\\python test_split_images.py"""
from split_images import split

for n in (0, 1, 7, 100, 500):
    parts = split(range(n), [60, 30, 10])
    assert sorted(x for p in parts for x in p) == list(range(n)), n  # no loss, no dupes
assert [len(p) for p in split(range(100), [60, 30, 10])] == [60, 30, 10]
assert [len(p) for p in split(range(500), [60, 30, 10])] == [300, 150, 50]
assert split(range(50), [60, 30, 10]) == split(range(50), [60, 30, 10])  # same seed, same split
print("ok")
