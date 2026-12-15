"""Run: .venv\\Scripts\\python test_select_images.py"""
import numpy as np
from PIL import Image, ImageFilter

from select_images import farthest_points, quality

# Three near-duplicates of scene A and one each of B and C: picking 3 must
# take one A, plus B and C, never two A's.
f = np.array([[1, 0, 0], [0.99, 0.01, 0], [0.98, 0.02, 0], [0, 1, 0], [0, 0, 1]], float)
picked = farthest_points(f, 3)
assert sorted(picked) == [0, 3, 4], picked
assert farthest_points(f, 10) == [0, 1, 2, 3, 4]

# A blurred copy scores less sharp; a black frame is badly exposed.
rng = np.random.default_rng(0)
sharp = Image.fromarray(rng.integers(0, 256, (240, 320), np.uint8)).convert("RGB")
assert quality(sharp)[1] > quality(sharp.filter(ImageFilter.GaussianBlur(4)))[1]
assert quality(Image.new("RGB", (320, 240)))[0]

# A sharp but mostly plain frame (one crisp box on a wall) beats a smeared
# busy one (blurred noise), which the old Laplacian-variance score got wrong.
wall = Image.new("RGB", (640, 320), (120, 120, 120))
wall.paste((200, 200, 200), (200, 100, 440, 220))
busy = Image.fromarray(rng.integers(0, 256, (320, 640), np.uint8)).convert("RGB")
assert quality(wall)[1] > quality(busy.filter(ImageFilter.GaussianBlur(3)))[1]
assert not quality(sharp)[0]
print("ok")
