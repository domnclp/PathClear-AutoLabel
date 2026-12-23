"""Run: .venv\\Scripts\\python test_pathclear_autolabel.py"""
import numpy as np
from cvat_sdk.masks import encode_mask

from pathclear_autolabel import PC_ID, add_stairs, mask_to_brush, straighten

# A road with a car parked inside it, plus a speck below min_pixels.
m = np.full((100, 100), PC_ID["Road"], np.uint8)
m[40:60, 40:60] = PC_ID["Vehicle"]
m[0:2, 0:2] = PC_ID["Person"]  # 4 px speck, below min_pixels

shapes = mask_to_brush(m, min_pixels=50)
assert [s.label_id for s in shapes] == [PC_ID["Road"], PC_ID["Vehicle"]], shapes
assert all(s.type.value == "mask" for s in shapes)
# Pixel-exact: the road mask has a hole where the car is.
assert list(shapes[0].points) == encode_mask(m == PC_ID["Road"])

# Straighten: fence | sidewalk | road, sidewalk edges slanting toward the horizon.
S, R, B, V, P = (PC_ID[n] for n in ("Sidewalk", "Road", "Boundary", "Vegetation", "Person"))
H = W = 200
y, x = np.mgrid[0:H, 0:W]
left, right = np.rint(100 - 0.3 * y).astype(int), np.rint(120 + 0.3 * y).astype(int)
m = np.where(x < left, B, np.where(x <= right, S, R)).astype(np.uint8)
m[(y >= 100) & (y < 110) & (x >= left) & (x < left + 6)] = V       # weed poking in
m[(y >= 150) & (y < 158) & (x >= left - 6) & (x < left)] = S        # sidewalk bulging into fence
m[(y >= 60) & (y < 90) & (abs(x - left) < 10)] = P                  # person on the edge
m[(y >= 30) & (y < 40) & (x > right) & (x <= right + 5)] = S        # bulge into the road
out = straighten(m)
assert (out[m == P] == P).all()                                      # people stay on top
assert (out[(y >= 100) & (y < 110) & (x > left) & (x <= right)] == S).all()  # weed -> sidewalk (±1 px rounding)
assert (out[(x < left - 1) & (m != P)] == B).all()                  # bulge -> fence again
assert (out[x > right + 1] == R).all()                              # curb is one straight line
assert (out[(x > left + 1) & (x < right - 1) & (m != P)] == S).all()

# A curving edge is left wavy.
curve = np.rint(40 + 0.006 * (y - 100) ** 2).astype(int)
m = np.where(x < curve, B, S).astype(np.uint8)
assert (straighten(m) == m).all()

# Crosswalk: all 4 edges straight, top edge bump removed, road around it.
C = PC_ID["Crosswalk"]
m = np.full((H, W), R, np.uint8)
m[(y >= 80) & (y < 120) & (x >= 20) & (x < 180)] = C
m[(y >= 74) & (y < 80) & (x >= 50) & (x < 70)] = C                  # bump on the top edge
out = straighten(m)
assert (out[y < 79] == R).all() and (out[(y >= 81) & (y < 119) & (x >= 21) & (x < 179)] == C).all()

# Stairs: a blob over Building/Background is kept, one over a wall (Boundary) dropped.
BG, ST = PC_ID["Background"], PC_ID["Stairs"]
m = np.full((100, 100), BG, np.uint8)
m[60:80, 50:100] = B                                                # low wall on the right
st = np.zeros_like(m, bool)
st[10:30, 10:30] = True                                             # real steps
st[55:80, 50:100] = True                                            # wall misread as steps (80% Boundary)
add_stairs(m, st)
assert (m[10:30, 10:30] == ST).all() and not (m[50:100, 50:100] == ST).any()
print("ok")
