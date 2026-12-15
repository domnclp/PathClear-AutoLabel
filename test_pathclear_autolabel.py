"""Run: .venv\\Scripts\\python test_pathclear_autolabel.py"""
import numpy as np
from cvat_sdk.masks import encode_mask

from pathclear_autolabel import PC_ID, mask_to_brush

# A road with a car parked inside it, plus a speck below min_pixels.
m = np.full((100, 100), PC_ID["Road"], np.uint8)
m[40:60, 40:60] = PC_ID["Vehicle"]
m[0:2, 0:2] = PC_ID["Person"]  # 4 px speck, below min_pixels

shapes = mask_to_brush(m, min_pixels=50)
assert [s.label_id for s in shapes] == [PC_ID["Road"], PC_ID["Vehicle"]], shapes
assert all(s.type.value == "mask" for s in shapes)
# Pixel-exact: the road mask has a hole where the car is.
assert list(shapes[0].points) == encode_mask(m == PC_ID["Road"])
print("ok")
