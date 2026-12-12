"""Run: .venv\\Scripts\\python test_pathclear_autolabel.py"""
import numpy as np

from pathclear_autolabel import PC_ID, mask_to_polygons

# A road with a car parked inside it: the road's outline covers the car,
# so the car must come out with the higher z_order.
m = np.full((100, 100), PC_ID["Road"], np.uint8)
m[40:60, 40:60] = PC_ID["Vehicle"]
m[0:2, 0:2] = PC_ID["Person"]  # 4 px speck, below min_pixels

shapes = mask_to_polygons(m, min_pixels=50)
assert [s.label_id for s in shapes] == [PC_ID["Road"], PC_ID["Vehicle"]], shapes
assert shapes[0].z_order < shapes[1].z_order
assert all(s.type.value == "polygon" and len(s.points) >= 6 for s in shapes)
print("ok")
