"""
PathClear auto-labeler for self-hosted CVAT.

Paste images into the `inbox` folder, then run this script (or double-click
run_autolabel.bat). It will:

  1. Create the "PathClear" project in CVAT with the 12 PathClear polygon labels,
     or bring an existing project's labels in line with them.
  2. Split the images in `inbox` into CVAT tasks of --per-task images each.
  3. Run Mask2Former (Mapillary Vistas, semantic) on your GPU, convert its
     65 classes to the PathClear classes, trace them into polygons, and upload
     them to each task.
  4. Move the finished images to `done/<task name>/`.

Then open http://localhost:8080 and correct the masks.

Login: set the CVAT_USER and CVAT_PASS environment variables, or the script
asks for them when it starts.

Usage:
    python pathclear_autolabel.py                      # uses ./inbox
    python pathclear_autolabel.py --inbox D:\\frames    # another folder
    python pathclear_autolabel.py --fp16               # if the GPU runs out of memory
"""
import argparse
import datetime
import getpass
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

import cvat_sdk.auto_annotation as cvataa
import cvat_sdk.models as models
from cvat_sdk import make_client
from cvat_sdk.core.proxies.tasks import ResourceType

MODEL_ID = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
PROJECT_NAME = "PathClear"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# PathClear Class Set; list index = class ID. All are CVAT polygon labels.
PATHCLEAR = [
    ("Background",      "#86704c"),
    ("Road",            "#804080"),
    ("Sidewalk",        "#f423e8"),
    ("Person",          "#dc143c"),
    ("Vehicle",         "#00008e"),
    ("Boundary",        "#be9999"),
    ("Obstacle",        "#fad200"),
    ("Vegetation",      "#6b8e23"),
    ("Stairs",          "#ff8000"),
    ("Crosswalk",       "#ffffff"),
    ("Uneven Pavement", "#00c8c8"),
]
PC_ID = {name: i for i, (name, _) in enumerate(PATHCLEAR)}
# Human-only label (class ID 255, ignored in training); the model never outputs it.
CVAT_LABELS = PATHCLEAR + [("Ignore", "#858585")]

# Mapillary Vistas class name (lowercase) -> PathClear class name.
# Anything not listed becomes Background and is reported at startup.
MAPILLARY_TO_PATHCLEAR = {
    # Road
    "road": "Road", "bike lane": "Road", "service lane": "Road",
    "parking": "Road", "lane marking - general": "Road", "rail track": "Road",
    # Sidewalk
    "sidewalk": "Sidewalk", "pedestrian area": "Sidewalk",
    "curb cut": "Sidewalk", "curb": "Sidewalk",
    # Crosswalk
    "crosswalk - plain": "Crosswalk", "lane marking - crosswalk": "Crosswalk",
    # Person (bicycles and cyclists count as pedestrians, per PathClear rule)
    "person": "Person", "bicyclist": "Person", "bicycle": "Person",
    # Vehicle (motorcycle riders go with their vehicle, per PathClear rule)
    "motorcyclist": "Vehicle", "other rider": "Vehicle",
    "bus": "Vehicle", "car": "Vehicle",
    "caravan": "Vehicle", "motorcycle": "Vehicle", "on rails": "Vehicle",
    "other vehicle": "Vehicle", "trailer": "Vehicle", "truck": "Vehicle",
    # Boundary
    "fence": "Boundary", "wall": "Boundary", "guard rail": "Boundary",
    "barrier": "Boundary",
    # Obstacle
    "pole": "Obstacle", "utility pole": "Obstacle", "street light": "Obstacle",
    "traffic sign frame": "Obstacle", "traffic light": "Obstacle",
    "traffic sign (back)": "Obstacle", "traffic sign (front)": "Obstacle",
    "trash can": "Obstacle", "bench": "Obstacle", "bike rack": "Obstacle",
    "fire hydrant": "Obstacle", "junction box": "Obstacle",
    "mailbox": "Obstacle", "phone booth": "Obstacle", "banner": "Obstacle",
    "wheeled slow": "Obstacle", "ground animal": "Obstacle",
    # Vegetation
    "vegetation": "Vegetation", "terrain": "Vegetation",
    # Uneven Pavement (tentative: surface hazards)
    "pothole": "Uneven Pavement", "manhole": "Uneven Pavement",
    "catch basin": "Uneven Pavement",
    # Explicit Background
    "sky": "Background", "building": "Background", "bridge": "Background",
    "tunnel": "Background", "mountain": "Background", "sand": "Background",
    "snow": "Background", "water": "Background", "billboard": "Background",
    "cctv camera": "Background", "bird": "Background", "boat": "Background",
    "car mount": "Background", "ego vehicle": "Background",
    "unlabeled": "Background",
}


class Mask2FormerPathClear:
    """CVAT auto-annotation function: one mask shape per PathClear class."""

    def __init__(self, fp16=False, min_pixels=50):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            print("WARNING: PyTorch cannot see your GPU. This will be very slow.\n"
                  "Reinstall PyTorch with CUDA (see step 3 of the guide).")
        else:
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        self.fp16 = fp16 and self.device == "cuda"
        self.min_pixels = min_pixels

        print("Loading Mask2Former (first run downloads ~870 MB)...")
        self.processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        self.model = (Mask2FormerForUniversalSegmentation
                      .from_pretrained(MODEL_ID).to(self.device).eval())

        self.lut = np.zeros(256, dtype=np.uint8)
        unmapped = []
        for mid, name in self.model.config.id2label.items():
            pc = MAPILLARY_TO_PATHCLEAR.get(name.strip().lower())
            if pc is None:
                unmapped.append(name)
                pc = "Background"
            self.lut[int(mid)] = PC_ID[pc]
        if unmapped:
            print("NOTE: these Mapillary classes are not in the mapping "
                  f"and become Background: {', '.join(unmapped)}")

        # Function label IDs = PathClear class IDs 0..10.
        self.spec = cvataa.DetectionFunctionSpec(labels=[
            cvataa.label_spec(name, i, type="polygon")
            for i, (name, _) in enumerate(PATHCLEAR)
        ])

    @torch.no_grad()
    def detect(self, context, image):
        img = image.convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        if self.fp16:
            with torch.autocast("cuda", dtype=torch.float16):
                out = self.model(**inputs)
            out.class_queries_logits = out.class_queries_logits.float()
            out.masks_queries_logits = out.masks_queries_logits.float()
        else:
            out = self.model(**inputs)
        seg = self.processor.post_process_semantic_segmentation(
            out, target_sizes=[img.size[::-1]])[0].cpu().numpy().astype(np.uint8)
        return mask_to_polygons(self.lut[seg], self.min_pixels)


def mask_to_polygons(pc_mask, min_pixels):
    """Trace each class region's outline into a CVAT polygon.

    Polygons can't have holes, so a region's outline also covers whatever sits
    inside it. Smaller polygons get a higher z_order, so whatever fills a hole
    is drawn (and exported) on top of the region around it.
    """
    found = []
    for class_id in np.unique(pc_mask):
        bitmap = (pc_mask == class_id).astype(np.uint8)
        contours, _ = cv2.findContours(bitmap, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            c = cv2.approxPolyDP(c, 1.0, True)
            if area < min_pixels or len(c) < 3:
                continue
            found.append((area, int(class_id), c.reshape(-1).astype(float).tolist()))
    found.sort(key=lambda f: -f[0])
    return [cvataa.polygon(class_id, points, z_order=z)
            for z, (_, class_id, points) in enumerate(found)]


def ensure_project(client):
    wanted = {name: color for name, color in CVAT_LABELS}
    for p in client.projects.list():
        if p.name == PROJECT_NAME:
            # Bring an older project's labels in line with CVAT_LABELS (adds
            # missing ones, sets color and type); extra labels are left alone.
            have = {lbl.name: lbl.id for lbl in p.get_labels()}
            p.update(models.PatchedProjectWriteRequest(labels=[
                models.PatchedLabelRequest(name=name, color=color, type="polygon",
                                           **({"id": have[name]} if name in have else {}))
                for name, color in wanted.items()]))
            return p
    print(f"Creating project '{PROJECT_NAME}' with the {len(wanted)} PathClear labels...")
    labels = [models.PatchedLabelRequest(name=name, color=color, type="polygon")
              for name, color in wanted.items()]
    return client.projects.create(
        spec=models.ProjectWriteRequest(name=PROJECT_NAME, labels=labels))


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--inbox", default=str(here / "inbox"))
    ap.add_argument("--done", default=str(here / "done"))
    ap.add_argument("--host", default="http://localhost")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--per-task", type=int, default=500,
                    help="images per CVAT task (default 500)")
    ap.add_argument("--job-size", type=int, default=100,
                    help="images per CVAT job, so teammates can split work")
    ap.add_argument("--fp16", action="store_true",
                    help="half precision: less GPU memory, slightly different masks")
    ap.add_argument("--min-pixels", type=int, default=50,
                    help="drop a class from an image if it covers fewer pixels")
    args = ap.parse_args()

    inbox, done = Path(args.inbox), Path(args.done)
    inbox.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in inbox.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print(f"No images in {inbox}. Paste your frames there and run again.")
        return

    user = os.environ.get("CVAT_USER") or input("CVAT username: ")
    password = os.environ.get("CVAT_PASS") or getpass.getpass("CVAT password: ")

    function = Mask2FormerPathClear(fp16=args.fp16, min_pixels=args.min_pixels)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    batches = [images[i:i + args.per_task]
               for i in range(0, len(images), args.per_task)]

    with make_client(args.host, port=args.port, credentials=(user, password)) as client:
        project = ensure_project(client)
        for n, batch in enumerate(batches, 1):
            name = f"autolabel-{stamp}-{n:02d}"
            print(f"\n[{n}/{len(batches)}] Creating task '{name}' "
                  f"with {len(batch)} images...")
            task = client.tasks.create_from_data(
                spec=models.TaskWriteRequest(
                    name=name, project_id=project.id, segment_size=args.job_size),
                resource_type=ResourceType.LOCAL,
                resources=[str(p) for p in batch],
                data_params={"image_quality": 95, "sorting_method": "natural"},
            )
            print(f"Task {task.id} created. Running Mask2Former...")
            cvataa.annotate_task(client, task.id, function, clear_existing=True)

            target = done / name
            target.mkdir(parents=True, exist_ok=True)
            for p in batch:
                shutil.move(str(p), str(target / p.name))
            print(f"Done: {args.host}:{args.port}/tasks/{task.id}")

    print("\nAll batches finished. Open CVAT and correct the masks.")


if __name__ == "__main__":
    sys.exit(main())
