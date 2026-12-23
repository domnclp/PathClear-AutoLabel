"""
PathClear auto-labeler for self-hosted CVAT.

Paste images into the `inbox` folder, then run this script (or double-click
run_autolabel.bat). It will:

  1. Create the "PathClear" project in CVAT with the 12 PathClear labels (type
     "any": brush, polygon or any tool),
     or bring an existing project's labels in line with them.
  2. Split the images in `inbox` into CVAT tasks of --per-task images each.
  3. Run Mask2Former (Mapillary Vistas, semantic) on your GPU, convert its
     65 classes to the PathClear classes, straighten the edges of Road,
     Sidewalk and Crosswalk (see straighten(); --no-straighten turns it off),
     and upload one brush mask per class to each task. A second Mask2Former
     (ADE20K) adds Stairs, which Mapillary has no class for.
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

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

import cvat_sdk.auto_annotation as cvataa
import cvat_sdk.models as models
from cvat_sdk import make_client
from cvat_sdk.core.proxies.tasks import ResourceType
from cvat_sdk.masks import encode_mask

MODEL_ID = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
# Second pass for Stairs only: ADE20K has stairs classes, Mapillary has none.
ADE_MODEL_ID = "facebook/mask2former-swin-large-ade-semantic"
ADE_STAIRS = {"stairs", "stairway", "step", "escalator"}
PROJECT_NAME = "PathClear"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# PathClear Class Set; list index = class ID. CVAT labels are type "any" so
# annotators can add polygons (or any tool) on top of the brush pre-labels.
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

# Edge straightening (straighten()). Priority order: a later class owns the
# line where it touches an earlier one (sidewalk sets the curb, crosswalk wins over road).
STRAIGHT = ["Road", "Sidewalk", "Crosswalk"]
ON_TOP = [PC_ID[n] for n in ("Person", "Vehicle", "Obstacle", "Uneven Pavement", "Stairs")]
FILLABLE = [PC_ID[n] for n in ("Background", "Vegetation", "Boundary")]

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

    def __init__(self, fp16=False, min_pixels=50, straighten=True):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            print("WARNING: PyTorch cannot see your GPU. This will be very slow.\n"
                  "Reinstall PyTorch with CUDA (see step 3 of the guide).")
        else:
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        self.fp16 = fp16 and self.device == "cuda"
        self.min_pixels = min_pixels
        self.straighten = straighten

        print("Loading Mask2Former (first run downloads 2 x ~870 MB)...")
        self.processor, self.model = self._load(MODEL_ID)
        self.ade_processor, self.ade_model = self._load(ADE_MODEL_ID)
        self.stairs_ids = [int(i) for i, name in self.ade_model.config.id2label.items()
                           if name.strip().lower() in ADE_STAIRS]
        if not self.stairs_ids:
            raise RuntimeError(f"{ADE_MODEL_ID} has none of the classes {ADE_STAIRS}")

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
            cvataa.label_spec(name, i, type="mask")
            for i, (name, _) in enumerate(PATHCLEAR)
        ])

    def _load(self, model_id):
        return (AutoImageProcessor.from_pretrained(model_id),
                Mask2FormerForUniversalSegmentation
                .from_pretrained(model_id).to(self.device).eval())

    @torch.no_grad()
    def detect(self, context, image):
        img = image.convert("RGB")
        pc = self.lut[self._segment(self.processor, self.model, img)]
        ade = self._segment(self.ade_processor, self.ade_model, img)
        # Before straighten(): Stairs is ON_TOP, so straightening leaves it alone.
        add_stairs(pc, np.isin(ade, self.stairs_ids))
        return mask_to_brush(straighten(pc) if self.straighten else pc, self.min_pixels)

    def _segment(self, processor, model, img):
        # The checkpoint's default squashes every image to 384x384 and misses
        # cars and poles; run at native size, keeping aspect, capped for big frames.
        size = {"shortest_edge": min(min(img.size), 1024), "longest_edge": 2048}
        inputs = processor(images=img, size=size, return_tensors="pt").to(self.device)
        if self.fp16:
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(**inputs)
            out.class_queries_logits = out.class_queries_logits.float()
            out.masks_queries_logits = out.masks_queries_logits.float()
        else:
            out = model(**inputs)
        return processor.post_process_semantic_segmentation(
            out, target_sizes=[img.size[::-1]])[0].cpu().numpy().astype(np.uint8)


def add_stairs(pc, stairs, max_boundary=0.5):
    """Paint ADE20K's stairs into pc, in place.

    ADE20K mistakes low walls and ledges along a sidewalk for steps; Mapillary
    calls those Wall/Fence/Guard Rail (Boundary). Real stairs come out as
    Building or Pedestrian Area. So a stairs blob that Mapillary sees as mostly
    Boundary is dropped.
    """
    blobs, n = ndimage.label(stairs)
    if n:
        wall = ndimage.mean(pc == PC_ID["Boundary"], blobs, np.arange(1, n + 1))
        stairs = np.isin(blobs, np.flatnonzero(np.asarray(wall) < max_boundary) + 1)
    pc[stairs] = PC_ID["Stairs"]


def straighten(pc, tol_frac=0.01, min_frac=0.10, gap_frac=0.04):
    """Real sidewalks, roads and crosswalks have straight edges; the model's are wavy.

    Road and Sidewalk get straight left/right sides (the far end stays as drawn),
    Crosswalk all 4 edges. An edge stays wavy if it is shorter than min_frac of the
    image height or strays more than tol_frac of the image width from its line.
    A row whose edge is more than gap_frac of the width off the line keeps its
    wavy edge: there the edge turned a corner or hit something, it isn't a bump.
    """
    h, w = pc.shape
    lim = dict(tol=tol_frac * w, min_len=max(2, int(min_frac * h)), max_gap=gap_frac * w)
    out = pc
    for i, name in enumerate(STRAIGHT):
        c = PC_ID[name]
        owners = [PC_ID[n] for n in STRAIGHT[i + 1:]]
        fill = FILLABLE + [PC_ID[n] for n in STRAIGHT[:i]]
        out = _straighten_sides(out, c, owners, fill, **lim)
        if name == "Crosswalk":  # top/bottom edges are the left/right of the transpose
            out = _straighten_sides(out.T, c, owners, fill, **lim).T
    return np.ascontiguousarray(out)


def _straighten_sides(m, c, owners, fill, tol, min_len, max_gap):
    """Straighten the left and right edge of every region of class c in m."""
    m = m.copy()
    w = m.shape[1]
    labels, _ = ndimage.label(m == c)
    # Edge points next to these are hidden by something on top, or set by another class.
    hidden = np.isin(m, ON_TOP + owners)
    cols = np.arange(w)
    strays = np.zeros(m.shape, bool)
    for k, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is None or sl[0].stop - sl[0].start < min_len:
            continue
        rows = np.arange(sl[0].start, sl[0].stop)
        comp = labels[rows] == k
        on = comp.any(1)
        rows, comp = rows[on], comp[on]
        left = comp.argmax(1)
        right = w - 1 - comp[:, ::-1].argmax(1)
        ok_l = (left > 0) & ~hidden[rows, np.maximum(left - 1, 0)]
        ok_r = (right < w - 1) & ~hidden[rows, np.minimum(right + 1, w - 1)]
        lo = _fit_edge(rows, left, ok_l, tol, min_len, max_gap)
        hi = _fit_edge(rows, right, ok_r, tol, min_len, max_gap)
        crossed = lo > hi  # past where the two lines meet: keep the model's row
        lo, hi = np.where(crossed, left, lo), np.where(crossed, right, hi)
        if (lo == left).all() and (hi == right).all():
            continue
        L, R, lo, hi = left[:, None], right[:, None], lo[:, None], hi[:, None]
        # Only the strip between the wavy edge and the line changes.
        gap = ((cols >= lo) & (cols < L)) | ((cols > R) & (cols <= hi))
        block = m[rows]
        block[gap & np.isin(block, fill)] = c
        m[rows] = block
        strays[rows] |= comp & ((cols < lo) | (cols > hi))
    # Class pixels outside a line take the class of the nearest other pixel,
    # never one of the things standing on top (that would fatten a pole).
    keep = ~strays & (m != c) & ~np.isin(m, ON_TOP)
    if strays.any() and keep.any():
        iy, ix = ndimage.distance_transform_edt(~keep, return_distances=False, return_indices=True)
        m[strays] = m[iy[strays], ix[strays]]
    return m


def _fit_edge(rows, xs, ok, tol, min_len, max_gap):
    """Per row: x of the straight line through the edge, or the wavy x where it doesn't apply."""
    y, x = rows[ok], xs[ok]
    if len(y) < min_len:
        return xs
    a, b = np.polyfit(y, x, 1)
    r = np.abs(a * y + b - x)
    good = r <= np.quantile(r, 0.8)
    a, b = np.polyfit(y[good], x[good], 1)  # refit without the worst 20%: bumps, not the edge
    # A few bumps are fine; if most of the edge strays, it really is curved.
    if np.quantile(np.abs(a * y + b - x), 0.8) > tol:
        return xs
    line = np.rint(a * rows + b).astype(int)
    # Only where the edge was seen, and (unless something stands on it) near the line.
    use = (rows >= y.min()) & (rows <= y.max()) & (~ok | (np.abs(line - xs) <= max_gap))
    return np.where(use, line, xs)


def mask_to_brush(pc_mask, min_pixels):
    """One CVAT brush mask per class, pixel-exact: no outline tracing, no overlaps."""
    return [cvataa.mask(int(class_id), encode_mask(pc_mask == class_id))
            for class_id in np.unique(pc_mask)
            if np.count_nonzero(pc_mask == class_id) >= min_pixels]


def ensure_project(client):
    wanted = {name: color for name, color in CVAT_LABELS}
    for p in client.projects.list():
        if p.name == PROJECT_NAME:
            # Bring an older project's labels in line with CVAT_LABELS (adds
            # missing ones, sets color and type); extra labels are left alone.
            have = {lbl.name: lbl.id for lbl in p.get_labels()}
            p.update(models.PatchedProjectWriteRequest(labels=[
                models.PatchedLabelRequest(name=name, color=color, type="any",
                                           **({"id": have[name]} if name in have else {}))
                for name, color in wanted.items()]))
            return p
    print(f"Creating project '{PROJECT_NAME}' with the {len(wanted)} PathClear labels...")
    labels = [models.PatchedLabelRequest(name=name, color=color, type="any")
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
    ap.add_argument("--no-straighten", action="store_true",
                    help="keep the model's wavy road/sidewalk/crosswalk edges")
    args = ap.parse_args()

    inbox, done = Path(args.inbox), Path(args.done)
    inbox.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in inbox.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print(f"No images in {inbox}. Paste your frames there and run again.")
        return

    user = os.environ.get("CVAT_USER") or input("CVAT username: ")
    password = os.environ.get("CVAT_PASS") or getpass.getpass("CVAT password: ")

    function = Mask2FormerPathClear(fp16=args.fp16, min_pixels=args.min_pixels,
                                    straighten=not args.no_straighten)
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
