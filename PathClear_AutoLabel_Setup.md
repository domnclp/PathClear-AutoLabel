# PathClear Auto-Labeling Setup — Self-Hosted CVAT + Mask2Former (Mapillary Vistas) on a Local GPU

**Prepared:** 12 December 2026
**Owner:** Angel Dominic P. Lopez (PathClear thesis team, TIP Quezon City)
**Target machine:** Windows laptop, ASUS TUF F17 (2022), NVIDIA RTX 3060 Laptop GPU with 6 GB VRAM
**Target repo:** `C:\Users\ALLAN\dev\PathClear-Model-Pipeline`

---

## 0. How to use this file (instructions for Claude Code)

This file is a complete brief. It is meant to be opened in Claude Code inside the `PathClear-Model-Pipeline` repo so Claude Code can set up the auto-labeling pipeline on Angel's Windows laptop.

Claude Code should:

1. Read this whole file before doing anything.
2. Work through Section 6 (Installation) in order. Each step has a **Check** command and the expected result. Do not move to the next step until the check passes.
3. Stop and ask Angel at every step marked **[ANGEL ONLY]**. These need administrator rights, a restart, a GUI installer, or a password that Angel must type himself.
4. Never write the CVAT password into any file, commit, or command history. The script reads it from environment variables or asks for it at runtime.
5. Create the files in Appendix A, B and C exactly as given, at the paths in Section 5.
6. Never commit images, `inbox/`, `done/`, `.venv/`, or model weights to git.
7. After setup, run the 20-image smoke test in Section 8 and report the results: seconds per image, GPU used, and any errors.

---

## 1. Project context

### 1.1 What PathClear is

PathClear is an undergraduate capstone thesis (CS 307 – Thesis 1, College of Computer Studies, Technological Institute of the Philippines – Quezon City). Its full title is *"PathClear: An Intelligent Multimodal Eyewear-Based Wearable System for Outdoor Mobility Assistance of Visually Impaired Individuals."*

- **Hardware:** smart glasses with an ESP32-CAM camera (NoIR, with an 850 nm IR illuminator), a VL53L1X time-of-flight distance sensor, and a BH1750 light sensor.
- **Phone app:** a Flutter Android app that runs **Fast-SCNN**, a small, fast semantic segmentation model, through TensorFlow Lite. It also runs **FOMO** object detection with 3 classes (Person, Vehicle, Obstacle).
- **Camera frames:** captured at **800×400** pixels on Philippine streets. The frames are often blurry and low-quality compared with phone or dashcam photos.

### 1.2 What this pipeline is for

Fast-SCNN needs a custom training dataset of **semantic segmentation masks**. In such a mask, every pixel of every image is assigned exactly one class. The team plans to label **3,000–5,000 images**.

Drawing these masks by hand in CVAT is too slow. This pipeline **pre-labels** the images automatically: a large pretrained model (Mask2Former) draws the masks first, and humans only correct its mistakes in CVAT.

Mask2Former is used **only on the laptop, for labeling**. It is far too large for the phone. Fast-SCNN, trained on the corrected labels, is still the model that runs in PathClear.

### 1.3 The PathClear Class Set (10 classes + Background)

| ID | Class | What it includes |
|----|-------|------------------|
| 0 | Background | Everything not listed below (sky, buildings, etc.). **Not a CVAT label**: any pixel with no mask exports as Background. |
| 1 | Road | Roads, vehicle lanes |
| 2 | Sidewalk | Sidewalks, pedestrian walkways |
| 3 | Person | Pedestrians, **bicycles and their riders** |
| 4 | Vehicle | Cars, motorcycles, jeepneys, buses, trucks, **and their riders** |
| 5 | Boundary | Walls, fences, gates |
| 6 | Obstacle | Poles, signs, garbage, construction materials, boxes, carts, other path-blocking objects |
| 7 | Vegetation | Grass, bushes, trees |
| 8 | Stairs | Stairways, steps |
| 9 | Crosswalk | Visible crossing markings |
| 10 | Uneven Pavement | Damaged or irregular walking surfaces |

**Labeling rules already decided by the team:**

- Motorcycle riders are labeled **Vehicle**, together with the motorcycle. They are not labeled Person.
- **Bicycles and cyclists are labeled Person** (treated as pedestrians), not Vehicle.
- Garbage on the ground is **Obstacle**.
- Trees are **Vegetation**. Whether a tree trunk standing in the walkway should instead be Obstacle is **not yet decided**. Pick one rule and apply it to the whole dataset.

---

## 2. Decisions and the reasons for them

### 2.1 Self-hosted CVAT Community instead of CVAT Online

**CVAT** (Computer Vision Annotation Tool) is open-source labeling software. It comes in two forms:

- **CVAT Online** (`app.cvat.ai`) is hosted by the CVAT company. Its Free plan is capped at 1 project, 3 tasks and 1 GB of uploaded data, and a free organization allows only 2 members. Paid plans (Solo, Team) remove these limits. Source: https://cvat.ai/pricing
- **CVAT Community** is the same software, free and MIT-licensed, run on your own computer with Docker. It has no project, task or storage limits.

**Decision:** self-host CVAT Community on the laptop. The team does not want to pay for CVAT, and 3,000–5,000 images do not fit comfortably within the Online Free limits.

**Version pin:** CVAT server **v2.85.0** and Python package **`cvat-sdk==2.85.0`**. These were the newest matching versions on 12 Dec 2026. The SDK version should match the server version.

### 2.2 Run the model on the local GPU

CVAT Online's built-in "Automatic annotation" with Hugging Face models runs on CVAT's servers, not the user's GPU, and it is limited on free plans.

**Decision:** run the model locally with the CVAT SDK (`cvat_sdk.auto_annotation.annotate_task`). The model runs in Python on the RTX 3060, and the SDK uploads the resulting masks into the CVAT task. Expected speed is roughly **1–2 seconds per image**. This is an estimate and has not been measured yet; the smoke test in Section 8 measures it.

### 2.3 The pre-labeling model: Mask2Former trained on Mapillary Vistas

- **Mask2Former** ("Masked-attention Mask Transformer"), published by Bowen Cheng, Ishan Misra, Alexander Schwing, Alexander Kirillov and Rohit Girdhar at CVPR 2022. One architecture handles semantic, instance and panoptic segmentation.
- **Mapillary Vistas** is a dataset of street-level photos labeled pixel by pixel, with 65 classes. Many of them overlap with PathClear's classes.
- **Model used:** `facebook/mask2former-swin-large-mapillary-vistas-semantic` on Hugging Face. It is a semantic segmentation model with a Swin-Large backbone, and the weights file is about 866 MB.
- **Second model, for Stairs only:** `facebook/mask2former-swin-large-ade-semantic` (same architecture, trained on ADE20K, 150 classes, also ~870 MB). Mapillary has no stairs class; ADE20K has `stairs`, `stairway`, `step` and `escalator`. Its pixels for those classes are painted as Stairs on top of the Mapillary result; everything else it predicts is ignored. Running two models roughly doubles the time per image.
- **VRAM:** it should fit in 6 GB for one image at a time in full precision. If it runs out of memory, the script's `--fp16` flag switches to half precision.

### 2.4 Humans must review every image

The model makes mistakes, especially on Philippine scenes such as jeepneys, tricycles, vendor carts and makeshift barriers, and on blurry ESP32-CAM frames. If pre-labels are accepted without review, Fast-SCNN learns those mistakes. **Every image must be checked and corrected by a person.**

### 2.5 Other options considered, for later

- **SAM 3** (Segment Anything Model 3, from Meta) segments objects from a text prompt such as "stairs" or "pothole". It could fill the Stairs and Uneven Pavement gaps later. It is weaker on large regions like Road and Sidewalk.
- **CVAT's click-based AI tool** (the magic-wand icon in CVAT) is useful for corrections when it is available in the self-hosted build.
- **Self-training:** after about 150–300 corrected images, train a model on them and use it to pre-label the rest. Repeat in rounds.

---

## 3. How the pipeline works

```
 inbox\  (Angel pastes images here)
    │
    ▼
 run_autolabel.bat  ──►  pathclear_autolabel.py
                              │
                              ├─ 1. Log in to CVAT at http://localhost:8080
                              ├─ 2. Create project "PathClear" with 10 labels (first run only)
                              ├─ 3. Split images into tasks of 500 (jobs of 100 each)
                              ├─ 4. Upload images → CVAT task
                              ├─ 5. For each image: Mask2Former on RTX 3060
                              │        → 65 Mapillary classes → 10 PathClear classes
                              │        → + Stairs from a 2nd Mask2Former (ADE20K)
                              │        → one mask shape per class → uploaded to the task
                              └─ 6. Move finished images to done\<task name>\
    │
    ▼
 CVAT web UI (http://localhost:8080): humans review and correct masks
    │
    ▼
 Export: Project → Export dataset → "Segmentation mask 1.1"
    │
    ▼
 Convert colored masks → class-ID masks (0–10) → train Fast-SCNN
```

CVAT runs inside Docker. **Docker** is a tool that runs programs in isolated "containers". On Windows, Docker Desktop needs **WSL2** (Windows Subsystem for Linux, version 2), which is Windows' built-in Linux environment.

---

## 4. Requirements

| Item | Requirement | Notes |
|------|-------------|-------|
| OS | Windows 10 22H2 or Windows 11 | WSL2 must be supported |
| GPU | NVIDIA RTX 3060 Laptop, 6 GB | Recent NVIDIA driver needed for CUDA |
| RAM | 16 GB recommended | Docker (CVAT) and Python (model) run together |
| Disk | About 20 GB free | Docker images, CVAT data, PyTorch (~2.5 GB), model (~0.9 GB), your images |
| Python | 3.12 (3.10–3.12 work) | Installed with the `py` launcher |
| Git | Git for Windows | |
| Docker | Docker Desktop (WSL2 backend) | |

---

## 5. Where the files go

```
C:\Users\ALLAN\dev\PathClear-Model-Pipeline\
└── tools\
    └── autolabel\
        ├── pathclear_autolabel.py   ← Appendix A
        ├── run_autolabel.bat        ← Appendix B
        ├── README.md                ← this file (optional copy)
        ├── .venv\                   ← created in step 6.5 (git-ignored)
        ├── inbox\                   ← paste images here (git-ignored)
        └── done\                    ← finished images (git-ignored)

C:\Users\ALLAN\dev\cvat\             ← CVAT server source (separate folder, NOT inside the repo)
```

Add the lines in Appendix C to the repo's `.gitignore`.

---

## 6. Installation (step by step)

### 6.1 Check the NVIDIA driver

```powershell
nvidia-smi
```

**Check:** the output shows `NVIDIA GeForce RTX 3060 Laptop GPU` and a `CUDA Version` of 12.8 or higher.
**If not:** **[ANGEL ONLY]** update the driver from NVIDIA's website or the NVIDIA App, then restart.

### 6.2 Install WSL2 — [ANGEL ONLY]

Open PowerShell **as Administrator** and run:

```powershell
wsl --install
```

Restart the laptop when it asks.

**Check** (normal PowerShell):

```powershell
wsl --status
```

Expected: `Default Version: 2`.

### 6.3 Install Git for Windows and Docker Desktop — [ANGEL ONLY]

1. Install **Git for Windows** from https://git-scm.com/download/win (default options are fine).
2. Install **Docker Desktop** from https://www.docker.com/products/docker-desktop/. During setup, keep **"Use WSL 2 instead of Hyper-V"** checked.
3. Start Docker Desktop and wait until it says the engine is running.

**Check:**

```powershell
git --version
docker version
docker compose version
```

All three must print a version without errors.

**Optional:** to stop WSL2 from using too much RAM, create `C:\Users\ALLAN\.wslconfig` with:

```ini
[wsl2]
memory=8GB
```

Then run `wsl --shutdown` and restart Docker Desktop.

### 6.4 Install and start CVAT v2.85.0

```powershell
cd C:\Users\ALLAN\dev
git clone https://github.com/cvat-ai/cvat
cd cvat
git checkout v2.85.0
docker compose up -d
```

The first `docker compose up -d` downloads several GB and can take 10–30 minutes.

**Check:**

```powershell
docker ps --format "table {{.Names}}\t{{.Status}}"
```

Expected: containers such as `cvat_server`, `cvat_ui`, `cvat_db` and `traefik` with status `Up`. Wait 1–2 minutes after they start before continuing.

**Create the admin account — [ANGEL ONLY]** (this asks for a username, email and password):

```powershell
docker exec -it cvat_server bash -ic "python3 ~/manage.py createsuperuser"
```

**Check:** open http://localhost:8080 in Chrome and log in with that account.

**Optional, so teammates on the same Wi-Fi can use it:** find the laptop's IPv4 address with `ipconfig`, then restart CVAT with that address:

```powershell
cd C:\Users\ALLAN\dev\cvat
docker compose down
$env:CVAT_HOST = "192.168.1.23"   # replace with the laptop's IPv4 address
docker compose up -d
```

Teammates then open `http://192.168.1.23:8080`. Windows Firewall may ask to allow access; allow it on **private** networks only. Create accounts for teammates in the CVAT admin page or let them register.

### 6.5 Create the Python environment

```powershell
cd C:\Users\ALLAN\dev\PathClear-Model-Pipeline
mkdir tools\autolabel
cd tools\autolabel
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

Now create `pathclear_autolabel.py` (Appendix A) and `run_autolabel.bat` (Appendix B) in this folder.

### 6.6 Install PyTorch with CUDA

On Windows, a plain `pip install torch` installs a **CPU-only** build, which would be far too slow. Install the CUDA build instead. Get the exact command from https://pytorch.org/get-started/locally/ (choose Stable, Windows, Pip, Python, and the newest CUDA version listed). It looks like this:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

**Check:**

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected: a version ending in `+cu1xx`, then `True`, then `NVIDIA GeForce RTX 3060 Laptop GPU`.
**If it prints `False`:** uninstall (`pip uninstall -y torch torchvision`) and reinstall with the command from pytorch.org.

### 6.7 Install the other packages

```powershell
pip install "cvat-sdk==2.85.0" transformers pillow numpy scipy opencv-python-headless
```

`scipy` is required: Mask2Former will not load without it.

**Check:**

```powershell
python -c "import cvat_sdk, transformers; print('imports ok', transformers.__version__)"
pip show cvat-sdk
```

`pip show` must report `Version: 2.85.0`.

### 6.8 Pre-download the model (optional)

The script downloads the model on its first run anyway. Doing it now separates download problems from CVAT problems:

```powershell
python -c "from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation as M; n='facebook/mask2former-swin-large-mapillary-vistas-semantic'; AutoImageProcessor.from_pretrained(n); M.from_pretrained(n); n='facebook/mask2former-swin-large-ade-semantic'; AutoImageProcessor.from_pretrained(n); M.from_pretrained(n); print('models ok')"
```

The model is cached in `C:\Users\ALLAN\.cache\huggingface\`.

---

## 7. Daily use

1. Start **Docker Desktop** and wait for the engine to run. CVAT starts with it. If it doesn't, run `docker compose up -d` in `C:\Users\ALLAN\dev\cvat`.
2. Paste images into `tools\autolabel\inbox\`.
3. Double-click `run_autolabel.bat`, then type the CVAT username and password.
4. Open http://localhost:8080 → **Projects → PathClear**. Each batch becomes a task named `autolabel-YYYYMMDD-HHMM-NN`.
5. Open each job and correct the masks (see the checklist in Section 10).

**To skip typing the login each time,** set the environment variables in the current PowerShell window only. Do not put them in a file:

```powershell
$env:CVAT_USER = "angel"
$env:CVAT_PASS = "..."     # typed by Angel, never saved
```

**Script options:**

| Option | Default | Use |
|--------|---------|-----|
| `--inbox PATH` | `.\inbox` | Read images from another folder |
| `--per-task N` | 500 | Images per CVAT task |
| `--job-size N` | 100 | Images per job, so teammates can split the work |
| `--fp16` | off | Half precision if the GPU runs out of memory |
| `--min-pixels N` | 50 | Skip a class in an image if it covers fewer pixels than this, to drop tiny specks |
| `--host`, `--port` | `http://localhost`, 8080 | Another CVAT address |

Example: `run_autolabel.bat --fp16 --per-task 300`

---

## 8. Smoke test (do this before the full dataset)

1. Put **20** representative frames in `inbox\`. Include crowded streets, jeepneys, stairs, and blurry frames.
2. Run `run_autolabel.bat`.
3. Record:
   - The GPU name printed at startup (it must not say CPU).
   - The total time, divided by 20, to get seconds per image.
   - Any line starting with `NOTE:` listing unmapped classes.
   - Any errors.
4. Open the task in CVAT and look at every image.
5. Decide: **is correcting these masks faster than drawing from scratch?** If not, adjust the class mapping (Appendix A, `MAPILLARY_TO_PATHCLEAR`) and test again before labeling thousands of images.

To redo a batch, delete the task in CVAT, move the images from `done\<task>\` back to `inbox\`, and run again.

---

## 9. Mapillary Vistas → PathClear class mapping

| PathClear class | Mapillary Vistas classes mapped to it |
|-----------------|---------------------------------------|
| Road | Road, Bike Lane, Service Lane, Parking, Lane Marking - General, Rail Track |
| Sidewalk | Sidewalk, Pedestrian Area, Curb Cut, Curb |
| Crosswalk | Crosswalk - Plain, Lane Marking - Crosswalk |
| Person | Person, Bicyclist, Bicycle |
| Vehicle | Motorcyclist, Other Rider, Bus, Car, Caravan, Motorcycle, On Rails, Other Vehicle, Trailer, Truck |
| Boundary | Fence, Wall, Guard Rail, Barrier |
| Obstacle | Pole, Utility Pole, Street Light, Traffic Sign Frame, Traffic Light, Traffic Sign (Back), Traffic Sign (Front), Trash Can, Bench, Bike Rack, Fire Hydrant, Junction Box, Mailbox, Phone Booth, Banner, Wheeled Slow, Ground Animal |
| Vegetation | Vegetation, Terrain |
| Uneven Pavement | Pothole, Manhole, Catch Basin (**tentative**: confirm with the team) |
| Stairs | *(none in Mapillary)* — taken from the ADE20K model instead: Stairs, Stairway, Step, Escalator. A stairs patch that Mapillary sees as mostly Wall/Fence/Guard Rail is dropped (ADE20K misreads low walls and ledges as steps). |
| Background | Sky, Building, Bridge, Tunnel, Mountain, Sand, Snow, Water, Billboard, CCTV Camera, Bird, Boat, Car Mount, Ego Vehicle, Unlabeled |

**Choices the team should confirm:**

- **Curb → Sidewalk.** Alternatively it could be Boundary.
- **Manhole and Catch Basin → Uneven Pavement.** These are surface hazards, but a flat manhole cover may not count as "damaged or irregular."
- **Terrain → Vegetation.** Bare dirt would then be labeled Vegetation.
- **Billboard → Background.** A billboard standing on the sidewalk would be an Obstacle.

---

## 10. Review checklist for annotators

The model will consistently get these wrong. Check every image for them:

- [ ] **Stairs** come from a general (non-street) model and are often missed or rough. Check every staircase and curb step.
- [ ] **Uneven Pavement** is only predicted for potholes, manholes and catch basins. Draw cracked, broken or raised pavement by hand.
- [ ] **Jeepneys and tricycles** may be partly missed or split. Make sure the whole vehicle is Vehicle.
- [ ] **Motorcycle riders** must be Vehicle, not Person.
- [ ] **Bicycles and cyclists** must be Person, not Vehicle.
- [ ] **Thin poles and sign edges** often come out too wide or broken. Fix their edges.
- [ ] **Garbage, boxes, carts, construction materials** often become Background or Vegetation. Relabel them as Obstacle.
- [ ] **Poles merged into fences** (Boundary) must be split out as Obstacle.
- [ ] **Vendor carts and makeshift barriers** are often wrong.
- [ ] **Tree trunks in the walkway**: apply the team's agreed rule (see 1.3).

---

## 11. Exporting for Fast-SCNN training

1. In CVAT: **Projects → PathClear → ⋮ → Export dataset → Segmentation mask 1.1**. Exporting with images is optional, since you already have them.
2. The export contains colored mask PNGs plus `labelmap.txt`, which lists each label's RGB color.
3. Convert each colored mask to a single-channel **class-ID mask** (0–10, matching the table in 1.3), using `labelmap.txt` to map color → class. Unlabeled (black) pixels become 0 (Background).
4. **Optional "Ignore" region:** if some areas should not be used for training at all, add a CVAT label `Ignore`, write those pixels as **255** in the class-ID masks, and set `ignore_index=255` in Fast-SCNN's loss function.

**Back up your work:** CVAT data lives in Docker volumes on the laptop. Export the project at least once a week, and always before updating Docker or CVAT. Never run `docker compose down -v`; the `-v` flag deletes the volumes and all your annotations with them.

---

## 12. Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| Script says `WARNING: PyTorch cannot see your GPU` | CPU-only PyTorch installed | Redo step 6.6 |
| `CUDA out of memory` | 6 GB VRAM not enough at full precision | Run with `--fp16`; close Chrome, games and other GPU apps |
| Cannot open http://localhost:8080 | Docker Desktop not running, or containers still starting | Start Docker Desktop, wait 1–2 min, check `docker ps` |
| Port 8080 already in use | Another program uses 8080 | Stop that program, or check `netstat -ano \| findstr :8080` |
| Login fails in the script | Wrong username/password, or old `CVAT_USER`/`CVAT_PASS` values set | Check by logging in at localhost:8080; clear the variables |
| API errors that mention versions or unknown fields | `cvat-sdk` version doesn't match the server | Make sure both are 2.85.0 (`pip show cvat-sdk`, `git describe --tags` in the cvat folder) |
| Model download fails or stalls | Network problem or Hugging Face blocked | Retry step 6.8; check that huggingface.co opens in a browser |
| `.bat` window closes immediately | `.venv` missing or in the wrong folder | The `.bat` must sit next to `.venv\`; redo step 6.5 |
| Laptop becomes very slow | WSL2 using too much RAM | Add the `.wslconfig` limit in 6.3 |
| Task creation fails on some images | Corrupted or unsupported files | Use JPG/PNG only; remove broken files from `inbox\` |

---

## 13. Notes for the thesis manuscript (Chapter 3 – Methodology)

- State that the segmentation labels were **model-assisted**: pre-labeled with Mask2Former (Swin-Large, trained on Mapillary Vistas), then **reviewed and corrected by human annotators** in CVAT. This is normal practice and should be stated openly.
- Name the tools and versions: CVAT Community v2.85.0 (self-hosted), cvat-sdk 2.85.0, `facebook/mask2former-swin-large-mapillary-vistas-semantic`, `facebook/mask2former-swin-large-ade-semantic` (Stairs only).
- Include the class mapping table (Section 9) as a table or appendix.
- **License:** the Mapillary Vistas dataset is licensed for **non-commercial / research use**. A thesis is research use. State this, and check the license again before any commercial use of PathClear. Check the ADE20K terms of use (Stairs model) the same way.
- Cite Mask2Former: Cheng, B., Misra, I., Schwing, A. G., Kirillov, A., & Girdhar, R. (2022). *Masked-attention Mask Transformer for Universal Image Segmentation.* CVPR 2022. Verify the citation format against the team's style guide.

---

## 14. Task list for Claude Code

- [ ] 6.1 Confirm `nvidia-smi` shows the RTX 3060
- [ ] 6.2 Confirm WSL2 (ask Angel if missing)
- [ ] 6.3 Confirm Git, Docker and Docker Compose (ask Angel if missing)
- [ ] 6.4 Clone CVAT, check out v2.85.0, `docker compose up -d`, confirm containers are up; Angel creates the superuser
- [ ] 6.5 Create `tools\autolabel\`, `.venv`, and the files from Appendices A and B
- [ ] Add the Appendix C lines to `.gitignore`
- [ ] 6.6 Install CUDA PyTorch and confirm `cuda.is_available()` is `True`
- [ ] 6.7 Install `cvat-sdk==2.85.0`, transformers, pillow, numpy
- [ ] 6.8 Pre-download the model
- [ ] Section 8: run the 20-image smoke test and report seconds per image, GPU name, unmapped classes, errors
- [ ] Commit only `pathclear_autolabel.py`, `run_autolabel.bat`, `README.md` and the `.gitignore` change. Ask Angel before committing.

---

## Appendix A — `tools\autolabel\pathclear_autolabel.py`

```python
"""
PathClear auto-labeler for self-hosted CVAT.

Paste images into the `inbox` folder, then run this script (or double-click
run_autolabel.bat). It will:

  1. Create the "PathClear" project in CVAT with the 10 PathClear labels
     (only the first time).
  2. Split the images in `inbox` into CVAT tasks of --per-task images each.
  3. Run Mask2Former (Mapillary Vistas, semantic) on your GPU, convert its
     65 classes to the 10 PathClear classes, and upload the masks to each task.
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
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

import cvat_sdk.auto_annotation as cvataa
import cvat_sdk.models as models
from cvat_sdk import make_client
from cvat_sdk.core.proxies.tasks import ResourceType
from cvat_sdk.masks import encode_mask

MODEL_ID = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
PROJECT_NAME = "PathClear"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# PathClear Class Set. ID 0 (Background) is not a CVAT label:
# any pixel without a mask exports as Background.
PATHCLEAR = [
    ("Background",      "#000000"),
    ("Road",            "#804080"),
    ("Sidewalk",        "#f423e8"),
    ("Person",          "#dc143c"),
    ("Vehicle",         "#00008e"),
    ("Boundary",        "#be9999"),
    ("Obstacle",        "#faaa1e"),
    ("Vegetation",      "#6b8e23"),
    ("Stairs",          "#00c8c8"),
    ("Crosswalk",       "#ffffff"),
    ("Uneven Pavement", "#ff7800"),
]
PC_ID = {name: i for i, (name, _) in enumerate(PATHCLEAR)}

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

        # Function label IDs = PathClear IDs 1..10 (Background is skipped).
        self.spec = cvataa.DetectionFunctionSpec(labels=[
            cvataa.label_spec(name, i, type="mask")
            for i, (name, _) in enumerate(PATHCLEAR) if i > 0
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
        pc_mask = self.lut[seg]

        shapes = []
        for class_id in range(1, len(PATHCLEAR)):
            bitmap = pc_mask == class_id
            if bitmap.sum() < self.min_pixels:
                continue
            shapes.append(cvataa.mask(class_id, encode_mask(bitmap)))
        return shapes


def ensure_project(client):
    for p in client.projects.list():
        if p.name == PROJECT_NAME:
            return p
    print(f"Creating project '{PROJECT_NAME}' with the 10 PathClear labels...")
    labels = [models.PatchedLabelRequest(name=name, color=color, type="any")
              for i, (name, color) in enumerate(PATHCLEAR) if i > 0]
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
```

## Appendix B — `tools\autolabel\run_autolabel.bat`

```bat
@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python pathclear_autolabel.py %*
pause
```

## Appendix C — lines to add to the repo's `.gitignore`

```gitignore
# PathClear auto-labeling
tools/autolabel/.venv/
tools/autolabel/inbox/
tools/autolabel/done/
*.jpg
*.jpeg
*.png
```

Only keep the `*.jpg`, `*.jpeg` and `*.png` lines if the repo should never track images. Remove them if the repo already tracks figures or sample images on purpose.
