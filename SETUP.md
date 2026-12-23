# Setup guide

How to install PathClear AutoLabel on a new Windows PC. Run all commands in PowerShell.

For the project background, class mapping and annotator checklist, see [PathClear_AutoLabel_Setup.md](PathClear_AutoLabel_Setup.md). Where the two differ on installation, follow this file.

## What you need

| Item | Requirement |
|------|-------------|
| OS | Windows 10 (22H2) or Windows 11 |
| GPU | NVIDIA, 6 GB VRAM or more. Without one the scripts run on the CPU, which is very slow |
| RAM | 16 GB recommended |
| Disk | At least 25 GB free, plus room for your images |
| Python | 3.12 (64-bit), from [python.org](https://www.python.org/downloads/) |
| Git | [Git for Windows](https://git-scm.com/download/win) |
| Docker | [Docker Desktop](https://www.docker.com/products/docker-desktop/), using the WSL 2 backend |

If WSL 2 is not installed yet, open PowerShell **as Administrator**, run this, then restart the PC:

```powershell
wsl --install
```

Start Docker Desktop, wait until its engine is running, then check everything:

```powershell
nvidia-smi
py -3.12 --version
git --version
docker compose version
```

`nvidia-smi` should list your GPU and a CUDA version of 12.6 or higher. If it is lower, update the NVIDIA driver.

## 1. Get the code

```powershell
git clone https://github.com/domnclp/PathClear-AutoLabel.git
cd PathClear-AutoLabel
```

## 2. Install and start CVAT

Clone CVAT **inside** this folder. The UI's Start CVAT button looks for it at `cvat\`, and git ignores that folder.

```powershell
git clone --depth 1 --branch v2.85.0 https://github.com/cvat-ai/cvat
cd cvat
docker compose up -d
cd ..
```

The first start downloads several GB. Wait 1-2 minutes after it finishes, then create your admin account:

```powershell
docker exec -it cvat_server bash -ic 'python3 ~/manage.py createsuperuser'
```

**Check:** open <http://localhost:8080> in Chrome and log in with that account.

## 3. Create the Python environment

From the `PathClear-AutoLabel` folder. The folder must be named `.venv`, because the `.bat` files and the UI look for it there.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
```

Install PyTorch with CUDA first. A plain `pip install torch` on Windows gives you the CPU-only build.

```powershell
.venv\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

Then the other packages:

```powershell
.venv\Scripts\python -m pip install cvat-sdk==2.85.0 transformers==5.27.1 scipy==1.18.1 opencv-python-headless==5.1.0.95
```

`cvat-sdk` must match the CVAT version from step 2.

**Check:** this should print `True` and your GPU's name.

```powershell
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 4. Run the tests

Each one should print `ok`. They do not need CVAT to be running.

```powershell
.venv\Scripts\python test_pathclear_autolabel.py
.venv\Scripts\python test_select_images.py
.venv\Scripts\python test_split_images.py
.venv\Scripts\python test_ui.py
```

## 5. First run

Start with about 20 images so problems show up early.

1. Double-click `ui.bat`. It opens <http://127.0.0.1:8765>. Keep its window open while you work.
2. Check that the page says **CVAT is running**. If not, open Docker Desktop and click **Start CVAT**.
3. Click **Open inbox folder** and paste in your images (JPG, PNG or BMP).
4. Enter your CVAT username and password, then click **Run auto-label**. The first run also downloads two models of about 870 MB each.
5. Open CVAT, go to **Projects > PathClear**, and correct the masks. A person must review every image.

The script creates the PathClear project and its labels for you. Finished images move from `inbox\` to `done\<task name>\`.

## Folders

These hold your images and are never committed to git. They are created when first needed.

| Folder | Purpose |
|--------|---------|
| `pool\` | A large set of frames to choose from |
| `inbox\` | Images waiting to be auto-labeled |
| `done\` | Images already uploaded to CVAT |
| `split\` | Training, testing and validation copies |

## Running without the UI

| File | What it does |
|------|--------------|
| `select_images.bat` | Copies the 100 best frames from `pool\` to `inbox\` |
| `run_autolabel.bat` | Labels everything in `inbox\` and uploads it to CVAT |
| `split_images.bat` | Picks the 100 best frames from `pool\` and splits them 60/30/10 into `split\` |

Add `--help` to see the options, for example `.\run_autolabel.bat --help`. The auto-labeler asks for your CVAT login each time. Do not save the password in a file.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `PyTorch cannot see your GPU` | Run `.venv\Scripts\python -m pip uninstall -y torch torchvision`, then repeat the PyTorch install in step 3 |
| `CUDA out of memory` | Tick **Half precision** in the UI, or run `.\run_autolabel.bat --fp16`. Close other apps that use the GPU |
| <http://localhost:8080> does not open | Start Docker Desktop, wait 1-2 minutes, then check `docker ps` |
| Start CVAT fails in the UI | Check that Docker Desktop is running and that `cvat\` is inside this folder |
| CVAT API errors about versions or unknown fields | Check that `cvat-sdk` and CVAT are both 2.85.0 |
| `.venv` not found | Repeat step 3 from the `PathClear-AutoLabel` folder |

## Protect your annotations

CVAT keeps your work in Docker volumes on this PC. Export the project regularly, and always before updating Docker or CVAT. Never run `docker compose down -v`: the `-v` deletes those volumes and every annotation in them.
