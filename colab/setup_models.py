"""Install the Linux/Colab dependencies and download the public model checkpoints."""

import argparse
import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from colab.model_worker import CHECKPOINT


TDEED_REPO = "https://github.com/arturxe2/T-DEED.git"
TDEED_REV = "d953b4de8a2ad941c565e1683c5b07255cbe644e"
EAGLE_REPO = "https://github.com/nreHieW/Eagle.git"
EAGLE_REV = "4370f89d72249065ce243e0588180d33e0314ca4"
TDEED_DRIVE_ID = "1vvASNW8fuk1c-E-55QSVar1q_i5EFTOT"
TDEED_SHA256 = "f7b5cee134a2cfffc5b76922bbf528fe24cb6cc35c550dba23b9eb1bd4ff3d35"
EAGLE_DRIVE_ID = "1QElXLlCC5KkB8pjgXKX94-8xGR4E537c"
EAGLE_WEIGHTS = ("detector_large_hd.pt", "keypoints_main.pth")


def checkout(url, revision, path):
    if not (path / ".git").is_dir():
        subprocess.run(["git", "clone", "--depth", "1", url, str(path)], check=True)
    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if head != revision:
        subprocess.run(["git", "-C", str(path), "fetch", "--depth", "1", "origin", revision], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", revision], check=True)


def download(drive_id, destination):
    import gdown

    if destination.is_file() and destination.stat().st_size > 10_000:
        return
    temporary = destination.with_suffix(destination.suffix + ".download")
    try:
        result = gdown.download(id=drive_id, output=str(temporary), resume=True)
        if not result or temporary.stat().st_size <= 10_000:
            raise RuntimeError("Checkpoint download did not return a model file")
    except Exception as error:
        url = f"https://drive.google.com/file/d/{drive_id}/view"
        raise RuntimeError(f"Could not download {url}. If Drive limits the Colab download, put the "
                           f"checkpoint from that link at {destination} and rerun setup.") from error
    temporary.replace(destination)


def copy_weights(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size == source.stat().st_size:
        return
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def setup(args):
    subprocess.run([sys.executable, "-c", "import torch, torchvision; "
                    "assert torch.cuda.is_available(), 'Select a GPU runtime in Colab before setup'"], check=True)
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=True)
    requirements = ["gdown==5.2.0", "timm==1.0.32", "SoccerNet", "wandb", "tabulate", "openpyxl",
                    "pandas>=2,<3", "scipy", "opencv-python<5"]
    if not args.spot_only:
        requirements += ["ultralytics==8.3.184", "albumentations==2.0.8"]
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *requirements], check=True)
    if not args.spot_only:
        # The pinned BoxMOT wheel is pure Python. Its <=3.13 metadata rejects
        # Python 3.13 patch releases, including the current Colab interpreter.
        compatibility = ["--ignore-requires-python"] if sys.version_info[:2] == (3, 13) else []
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *compatibility,
                        "boxmot==15.0.2"], check=True)

    args.root.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    if not args.eagle_only:
        tdeed = args.root / "T-DEED"
        checkout(TDEED_REPO, TDEED_REV, tdeed)
        source = args.cache / "tdeed-SoccerNetBall_challenge1.pt"
        download(TDEED_DRIVE_ID, source)
        with source.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != TDEED_SHA256:
                raise ValueError(f"Unexpected T-DEED checkpoint contents at {source}")
        copy_weights(source, tdeed / CHECKPOINT)
        subprocess.run([sys.executable, "-c", "import inference; import cv2; import torch; "
                        "print('T-DEED imports ready on', torch.cuda.get_device_name(0))"], cwd=tdeed, check=True)
        if args.spot_only:
            return

    eagle = args.root / "Eagle"
    checkout(EAGLE_REPO, EAGLE_REV, eagle)
    weights = eagle / "eagle/models/weights"
    if not all((weights / name).is_file() for name in EAGLE_WEIGHTS):
        archive = args.cache / "eagle-weights.zip"
        download(EAGLE_DRIVE_ID, archive)
        with zipfile.ZipFile(archive) as zipped:
            for name in EAGLE_WEIGHTS:
                entry = next(member for member in zipped.namelist() if Path(member).name == name)
                temporary = weights / f"{name}.tmp"
                with zipped.open(entry) as source, temporary.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                temporary.replace(weights / name)
    subprocess.run([sys.executable, "-c", "from eagle.models import CoordinateModel; "
                    "from eagle.processor import Processor; CoordinateModel(); print('Eagle weights loaded')"],
                   cwd=eagle, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/content/video-models"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--spot-only", action="store_true")
    parser.add_argument("--eagle-only", action="store_true")
    setup(parser.parse_args())
