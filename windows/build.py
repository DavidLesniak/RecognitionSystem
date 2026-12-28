"""Uruchom w czystym środowisku CPU: python -m windows.build."""
import filecmp
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import zipfile
from importlib.metadata import distribution, distributions, version

from classifier_adapter import ensure_v7_model, V7_CLASSES
from model_statistics import RESULTS
from scene_analysis import BACKUP_WEIGHTS, WEIGHTS
from version import VERSION

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist" / "RecognitionSystem"
ZIP = DIST.parent / f"RecognitionSystem-{VERSION}-Windows-x64.zip"


def demo():
    folder = DIST / "Demo"
    folder.mkdir(parents=True, exist_ok=True)
    source = ROOT / "docs" / "scene-demo"
    photos = ("02-B-20.jpg", "03-D-1.jpg", "06-C-12.jpg", "07-D-42.jpg")
    for name in photos:
        shutil.copy2(source / name, folder)
    credits = (source / "README.md").read_text("utf-8").split("## Zdjęcia źródłowe")[1].split("## Wcześniejsze")[0]
    (folder / "Zrodla.txt").write_text(
        "Autorzy zdjęć: Aw58 i Grzegorz W. Tężycki. Źródła i licencje zdjęć:" + credits, encoding="utf-8")


def copy_vision_extensions():
    # Torchvision 0.29 używa *_stable.pyd. Standardowy hook nadal szuka _C i image.
    source = distribution("torchvision").locate_file("torchvision")
    target = DIST / "_internal" / "torchvision"
    for pattern in ("*.pyd", "*.dll"):
        for file in source.glob(pattern):
            shutil.copy2(file, target / file.name)
    if not (target / "_C_stable.pyd").is_file():
        raise FileNotFoundError("Brak rozszerzenia NMS torchvision.")


def build():
    if platform.system() != "Windows" or platform.machine() != "AMD64" or not version("torch").endswith("+cpu"):
        raise RuntimeError("Wymagany Windows x64 i torch w wariancie CPU.")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", CUDA_VISIBLE_DEVICES="-1")
    work = ROOT / "build"
    work.mkdir(exist_ok=True)
    info = work / "version.txt"
    numbers = (*map(int, VERSION.split(".")), 0)
    info.write_text(f"""VSVersionInfo(
        ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}, OS=0x40004, fileType=1),
        kids=[StringFileInfo([StringTable('041504b0', [
        StringStruct('ProductName','RecognitionSystem'), StringStruct('ProductVersion','{VERSION}'),
        StringStruct('FileVersion','{VERSION}'), StringStruct('FileDescription','RecognitionSystem'),
        StringStruct('OriginalFilename','RecognitionSystem.exe')])]),
        VarFileInfo([VarStruct('Translation', [1045, 1200])])])""", encoding="utf-8")
    args = [sys.executable, "-m", "PyInstaller", "--onedir", "--windowed", "--noupx",
            "--name", DIST.name, "--paths", str(ROOT), "--specpath", str(work),
            "--version-file", str(info), "--icon", "NONE", "--noconfirm"]
    for file in (ensure_v7_model(), V7_CLASSES, V7_CLASSES.with_name("etykiety_znaki.csv"), RESULTS, WEIGHTS, BACKUP_WEIGHTS):
        args.extend(["--add-data", f"{file}:{file.parent.relative_to(ROOT)}"])
    for package in ("torch", "torchvision", "ultralytics", "tensorflow", "keras", "numpy", "opencv-python"):
        args.extend(["--copy-metadata", package])
    for name in ("msvcp140", "msvcp140_1", "msvcp140_2", "msvcp140_atomic_wait", "concrt140",
                 "vcruntime140", "vcruntime140_1"):
        dll = Path(os.environ["SystemRoot"]) / "System32" / (name + ".dll")
        args.extend(["--add-binary", f"{dll}:."])
    subprocess.run([*args, str(ROOT / "windows" / "launch.py")], check=True)
    copy_vision_extensions()
    demo()
    shutil.copy2(ROOT / "windows" / "Start.txt", DIST)
    for dist in distributions():
        for item in dist.files or []:
            if ".dist-info/" in str(item) and item.name.upper().startswith(("LICENSE", "COPYING", "NOTICE")):
                dest = DIST / "_internal" / "licenses" / dist.name / item.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(dist.locate_file(item), dest)


def archive():
    required = ("RecognitionSystem.exe", "Demo/Zrodla.txt", "Demo/02-B-20.jpg", "Demo/03-D-1.jpg",
                "Demo/06-C-12.jpg", "Demo/07-D-42.jpg", "Start.txt",
                "_internal/torchvision/_C_stable.pyd")
    for name in required:
        if not (DIST / name).is_file():
            raise FileNotFoundError(name)
    for model in (WEIGHTS, BACKUP_WEIGHTS, ensure_v7_model(), V7_CLASSES, RESULTS,
                  V7_CLASSES.with_name("etykiety_znaki.csv")):
        bundled = DIST / "_internal" / model.relative_to(ROOT)
        if not filecmp.cmp(model, bundled, shallow=False):
            raise RuntimeError(f"Niezgodny zasób: {model.name}")
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for file in sorted(DIST.rglob("*")):
            if file.is_file():
                z.write(file, file.relative_to(DIST.parent))
    print(ZIP, ZIP.stat().st_size)


if __name__ == "__main__":
    os.chdir(ROOT)
    if sys.argv[1:] == ["--zip"]:
        archive()
    else:
        build()
