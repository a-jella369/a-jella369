"""Install RefGrade into DaVinci Resolve.

    python3 install.py            # interactive
    python3 install.py --yes      # no questions
    python3 install.py --lut-root "D:/MyLUTs"   # use a custom LUT folder

Run it with the SAME Python 3 that Resolve uses for scripting (the one on
your PATH, or the one in Resolve > Preferences > System > General).

It does three things:
  1. pip-installs numpy + Pillow into that Python (needed by the script)
  2. copies RefGrade.py into Resolve's Scripts/Color menu folder
  3. copies the camera LUTs into <Resolve LUT folder>/RefGrade/Cameras
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~")


def scripts_dir():
    if sys.platform.startswith("win"):
        base = os.environ.get("APPDATA", os.path.join(HOME, "AppData", "Roaming"))
        return os.path.join(base, "Blackmagic Design", "DaVinci Resolve", "Support", "Fusion", "Scripts", "Color")
    if sys.platform == "darwin":
        return os.path.join(HOME, "Library", "Application Support", "Blackmagic Design",
                            "DaVinci Resolve", "Fusion", "Scripts", "Color")
    return os.path.join(HOME, ".local", "share", "DaVinciResolve", "Fusion", "Scripts", "Color")


def lut_roots():
    """Resolve's master LUT folder first (always scanned), then user folders."""
    if sys.platform.startswith("win"):
        pd = os.environ.get("PROGRAMDATA", r"C:\ProgramData")
        return [os.path.join(pd, "Blackmagic Design", "DaVinci Resolve", "Support", "LUT")]
    if sys.platform == "darwin":
        return ["/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT",
                os.path.join(HOME, "Library", "Application Support", "Blackmagic Design", "DaVinci Resolve", "LUT")]
    return ["/opt/resolve/LUT", "/home/resolve/LUT",
            os.path.join(HOME, ".local", "share", "DaVinciResolve", "LUT")]


def ask(msg, yes):
    if yes:
        return True
    return input(msg + " [Y/n] ").strip().lower() in ("", "y", "yes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--lut-root", help="Resolve LUT folder to install into")
    ap.add_argument("--skip-pip", action="store_true")
    a = ap.parse_args()

    print("RefGrade installer - using Python %s at %s" % (sys.version.split()[0], sys.executable))

    # 1) dependencies
    if not a.skip_pip:
        try:
            import numpy  # noqa
            import PIL  # noqa
            print("[ok] numpy and Pillow already installed")
        except ImportError:
            if ask("Install numpy and Pillow with pip?", a.yes):
                subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", "numpy", "pillow"])

    # 2) script
    sd = scripts_dir()
    os.makedirs(sd, exist_ok=True)
    shutil.copy2(os.path.join(HERE, "RefGrade.py"), os.path.join(sd, "RefGrade.py"))
    print("[ok] script  ->", os.path.join(sd, "RefGrade.py"))

    # 3) LUTs
    candidates = [a.lut_root] if a.lut_root else lut_roots()
    cams = sorted(glob.glob(os.path.join(HERE, "luts", "cameras", "*.cube")))
    installed = None
    for root in candidates:
        if not a.lut_root and not os.path.isdir(root) and root != candidates[-1]:
            continue
        dest = os.path.join(root, "RefGrade", "Cameras")
        try:
            os.makedirs(dest, exist_ok=True)
            os.makedirs(os.path.join(root, "RefGrade", "Looks"), exist_ok=True)
            for c in cams:
                shutil.copy2(c, dest)
            installed = os.path.join(root, "RefGrade")
            break
        except PermissionError:
            print("[..] no permission for %s" % root)
    if not installed:
        print("\n[!!] Could not write to Resolve's LUT folder.\n"
              "     macOS/Linux: run again with sudo, e.g.  sudo python3 install.py --skip-pip\n"
              "     or pass --lut-root pointing at a LUT folder Resolve scans.")
        sys.exit(1)
    print("[ok] %d camera LUTs -> %s" % (len(cams), os.path.join(installed, "Cameras")))

    settings = os.path.join(HOME, ".refgrade.json")
    data = {}
    if os.path.isfile(settings):
        try:
            data = json.load(open(settings))
        except Exception:
            data = {}
    data["lut_dir"] = installed
    with open(settings, "w") as f:
        json.dump(data, f, indent=2)

    print("\nDone. In Resolve: Project Settings > Color Management > Lookup Tables > 'Update Lists',\n"
          "then Workspace > Scripts > Color > RefGrade.")


def _pause(yes):
    # keep the window open when the installer was double-clicked
    if not yes and sys.stdin and sys.stdin.isatty():
        try:
            input("\nPress Enter to close...")
        except Exception:
            pass


if __name__ == "__main__":
    _yes = "--yes" in sys.argv
    try:
        main()
    except SystemExit:
        _pause(_yes)
        raise
    except Exception:
        import traceback
        traceback.print_exc()
        print("\n[!!] Install failed - send a screenshot of this window.")
        _pause(_yes)
        sys.exit(1)
    _pause(_yes)
