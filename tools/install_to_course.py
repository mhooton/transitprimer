"""Copy the package into a course's global data folder on the Google Drive
mount, in a way Drive for desktop reliably uploads.

    python3 tools/install_to_course.py "<course global data folder>"

Why not rsync or shutil.copy over the top: replacing an existing file by
rename leaves the new file without a Drive ID and it is never uploaded, so
Colab keeps reading the old version (found 10 Dec 2026). So a changed file is
deleted first and then written as a new file, and the script waits until Drive
has given every file an ID.
"""
import subprocess
import sys
import time
from pathlib import Path

SOURCE = Path(__file__).resolve().parent.parent / "transitprimer"
ATTR = "com.google.drivefs.item-id#S"


def drive_id(path):
    result = subprocess.run(["xattr", "-p", ATTR, str(path)],
                            capture_output=True, text=True)
    return result.stdout.strip()


def main():
    target = Path(sys.argv[1]) / "packages" / "transitprimer"
    target.mkdir(parents=True, exist_ok=True)
    files = sorted(SOURCE.glob("*.py"))
    changed = []
    for src in files:
        dst = target / src.name
        if dst.exists() and dst.read_bytes() == src.read_bytes() and drive_id(dst):
            continue
        if dst.exists():
            dst.unlink()
        changed.append(src)
    for stale in target.glob("*.py"):
        if not (SOURCE / stale.name).exists():
            stale.unlink()
    if changed:
        time.sleep(8)                      # let Drive register the deletions
        for src in changed:
            (target / src.name).write_bytes(src.read_bytes())
    for _ in range(30):
        missing = [f.name for f in files if not drive_id(target / f.name)]
        if not missing:
            break
        time.sleep(4)
    for src in files:
        dst = target / src.name
        same = dst.read_bytes() == src.read_bytes()
        print(f"  {src.name:18s} {'identical' if same else 'DIFFERENT'}  "
              f"Drive ID {drive_id(dst) or 'MISSING'}")
    version = [line for line in (SOURCE / "__init__.py").read_text().splitlines()
               if line.startswith("__version__")][0]
    print(f"{len(changed)} file(s) rewritten; {version}")
    if missing:
        sys.exit(f"Drive has not registered: {missing}. Do not rely on Colab "
                 f"seeing this copy yet.")


if __name__ == "__main__":
    main()
