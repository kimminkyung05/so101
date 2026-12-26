"""dist/so101.zip for Colab, without pushing to GitHub. Holds the files Git tracks or would track: no data, results, weights,
environments or anything else in .gitignore."""
import subprocess
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args) -> str:
    return subprocess.run(["git", "-c", "core.quotepath=off", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout


if __name__ == "__main__":
    files = sorted({f for f in git("ls-files", "-co", "--exclude-standard").splitlines() if (ROOT / f).is_file()})
    out = ROOT / "dist" / "so101.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(ROOT / f, f"so101/{f}")
        z.writestr("so101/SOURCE.txt", f"zip made {time.strftime('%Y-%m-%d %H:%M')} from the working folder on top of commit {git('rev-parse', 'HEAD').strip()}\n")
    print(f"{out}: {len(files)} files, {out.stat().st_size / 1e6:.1f} MB")
