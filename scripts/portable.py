"""Package a verified GitHub checkout for a private browser-only Colab session."""

import base64
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat as nb


def build(destination):
    remote = subprocess.check_output(
        ["git", "remote", "get-url", "origin"], text=True
    ).strip()
    if remote != "https://github.com/Cyrax321/creative-lfm.git":
        raise ValueError("Verify the intended private repository first.")
    with tempfile.TemporaryDirectory() as folder:
        checkout = Path(folder) / "checkout"
        subprocess.run(
            [
                "git",
                "clone",
                "-q",
                "--single-branch",
                "--branch",
                "main",
                remote,
                checkout,
            ],
            check=True,
        )

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=checkout)

        sha = git("rev-parse", "HEAD").decode().strip()
        snapshot = git(
            "archive",
            "--format=zip",
            "HEAD",
            "src",
            "configs",
            "data",
            "requirements.txt",
            "LICENSE",
        )
        book = nb.read(checkout / "notebooks/train_lfm_creative.ipynb", 4)
    book.metadata["accelerator"] = "GPU"
    book.metadata["colab"]["name"] = destination.name
    book.cells[0].source = f"""## 1. Syllune 1 · 230M Write · private Colab run

Snapshot from [GitHub]({remote[:-4]}/commit/{sha}). The private source is included so this copy can run without a GitHub token. Keep the notebook private. Run through section 12 and inspect the preflight. Only then set TRAIN to True and run sections 13–21. Private Hub backup is separate."""
    book.cells[
        4
    ].source = "## 3. Verify the GitHub source snapshot\n\nThe source archive below contains project files only. Its SHA-256 is checked before extraction."
    book.cells[
        5
    ].source = f"SHA = {sha!r}\nEXPECTED = {hashlib.sha256(snapshot).hexdigest()!r}\nARCHIVE = {base64.b64encode(snapshot).decode()!r}"
    book.cells[
        6
    ].source = "## 4. Check GitHub connectivity and load the verified checkout"
    book.cells[7].source = """import base64, io, zipfile, urllib.request
with urllib.request.urlopen('https://github.com',timeout=30) as response:
    print('GitHub',response.status)
snapshot=base64.b64decode(ARCHIVE)
assert hashlib.sha256(snapshot).hexdigest()==EXPECTED
WORK=Path(tempfile.mkdtemp(dir='/content'))
with zipfile.ZipFile(io.BytesIO(snapshot)) as z:
    z.extractall(WORK)
if globals().get('IMPORTED_SHA',SHA)!=SHA: raise RuntimeError('Restart session for changed code.')
os.chdir(WORK)
sys.path.insert(0,str(WORK))
print(SHA)"""
    book.cells[25].source = (
        """TRAIN = False  # Set True after reviewing preflight, then run from here.
if TRAIN:
    assert json.loads(receipt.read_text())['identity']==identity
    assert DEVICE=='cuda'
"""
        + book.cells[25].source
    )
    for cell in book.cells:
        if cell.cell_type == "code":
            compile(cell.source, "cell", "exec")
    nb.validate(book)
    nb.write(book, destination)
    print(sha, destination)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
