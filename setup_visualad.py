"""Fetch only the two upstream VisualAD modules used by ScaleTrace."""

from pathlib import Path
import subprocess
import hashlib
import tempfile

revision = "ba7a866e62eebeeda52a9f85f4d8388f691042d8"
with tempfile.TemporaryDirectory() as tmp:

    def git(*args):
        return subprocess.check_output(["git", "-C", tmp, *args])

    git("init", "-q")
    git("fetch", "--depth=1", "https://github.com/7HHHHH/VisualAD.git", revision)
    Path("utils").mkdir(exist_ok=True)
    for name in ["feature_transform", "spatial_cross_attention"]:
        p = Path("utils", name + ".py")
        data = git("show", revision + ":" + p.as_posix())
        if p.exists() and p.read_bytes() != data:
            raise FileExistsError(p)
        p.write_bytes(data)
        print(p, hashlib.sha256(data).hexdigest())
