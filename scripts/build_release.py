"""Create and check the release from a clean filtered Git repository on Linux."""
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile
import zipfile


def run(*cmd, cwd=Path.cwd()):
    return subprocess.check_output(cmd, cwd=cwd)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def allowed(name):
    p = Path(name)
    return (not p.is_absolute() and ".." not in p.parts and
            not {".env", ".venv", "__pycache__", "data", "runs", ".git", "private-notes"} & set(p.parts)
            and not p.name.startswith(".env.") and
            p.suffix.lower() not in {".pt",".pth",".bin",".safetensors",".ckpt",".pyc",".parquet"})


def verify_checkout(root):
    run(sys.executable, "-I", "-S", "demo.py", cwd=root)
    run(sys.executable, "verify_v2.py", cwd=root)
    for script, expected in [
        (["-I", "-S", "analysis/demo_v1.py"], "logs/local/ci/demo.log"),
        (["-m", "analysis.verify_comparison"], "study/matched/independent.json"),
    ]:
        check(run(sys.executable, *script, cwd=root) == (root / expected).read_bytes(), expected)
    run(sys.executable, "-m", "unittest", "tests.test_links", "tests.test_docs",
        "tests.test_sources", "tests.test_verify_v2", cwd=root)


def build(target):
    check(not run("git","status","--porcelain"),"commit verified changes before packaging")
    rev = run("git","rev-parse","HEAD").decode().strip()
    paths = run("git","rev-list","--objects",rev).decode().splitlines()
    for row in paths:
        _, _, name = row.partition(" ")
        if name:
            check(allowed(name), "Excluded history entry "+name+"; use the filtered checkout")
    target.mkdir(parents=True,exist_ok=False)
    archive, bundle = target/"Temper-source.zip", target/"Temper.bundle"
    run("git","archive","--prefix=Temper/","--format=zip","-o",str(archive),rev)
    run("git","bundle","create",str(bundle),"main")
    run("git","bundle","verify",str(bundle))
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        base = Path(tmp)
        with zipfile.ZipFile(archive) as z:
            check(z.testzip() is None, "archive CRC")
            check(all(allowed(p) for p in z.namelist()),"excluded files")
            z.extractall(base)
        run("git","clone","-q",str(bundle),str(base/"clone"))
        check(run("git","rev-parse","HEAD",cwd=base/"clone").decode().strip()==rev,"wrong bundle revision")
        run("git","fsck","--full",cwd=base/"clone")
        tracked = run("git","ls-files","-z").decode().split("\0")[:-1]
        for name in tracked:
            a,b = base/"Temper"/name, base/"clone"/name
            check(not a.is_symlink() and not b.is_symlink() and a.read_bytes()==b.read_bytes(),name)
        for src in (base/"Temper",base/"clone"):
            verify_checkout(src)
    (target/"START.txt").write_text(
        "Temper · revision "+rev+"\n\nExtract Temper-source.zip and open Temper/README.md.\n"
        "From Temper run python3 -I -S demo.py. See docs/reproduce.md for setup.\n"
        "To restore Git history instead, run git clone Temper.bundle Temper-restored.\n"
        "Verify downloads with sha256sum -c SHA256SUMS.\n")
    (target/"SHA256SUMS").write_text("".join(
        hashlib.sha256(f.read_bytes()).hexdigest()+"  "+f.name+"\n"
        for f in [archive,bundle,target/"START.txt"]))
    print(rev,len(tracked),"tracked files match in ZIP and cloned bundle")


if __name__=="__main__":
    build(Path(sys.argv[1]).resolve())
