"""Build an offline bundle from three committed revisions and local token arrays."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def stage_inputs(folder, source, model):
    data = source / model
    cases = json.loads((data / "cases.json").read_text())
    dest = folder / "inputs" / model
    dest.mkdir(parents=True)
    cleaned = []
    for row in cases:
        name = row["case"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Unexpected input name: {name!r}")
        cleaned.append({k: row[k] for k in ("case", "history", "suffix", "sha256")})
        shutil.copyfile(data / (name + ".npy"), dest / (name + ".npy"))
    (dest / "cases.json").write_text(json.dumps(cleaned, indent=2) + "\n")


def build(args):
    if git(ROOT, "status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("Commit tracked harness changes before packaging.")
    rev = git(ROOT, "rev-parse", "HEAD")
    previous = args.reuse_bundle.resolve() if args.reuse_bundle else None
    if previous:
        if args.inputs:
            raise SystemExit("--reuse-bundle already supplies the inputs")
        checksums = set((previous / "SHA256SUMS").read_text().splitlines())
    inputs = previous / "inputs" if previous else (args.inputs or ROOT / "inputs")
    dest = ROOT / "dist"
    dest.mkdir(exist_ok=True)
    name = f"prefix-kv-{args.model}-{rev[:10]}"
    out = dest / (name + ".tar.gz")
    if previous and (dest / name).exists():
        raise SystemExit(f"Use the existing directory: {dest / name}")
    if not previous and out.exists():
        if sha256(out) != out.with_suffix(".gz.sha256").read_text().split()[0]:
            raise SystemExit("Bundle checksum mismatch. Preserve the file for inspection.")
        raise SystemExit(
            f"Bundle already exists: {out}. Move it before repackaging changed inputs."
        )
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp) / name
        folder.mkdir()
        # Export committed files only. Never copy local settings, logs, or a .git directory.
        git(
            ROOT,
            "archive",
            "--format=tar",
            "-o",
            str(Path(tmp) / "scripts.tar"),
            rev,
            "README.md",
            "EXPERIMENTS_950.md",
            "benchmarks",
            "analysis",
            "scripts",
            "tests",
            "configs",
            "run.sh",
            "revisions.json",
        )
        subprocess.run(
            ["tar", "-xf", str(Path(tmp) / "scripts.tar"), "-C", str(folder)], check=True
        )
        (folder / "harness-revision.txt").write_text(rev + "\n")
        revisions = json.loads((folder / "revisions.json").read_text())
        for arm in ("main", "dev"):
            sha = revisions[arm]
            if previous:
                shutil.copyfile(previous / (arm + ".tar.gz"), folder / (arm + ".tar.gz"))
                continue
            source = args.sglang.resolve()
            if (
                not re.fullmatch("[a-f0-9]{40}", sha)
                or git(source, "rev-parse", "--verify", sha + "^{commit}") != sha
            ):
                raise SystemExit(f"Missing SGLang revision for {arm}")
            git(
                source,
                "archive",
                "--format=tar.gz",
                "--prefix=" + arm + "/",
                "-o",
                str(folder / (arm + ".tar.gz")),
                sha,
            )
        for model in ("glm53", "hy4") if args.model == "both" else (args.model,):
            stage_inputs(folder, inputs, model)
        files = sorted(p for p in folder.rglob("*") if p.is_file())
        sums = "".join(f"{sha256(p)}  {p.relative_to(folder)}\n" for p in files)
        if previous:
            for row in sums.splitlines():
                path = row.split("  ", 1)[1]
                if path.startswith("inputs/") or path in ("main.tar.gz", "dev.tar.gz"):
                    if row not in checksums:
                        raise SystemExit(f"Previous bundle checksum mismatch: {path}")
        (folder / "SHA256SUMS").write_text(sums)
        for task in ("verify", "selftest"):
            subprocess.run(
                ["bash", "run.sh", task],
                cwd=folder,
                env={**os.environ, "PYTHON_BIN": sys.executable},
                check=True,
            )
        if previous:
            folder.rename(dest / name)
            print("Ready:", dest / name)
            return
        archive = Path(tmp) / out.name
        with tarfile.open(archive, "w:gz", compresslevel=4) as tf:
            for path in [*files, folder / "SHA256SUMS"]:
                info = tf.gettarinfo(str(path), arcname=str(path.relative_to(tmp)))
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                with path.open("rb") as f:
                    tf.addfile(info, f)
        digest = sha256(archive)
        archive.rename(out)
        out.with_suffix(".gz.sha256").write_text(f"{digest}  {out.name}\n")
        print(out, digest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument(
        "--sglang",
        type=Path,
        help="Checkout containing both commits in revisions.json",
    )
    origin.add_argument(
        "--reuse-bundle",
        type=Path,
        help="Build a runnable directory with verified archives and inputs from an extracted bundle",
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        help="Local folder with glm53/ and optionally hy4/",
    )
    parser.add_argument("--model", choices=("glm53", "both"), default="glm53")
    build(parser.parse_args())
