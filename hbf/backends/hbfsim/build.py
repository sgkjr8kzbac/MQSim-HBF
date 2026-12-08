"""Pinned HBFSim commit check, patch series application, and build cache."""
import fcntl
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from functools import partial
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
ROOT = PACKAGE.parent
HBFSIM_COMMIT = PACKAGE / "hbfsim.commit"
HBFSIM_PATCHES_DIR = PACKAGE / "patches" / "hbfsim"
PIN = HBFSIM_COMMIT.read_text().strip()
TARGETS = ("hbfsim", "hbfsim-reference")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def patch_series() -> list[Path]:
    """Patches in the order of hbf/patches/hbfsim/series; every *.patch must be listed once."""
    series_file = HBFSIM_PATCHES_DIR / "series"
    if not series_file.is_file():
        if list(HBFSIM_PATCHES_DIR.glob("*.patch")):
            raise ValueError("hbf/patches/hbfsim/series is missing")
        return []
    names = [
        line.split("#", 1)[0].strip()
        for line in series_file.read_text().splitlines()
        if line.split("#", 1)[0].strip()
    ]
    disk = sorted(p.name for p in HBFSIM_PATCHES_DIR.glob("*.patch"))
    if sorted(names) != disk or len(set(names)) != len(names):
        raise ValueError("hbf/patches/hbfsim/series must list every patch file exactly once")
    return [HBFSIM_PATCHES_DIR / name for name in names]


def _has_targets(build_dir):
    return all((build_dir / target).is_file() and os.access(build_dir / target, os.X_OK) for target in TARGETS)


def _build_variant(cache_root, work_dir, build_dir, patches, lock_fd):
    # Keep the lock held while a child can still write to the cache.
    run = partial(subprocess.run, stdout=2, check=True, pass_fds=(lock_fd,))
    mirror = cache_root / "src"
    repo_url = os.environ.get("HBFSIM_REPO_URL") or "https://github.com/FlashLabAE/HBFSim.git"
    with tempfile.TemporaryDirectory(prefix=".hbf-build-", dir=cache_root) as tmp:
        stage = Path(tmp)
        if not mirror.exists():
            clone = stage / "src"
            run(["git", "clone", "--", repo_url, str(clone)])
            clone.rename(mirror)
        have_pin = subprocess.run(["git", "-C", str(mirror), "cat-file", "-e", PIN + "^{commit}"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        if not have_pin:
            run(["git", "-C", str(mirror), "fetch", "origin", PIN])
        source_tree = subprocess.check_output(
            ["git", "-C", str(mirror), "rev-parse", "--verify", PIN + "^{tree}"], text=True
        ).strip()

        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True)
        archive = stage / "source.tar"
        run(["git", "-C", str(mirror), "archive", "-o", str(archive), PIN])
        run(["tar", "-xf", str(archive)], cwd=work_dir)
        if patches:
            staged = []
            for name, content in patches:
                patch = stage / name
                patch.write_bytes(content)
                staged.append(str(patch))
            run(["git", "apply", *staged], cwd=work_dir,
                env={**os.environ, "GIT_CEILING_DIRECTORIES": str(cache_root)})

        generator = ["-G", "Ninja"] if shutil.which("ninja") else []
        run(
            ["cmake", "-S", str(work_dir), "-B", str(build_dir), *generator,
             "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF",
             f"-DHBFSIM_PINNED_SOURCE_COMMIT={PIN}", f"-DHBFSIM_PINNED_SOURCE_TREE={source_tree}",
             f"-DHBFSIM_PINNED_SOURCE_DIRTY={int(bool(patches))}"],
        )
        run(
            ["cmake", "--build", str(build_dir), "--target", "hbfsim", "hbfsim_reference",
             "-j", str(len(os.sched_getaffinity(0)))],
        )


def _publish_compatibility_path(compat, build_dir):
    """Keep the historic short-pin path usable for scripts that invoke a binary directly."""
    target = os.path.relpath(build_dir, compat.parent)
    if compat.is_symlink() and os.readlink(compat) == target:
        return
    compat.parent.mkdir(parents=True, exist_ok=True)
    if compat.exists() and not compat.is_symlink():
        # Older caches built directly here. Preserve their artifacts during migration.
        archive = Path(tempfile.mkdtemp(prefix="legacy-", dir=compat.parent))
        compat.rename(archive / "build")
    with tempfile.TemporaryDirectory(prefix=".hbf-link-", dir=compat.parent) as tmp:
        link = Path(tmp) / "build"
        link.symlink_to(target, target_is_directory=True)
        link.replace(compat)


def build(cache=None, target="hbfsim") -> Path:
    """Return one immutable build selected by pinned commit and ordered patch contents."""
    if target not in TARGETS:
        raise ValueError(f"Unknown HBFSim target {target!r}; expected 'hbfsim' or 'hbfsim-reference'")
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", PIN):
        raise ValueError("hbf/hbfsim.commit must contain a full Git commit hash")
    patches = [(path.name, path.read_bytes()) for path in patch_series()]
    fingerprint = hashlib.sha256(f"{PIN}\n".encode())
    for name, content in patches:
        fingerprint.update(f"{hashlib.sha256(content).hexdigest()}  {name}\n".encode())
    digest = fingerprint.hexdigest()
    cache_root = Path(cache or os.environ.get("HBFSIM_CACHE_DIR") or ROOT / ".build" / "hbfsim").resolve()
    work_dir = cache_root / "builds" / digest
    build_dir = work_dir / "build"
    stamp = build_dir / ".built.sha256"

    cache_root.mkdir(parents=True, exist_ok=True)
    with (cache_root / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (stamp.is_file() and stamp.read_text().strip() == digest and _has_targets(build_dir)):
            _build_variant(cache_root, work_dir, build_dir, patches, lock.fileno())
            if not _has_targets(build_dir):
                raise FileNotFoundError(f"HBFSim build did not produce both binaries in {build_dir}")
            stamp.write_text(digest + "\n")
        _publish_compatibility_path(cache_root / PIN[:12] / "build", build_dir)
    return build_dir / target


def version(patches=None) -> dict:
    """Return HBFSim commit, patch SHA-256 map, and repository provenance for ``meta.json``."""
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    all_patches = patch_series()
    return {
        "hbfsim_commit": PIN,
        "repository_commit": rev.stdout.strip() or None,
        "working_tree_modified": bool(status.stdout.strip()),
        "patches_enabled": list(patches) if patches is not None else [p.name for p in all_patches],
        "patch_sha256": {p.name: sha256(p) for p in all_patches},
    }


if __name__ == "__main__":
    print(build().parent)
