"""Both build entry points must share a cache without replacing another build."""
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from hbf.device.config import ROOT


@pytest.fixture
def cache_fixture(tmp_path):
    upstream = tmp_path / "upstream"
    upstream.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(upstream), *args], text=True, timeout=10)

    git("init", "-q")
    marker = upstream / "marker"
    marker.write_text("original\n")
    git("add", "marker")
    git("-c", "user.name=Builder", "-c", "user.email=builder@localhost",
        "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
    pin = git("rev-parse", "HEAD").strip()
    a, b = (tmp_path / name for name in ("a checkout", "b checkout"))
    for checkout in (a, b):
        script = checkout / "scripts" / "hbfsim_build.sh"
        script.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "scripts" / script.name, script)
        shutil.copytree(ROOT / "hbf", checkout / "hbf", ignore=shutil.ignore_patterns("mqsim", "__pycache__"))
        (checkout / "hbf/hbfsim.commit").write_text(pin + "\n")
        patches = checkout / "hbf/patches/hbfsim"
        shutil.rmtree(patches)
        patches.mkdir(parents=True)
        (patches / "series").write_text("variant.patch\n")

    def write_patch(checkout, label):
        marker.write_text(label + "\n")
        (checkout / "hbf/patches/hbfsim/variant.patch").write_text(git("diff", "--", "marker"))

    for checkout in (a, b):
        write_patch(checkout, "first")

    cache = tmp_path / "shared cache"
    cache.mkdir()
    subprocess.run(["git", "clone", "-q", str(upstream), str(cache / "src")], check=True, timeout=10)
    tools = tmp_path / "tools"
    tools.mkdir()
    simulated_cmake = tools / "cmake"
    simulated_cmake.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if args[0] == '--build':\n"
        "    dst = Path(args[1])\n"
        "    label = (dst.parent / 'marker').read_text()\n"
        "    with open(os.environ['BUILD_CALLS'], 'a') as stream:\n"
        "        stream.write(label)\n"
        "    time.sleep(.05)\n"
        "    if os.environ.get('FAIL_BUILD'):\n"
        "        sys.exit(1)\n"
        "    for name in ('hbfsim', 'hbfsim-reference'):\n"
        "        (dst / name).write_text(label)\n"
        "        (dst / name).chmod(0o755)\n"
        "    print('Compiler output')\n"
        "else:\n"
        "    Path(args[args.index('-B') + 1]).mkdir(parents=True)\n"
    )
    simulated_cmake.chmod(0o755)
    calls = tmp_path / "calls"
    env = {**os.environ, "PATH": str(tools) + os.pathsep + os.environ["PATH"],
           "HBFSIM_CACHE_DIR": str(cache), "BUILD_CALLS": str(calls), "HBFSIM_REPO_URL": str(upstream)}
    return a, b, pin, cache, env, calls, write_patch


def _shell(checkout):
    return ["bash", str(checkout / "scripts/hbfsim_build.sh")]


def test_shell_and_python_share_one_build_across_checkouts(cache_fixture):
    a, b, pin, cache, env, calls, _ = cache_fixture
    python = [sys.executable, "-c", "import sys; from hbf.backends.hbfsim.build import build;"
              " print(build(cache=sys.argv[1]).parent)", str(cache)]
    with ThreadPoolExecutor(max_workers=1) as executor:
        shell_job = executor.submit(subprocess.run, _shell(a), env=env, capture_output=True, text=True, timeout=10)
        py = subprocess.run(python, cwd=b, env=env, capture_output=True, text=True, timeout=10)
        shell = shell_job.result()
    assert shell.returncode == 0, shell.stderr
    assert py.returncode == 0, py.stderr
    assert shell.stdout == py.stdout
    assert calls.read_text().splitlines() == ["first"]
    assert (cache / pin[:12] / "build" / "hbfsim-reference").read_text() == "first\n"


def test_patch_changes_and_failed_variants_preserve_previous_builds(cache_fixture):
    a, b, pin, cache, env, calls, write_patch = cache_fixture
    compat = cache / pin[:12] / "build"
    compat.mkdir(parents=True)
    (compat / "old-receipt").write_text("legacy")

    def run(checkout):
        return Path(subprocess.check_output(_shell(checkout), env=env, text=True, timeout=10).strip())

    first = run(a)
    write_patch(b, "second")
    second = run(b)
    assert second != first
    assert (first / "hbfsim").read_text() == "first\n"
    assert (second / "hbfsim").read_text() == "second\n"
    assert compat.resolve() == second
    assert next(compat.parent.glob("legacy-*/build/old-receipt")).read_text() == "legacy"

    write_patch(b, "third")
    failed = subprocess.run(_shell(b), env={**env, "FAIL_BUILD": "1"}, text=True, capture_output=True, timeout=10)
    assert failed.returncode != 0
    assert compat.resolve() == second
    assert run(b) != second
    assert run(a) == first
    assert calls.read_text().splitlines() == ["first", "second", "third", "third"]
