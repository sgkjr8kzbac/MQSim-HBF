"""HBFSim session transport with a small stand-in for the native process."""

import os
import sys
from textwrap import dedent

import pytest

from hbf.backends.hbfsim.run import HbfSimError, HbfSimSession


@pytest.fixture
def engine(tmp_path):
    def start(script):
        binary = tmp_path / "fake-hbfsim"
        binary.write_text(
            f"#!{sys.executable}\n"
            "import os, sys, time\n"
            "from pathlib import Path\n"
            "Path('engine.pid').write_text(str(os.getpid()))\n"
            + dedent(script)
        )
        binary.chmod(0o755)
        return HbfSimSession(tmp_path / "unused.cfg", tmp_path, binary=binary, timeout_s=0.75)

    return start


def assert_reaped(directory):
    pid = int((directory / "engine.pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_session_drains_diagnostics_without_blocking(engine, tmp_path):
    session = engine("""
        sys.stderr.write('startup diagnostics\\n' * 10000)
        sys.stderr.flush()
        print('{"result":"ready"}', flush=True)
        if sys.stdin.readline() == 'QUIT\\n':
            print('{"result":"stopped"}', flush=True)
    """)
    assert session.ready_receipt["result"] == "ready"
    assert session.close() == {"result": "stopped"}
    assert session.close() is None
    assert_reaped(tmp_path)


@pytest.mark.parametrize(("response", "message"), [
    ("print('[]', flush=True)", "expected a JSON object"),
    ("print('{', end='', flush=True)", "deadline exceeded"),
    ("print('{', end='', flush=True); os.close(1)", "closed stdout"),
])
def test_failed_startup_reports_stderr_and_reaps(engine, tmp_path, response, message):
    with pytest.raises(HbfSimError, match=f"startup failed.*{message}.*fixture diagnostics"):
        engine("print('fixture diagnostics', file=sys.stderr, flush=True)\n"
               f"{response}\n"
               "time.sleep(30)\n")
    assert_reaped(tmp_path)


def test_command_timeout_covers_blocked_input(engine, tmp_path):
    with engine("""
        print('{"result":"ready"}', flush=True)
        time.sleep(30)
    """) as session:
        with pytest.raises(HbfSimError, match="command failed.*deadline exceeded"):
            session.run_batch("large", [
                (str(k), "HBF_PHYSICAL", "R", k * 4096, 4096, 0.0) for k in range(20000)
            ])
    assert_reaped(tmp_path)


def test_physical_batch_rejects_truncated_columns_before_sending(engine):
    with engine("""
        print('{"result":"ready"}', flush=True)
        for line in sys.stdin:
            if line == 'QUIT\\n':
                print('{"result":"stopped"}', flush=True)
                break
            if line.startswith('END '):
                print('{"result":"pass"}', flush=True)
    """) as session:
        with pytest.raises(ValueError, match="zip"):
            session.run_physical_batch("bad", "b", ["R"], [0, 4096], [4096, 4096])
        assert session.run_physical_batch("ok", "r", ["R", "R"], [0, 4096], [4096, 4096])["result"] == "pass"


def test_shutdown_reaps_child_that_acknowledges_quit_but_keeps_running(engine, tmp_path):
    session = engine("""
        print('{"result":"ready"}', flush=True)
        if sys.stdin.readline() == 'QUIT\\n':
            print('{"result":"stopped"}', flush=True)
        time.sleep(30)
    """)
    with pytest.raises(HbfSimError, match="did not exit after its shutdown receipt"):
        session.close()
    assert_reaped(tmp_path)


@pytest.mark.parametrize("returncode", [0, 7])
def test_premature_exit_after_final_command_fails_the_session(engine, tmp_path, returncode):
    session = engine(f"""
        print('{{"result":"ready"}}', flush=True)
        if sys.stdin.readline() == 'WEAR_SNAPSHOT final\\n':
            print('{{"result":"pass","wear_snapshot":{{}}}}', flush=True)
        print('exited after the snapshot', file=sys.stderr, flush=True)
        sys.exit({returncode})
    """)
    with pytest.raises(HbfSimError, match=rf"before QUIT.*rc={returncode}.*exited after the snapshot"):
        with session:
            assert session.wear_snapshot()["workload_erases"] == 0
            assert session._proc.wait(timeout=2) == returncode
    assert session.close() is None
    assert_reaped(tmp_path)
