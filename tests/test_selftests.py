"""Run every tool's --self-test, so `python -m pytest` and `make check` check the same thing."""
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS = sorted(p for d in ("tools", "bench") for p in (ROOT / d).glob("*.py")
               if "--self-test" in p.read_text(encoding="utf-8"))


def test_tools_found():
    assert TOOLS, "no tool with a --self-test under tools/"


@pytest.mark.parametrize("tool", TOOLS, ids=lambda p: p.name)
def test_self_test(tool):
    r = subprocess.run([sys.executable, str(tool), "--self-test"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
