"""The Rust/WebAssembly damage calc (calc/, sim/calc/pokecalc.wasm) gives @smogon/calc's numbers:
runs sim/test/fastcalc.test.mjs (random matchups vs @smogon/calc, and the pinned version)."""
import shutil
import subprocess

import pytest

from pokebot.sim.worker import SIM_DIR

needs_node = pytest.mark.skipif(
    shutil.which("node") is None or not (SIM_DIR / "node_modules" / "@smogon" / "calc").exists(),
    reason="needs Node and `npm install` in sim/",
)


@needs_node
def test_node_fastcalc_tests():
    r = subprocess.run(["node", "--test", "test/fastcalc.test.mjs"], cwd=SIM_DIR, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]
