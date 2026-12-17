"""pramaan.kaggle_diag without CUDA: the flashinfer-identical link command, ldconfig parsing, the libcuda.so shim rule,
and the diagnose() flow (commands simulated; only tmp_path is written)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan import kaggle_diag as kd  # noqa: E402

LDCONFIG = """\t4 libs found in cache `/etc/ld.so.cache'
\tlibcudart.so.12 (libc6,x86-64) => /usr/local/cuda/lib64/libcudart.so.12
\tlibcudart.so (libc6,x86-64) => /usr/local/cuda/lib64/libcudart.so
\tlibcuda.so.1 (libc6,x86-64) => {so1}
"""
LD_ERROR = "/usr/bin/ld: cannot find -lcuda: No such file or directory\ncollect2: error: ld returned 1 exit status\n"


def test_link_command_is_flashinfers():
    """flashinfer 0.7.3 cpp_ext.py:273-279 + :346: $cxx $in -shared -L$cuda_home/lib64 -L$cuda_home/lib64/stubs
    -lcudart -lcuda -o $out; nvcc compile with -fPIC for sm_75."""
    comp, link, so = kd.link_commands(Path("/w"), "/usr/local/cuda", cxx="c++")
    assert link[0] == "c++" and link[2:] == ["-shared", "-L/usr/local/cuda/lib64", "-L/usr/local/cuda/lib64/stubs",
                                             "-lcudart", "-lcuda", "-o", str(so)]
    assert comp[0] == "/usr/local/cuda/bin/nvcc" and "-arch=sm_75" in comp and "--compiler-options=-fPIC" in comp
    assert "__global__ void pramaan_empty_kernel() {}" in kd.LINK_TEST_CU


def test_cuda_home_follows_flashinfer_order(monkeypatch):
    monkeypatch.setenv("CUDA_HOME", "/opt/cudaX")
    assert kd.cuda_home() == "/opt/cudaX"
    monkeypatch.delenv("CUDA_HOME")
    monkeypatch.setenv("CUDA_PATH", "/opt/cudaY")
    assert kd.cuda_home() == "/opt/cudaY"


def test_parse_ldconfig():
    libs = kd.parse_ldconfig(LDCONFIG.format(so1="/usr/lib/x86_64-linux-gnu/libcuda.so.1"))
    assert libs["libcuda.so.1"] == ["/usr/lib/x86_64-linux-gnu/libcuda.so.1"] and "libcuda.so" not in libs
    assert libs["libcudart.so"] == ["/usr/local/cuda/lib64/libcudart.so"]


def test_shim_applies_only_when_lcuda_is_missing_and_so1_exists():
    ld = LDCONFIG.format(so1="/drv/libcuda.so.1")
    yes = kd.shim_decision(LD_ERROR, ld, "libcudart.so\n", exists=lambda p: p == "/drv/libcuda.so.1")
    assert yes == {"apply": True, "target": "/drv/libcuda.so.1", "reason": "libcuda.so is missing but /drv/libcuda.so.1 exists"}
    assert not kd.shim_decision("undefined reference to `foo'", ld, "", exists=lambda p: True)["apply"]
    assert not kd.shim_decision(LD_ERROR, ld, "libcuda.so\nlibnvidia-ml.so\n", exists=lambda p: True)["apply"]
    assert not kd.shim_decision(LD_ERROR, ld + "\tlibcuda.so (libc6,x86-64) => /x/libcuda.so\n", "", exists=lambda p: True)["apply"]
    assert not kd.shim_decision(LD_ERROR, ld, "", exists=lambda p: False)["apply"]          # no libcuda.so.1 file
    assert not kd.shim_decision(LD_ERROR, "", "", exists=lambda p: True)["apply"]


def _symlinks_ok(tmp_path):
    try:
        os.symlink(tmp_path, tmp_path / "probe")
        (tmp_path / "probe").unlink()
        return True
    except (OSError, NotImplementedError):
        return False


def _symlink_support(tmp_path, monkeypatch) -> bool:
    """Real symlinks where the OS allows them (Linux / Kaggle); otherwise os.symlink in kaggle_diag is replaced by a
    stub that records the target in a file, so the decision and retry logic still runs. Returns True if real."""
    if _symlinks_ok(tmp_path):
        return True
    def fake_symlink(target, link):
        Path(link).write_text(f"SYMLINK -> {target}", encoding="utf-8")
    monkeypatch.setattr(kd.os, "symlink", fake_symlink)
    return False


def _is_link(p: Path) -> bool:
    return p.is_symlink() or (p.is_file() and p.read_text(encoding="utf-8").startswith("SYMLINK -> "))


def _fake_commands(monkeypatch, so1, retry_ok=True):
    calls = []
    def fake_run(cmd, env=None, cwd=None, shell=False, echo=print):
        calls.append(cmd)
        out = LDCONFIG.format(so1=so1) if "ldconfig" in str(cmd) else "libcudart.so\n"
        return {"cmd": str(cmd), "exit": 0, "output": out}
    def fake_link_test(work, home, env=None, echo=print):
        shim = (env or {}).get("LIBRARY_PATH", "")
        if shim:
            calls.append(("link with LIBRARY_PATH", shim))
            ok = retry_ok and _is_link(Path(shim.split(os.pathsep)[0]) / "libcuda.so")
            return {"compile": {"exit": 0}, "link": {"exit": 0 if ok else 1, "output": "" if ok else LD_ERROR}, "ok": ok}
        return {"compile": {"exit": 0}, "link": {"exit": 1, "output": LD_ERROR}, "ok": False}
    monkeypatch.setattr(kd, "run", fake_run)
    monkeypatch.setattr(kd, "link_test", fake_link_test)
    return calls


def test_diagnose_makes_private_shim_and_passes_library_path_only_if_retry_links(tmp_path, monkeypatch):
    real = _symlink_support(tmp_path, monkeypatch)
    so1 = tmp_path / "driver" / "libcuda.so.1"
    so1.parent.mkdir()
    so1.write_bytes(b"\x7fELF")
    _fake_commands(monkeypatch, str(so1))
    rep = kd.diagnose(tmp_path / "work", echo=lambda *_: None)
    shim = tmp_path / "work" / "libcuda_shim" / "libcuda.so"
    assert rep["shim_decision"]["apply"] and rep["actions"] == [{"action": "symlink", "link": str(shim), "target": str(so1)}]
    assert _is_link(shim)
    assert (os.readlink(shim) == str(so1)) if real else shim.read_text(encoding="utf-8") == f"SYMLINK -> {so1}"
    assert rep["link_test_retry"]["ok"] and rep["worker_env"]["LIBRARY_PATH"].split(os.pathsep)[0] == str(shim.parent)
    assert sorted(p.name for p in (tmp_path / "work").iterdir()) == ["libcuda_shim"]     # nothing else written


def test_diagnose_gives_no_worker_env_when_the_retry_still_fails(tmp_path, monkeypatch):
    _symlink_support(tmp_path, monkeypatch)
    so1 = tmp_path / "libcuda.so.1"
    so1.write_bytes(b"x")
    _fake_commands(monkeypatch, str(so1), retry_ok=False)
    rep = kd.diagnose(tmp_path / "work", echo=lambda *_: None)
    assert rep["link_test_retry"]["ok"] is False and rep["worker_env"] == {}


def test_diagnose_changes_nothing_when_the_link_fails_for_another_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(kd, "run", lambda cmd, **k: {"cmd": str(cmd), "exit": 0, "output": ""})
    monkeypatch.setattr(kd, "link_test", lambda work, home, env=None, echo=print: {
        "compile": {"exit": 0}, "link": {"exit": 1, "output": "undefined reference to `cudaLaunchKernel'"}, "ok": False})
    rep = kd.diagnose(tmp_path / "work", echo=lambda *_: None)
    assert rep["actions"] == [] and rep["worker_env"] == {} and not rep["shim_decision"]["apply"]
    assert not (tmp_path / "work").exists()


def test_diagnose_passes_without_changes_when_the_link_works(tmp_path, monkeypatch):
    monkeypatch.setattr(kd, "run", lambda cmd, **k: {"cmd": str(cmd), "exit": 0, "output": ""})
    monkeypatch.setattr(kd, "link_test", lambda work, home, env=None, echo=print: {
        "compile": {"exit": 0}, "link": {"exit": 0, "output": ""}, "ok": True})
    rep = kd.diagnose(tmp_path / "work", echo=lambda *_: None)
    assert rep["link_test"]["ok"] and rep["actions"] == [] and rep["worker_env"] == {} and "shim_decision" not in rep


def test_run_keeps_the_full_output():
    long = "y" * 20000
    res = kd.run([sys.executable, "-c", f"import sys; sys.stdout.write('{long}'); sys.exit(3)"], echo=lambda *_: None)
    assert res["exit"] == 3 and res["output"] == long
    assert kd.run(["pramaan-no-such-binary-xyz"], echo=lambda *_: None)["exit"] is None


# --------------------------------------------------------------------------- FIX 1 (smoke run 2): find the real driver

SMOKE2_LDCONFIG = ("\tlibcudart.so.13 (libc6,x86-64) => /usr/local/cuda/targets/x86_64-linux/lib/libcudart.so.13\n"
                   "\tlibcudart.so (libc6,x86-64) => /usr/local/cuda/targets/x86_64-linux/lib/libcudart.so\n")


def _smoke2_commands(monkeypatch, retry_ok=True):
    """Smoke run 2 as logged: empty stubs dir, ldconfig lists libcudart only, the link cannot find -lcuda."""
    def fake_run(cmd, env=None, cwd=None, shell=False, echo=print):
        return {"cmd": str(cmd), "exit": 0, "output": SMOKE2_LDCONFIG if "ldconfig" in str(cmd) else ""}
    def fake_link_test(work, home, env=None, echo=print):
        shim = (env or {}).get("LIBRARY_PATH", "")
        if shim and retry_ok and _is_link(Path(shim.split(os.pathsep)[0]) / "libcuda.so"):
            return {"compile": {"cmd": "nvcc", "exit": 0, "output": ""}, "link": {"cmd": "c++", "exit": 0, "output": ""},
                    "ok": True}
        return {"compile": {"cmd": "nvcc", "exit": 0, "output": ""},
                "link": {"cmd": "c++ x.o -lcuda", "exit": 1, "output": LD_ERROR}, "ok": False}
    monkeypatch.setattr(kd, "run", fake_run)
    monkeypatch.setattr(kd, "link_test", fake_link_test)


def test_smoke2_shim_targets_the_library_ctypes_actually_mapped(tmp_path, monkeypatch):
    real = _symlink_support(tmp_path, monkeypatch)
    drv = tmp_path / "nvidia" / "lib64" / "libcuda.so.580.178.04"
    drv.parent.mkdir(parents=True)
    drv.write_bytes(b"\x7fELF")
    _smoke2_commands(monkeypatch)
    probe = lambda echo: {"loaded": True, "error": None, "maps": [str(drv)], "realpaths": [str(drv)]}
    rep = kd.diagnose(tmp_path / "work", echo=lambda *_: None, search_dirs=(str(tmp_path / "none"),), probe=probe)
    shim = tmp_path / "work" / "libcuda_shim" / "libcuda.so"
    assert rep["libcuda_candidates"] == [str(drv)] and rep["shim_decision"]["target"] == str(drv)
    assert (os.readlink(shim) == str(drv)) if real else shim.read_text(encoding="utf-8") == f"SYMLINK -> {drv}"
    assert rep["link_ok"] and rep["worker_env"]["LIBRARY_PATH"].split(os.pathsep)[0] == str(shim.parent)
    kd.require_link_ok(rep)                                                  # does not raise


def test_smoke2_falls_back_to_the_directory_search(tmp_path, monkeypatch):
    _symlink_support(tmp_path, monkeypatch)
    d = tmp_path / "usr_lib64_nvidia"
    d.mkdir()
    (d / "libcuda.so.1").write_bytes(b"x")
    (d / "libcudart.so.13").write_bytes(b"x")                            # never a candidate
    _smoke2_commands(monkeypatch)
    probe = lambda echo: {"loaded": False, "error": "libcuda.so.1: cannot open shared object file", "maps": [],
                          "realpaths": []}
    rep = kd.diagnose(tmp_path / "work", echo=lambda *_: None, search_dirs=(str(tmp_path / "missing"), str(d)),
                      probe=probe)
    assert rep["libcuda_dirs"][str(tmp_path / "missing")] is None
    assert [h["name"] for h in rep["libcuda_dirs"][str(d)]] == ["libcuda.so.1"]
    assert rep["shim_decision"]["target"] == str(d / "libcuda.so.1") and rep["link_ok"]


def test_smoke2_nothing_found_stops_with_the_full_linker_output(tmp_path, monkeypatch):
    _smoke2_commands(monkeypatch)
    probe = lambda echo: {"loaded": False, "error": "not found", "maps": [], "realpaths": []}
    rep = kd.diagnose(tmp_path / "work", echo=lambda *_: None, search_dirs=(str(tmp_path / "x"),), probe=probe)
    assert not rep["shim_decision"]["apply"] and rep["link_ok"] is False and rep["worker_env"] == {}
    with __import__("pytest").raises(kd.LinkFailed) as e:
        kd.require_link_ok(rep)
    assert "cannot find -lcuda" in str(e.value) and "c++ x.o -lcuda" in str(e.value)


def test_retry_failure_also_stops(tmp_path, monkeypatch):
    _symlink_support(tmp_path, monkeypatch)
    drv = tmp_path / "libcuda.so.1"
    drv.write_bytes(b"x")
    _smoke2_commands(monkeypatch, retry_ok=False)
    probe = lambda echo: {"loaded": True, "error": None, "maps": [str(drv)], "realpaths": [str(drv)]}
    rep = kd.diagnose(tmp_path / "work", echo=lambda *_: None, search_dirs=(), probe=probe)
    assert rep["actions"] and rep["link_ok"] is False
    with __import__("pytest").raises(kd.LinkFailed, match="link_test_retry link"):
        kd.require_link_ok(rep)


def test_candidates_order_stubs_and_duplicates(tmp_path):
    a = tmp_path / "a" / "libcuda.so.580.1"
    b = tmp_path / "b" / "libcuda.so.1"
    stub = tmp_path / "cuda" / "lib64" / "stubs" / "libcuda.so.1"
    for p in (a, b, stub):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    hits = {str(b.parent): [{"path": str(b), "name": "libcuda.so.1"}],
            str(stub.parent): [{"path": str(stub), "name": "libcuda.so.1"}],
            str(a.parent): [{"path": str(a), "name": "libcuda.so.580.1"}]}
    probe = {"maps": [str(a), str(tmp_path / "gone" / "libcuda.so.1")]}
    ld = LDCONFIG.format(so1=str(b))
    got = kd.libcuda_candidates(probe, hits, ld, stubs_dir=str(stub.parent))
    assert got == [str(a), str(b)]                     # mapped file first; stub, missing file and duplicate dropped


def test_probe_parses_the_subprocess_line(monkeypatch):
    line = 'LIBCUDA_PROBE {"loaded": true, "error": null, "maps": ["/usr/lib64-nvidia/libcuda.so.580.178.04"], ' \
           '"realpaths": ["/usr/lib64-nvidia/libcuda.so.580.178.04"]}'
    monkeypatch.setattr(kd, "run", lambda cmd, **k: {"cmd": "python -c", "exit": 0, "output": line + "\n"})
    pr = kd.probe_libcuda(echo=lambda *_: None)
    assert pr["loaded"] and pr["maps"] == ["/usr/lib64-nvidia/libcuda.so.580.178.04"] and pr["exit"] == 0
    compile(kd.CTYPES_PROBE, "<probe>", "exec")
    assert 'ctypes.CDLL("libcuda.so.1")' in kd.CTYPES_PROBE and "/proc/self/maps" in kd.CTYPES_PROBE
    assert kd.LIBCUDA_SEARCH_DIRS == ("/usr/local/nvidia/lib64", "/usr/local/nvidia/lib", "/usr/lib64-nvidia",
                                      "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/local/cuda/compat",
                                      "/usr/local/cuda/lib64")
