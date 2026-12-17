"""Linker diagnosis for the flashinfer JIT failure of Kaggle run 1 (standard library only; runs before vLLM loads).

Kaggle run 1: flashinfer 0.7.3's JIT build of its "norm" module failed at the link step
    c++ <objs> -shared -L/usr/local/cuda/lib64 -L/usr/local/cuda/lib64/stubs -lcudart -lcuda -o norm.so
with exit code 1 (the linker's message was cut off). diagnose() isolates that step:
  a) prints the toolchain: libcuda / libcudart in the stubs dir and in the ldconfig cache, nvcc, c++, python;
  b) compiles a .cu file with one empty kernel with nvcc -arch=sm_75 and links it into a shared library with the
     exact flashinfer link command (flashinfer/jit/cpp_ext.py:273-279 ldflags, :346 "rule link: $cxx $in $ldflags
     -o $out"; cxx = $CXX or "c++", flashinfer/jit/core.py:698; cuda_home from cpp_ext.get_cuda_path, :48-62),
     printing the full output and exit code of each command;
  c) only if that link fails with "cannot find -lcuda": finds the real driver library (FIX 1, smoke run 2, where
     /usr/local/cuda/lib64/stubs was empty and `ldconfig -p` listed no libcuda at all although nvidia-smi and torch
     worked), every step printed:
       1. a subprocess loads ctypes.CDLL("libcuda.so.1") and prints every libcuda path in its /proc/self/maps
          (the file the dynamic loader really opened: probe_libcuda);
       2. lists libcuda* in LIBCUDA_SEARCH_DIRS (search_libcuda_dirs), and reads the ldconfig cache;
       3. makes <work>/libcuda_shim/libcuda.so -> <first candidate>, retries the link with
          LIBRARY_PATH=<shim dir>:<old LIBRARY_PATH> (GCC searches LIBRARY_PATH after the -L directories) and prints
          the full output and exit code;
       4. returns {"LIBRARY_PATH": ...} as the extra environment for the vLLM workers only if the retry links.
     System directories are never modified.
  diagnose() sets report["link_ok"]; require_link_ok(report) raises LinkFailed with the full linker output when the
  link fails even after the shim (FIX 2: the notebooks call it first, before pip installs vLLM or downloads the
  model, so this failure costs about a minute).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

LINK_TEST_CU = """// pramaan link test: one empty kernel, launched from a host function so libcudart is referenced
__global__ void pramaan_empty_kernel() {}
extern "C" int pramaan_launch() { pramaan_empty_kernel<<<1, 1>>>(); return 0; }
"""
SHIM_LIB = "libcuda.so"
CANNOT_FIND_LCUDA = re.compile(r"cannot find -lcuda\b")
LIBCUDA_NAME = re.compile(r"^libcuda\.so(\.\d+)*$")          # libcuda.so, libcuda.so.1, libcuda.so.580.178.04
LIBCUDA_SEARCH_DIRS = ("/usr/local/nvidia/lib64", "/usr/local/nvidia/lib", "/usr/lib64-nvidia",
                       "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/local/cuda/compat", "/usr/local/cuda/lib64")
# run in a fresh interpreter: load the driver library the way the CUDA runtime does, then report the mapped file(s)
CTYPES_PROBE = r'''
import ctypes, json, os, re
res = {"loaded": False, "error": None, "maps": []}
try:
    ctypes.CDLL("libcuda.so.1")
    res["loaded"] = True
except OSError as e:
    res["error"] = str(e)
with open("/proc/self/maps") as f:
    for line in f:
        parts = line.split()
        if len(parts) >= 6 and re.match(r"^libcuda\.so(\.\d+)*$", os.path.basename(parts[-1])) and parts[-1] not in res["maps"]:
            res["maps"].append(parts[-1])
res["realpaths"] = [os.path.realpath(p) for p in res["maps"]]
print("LIBCUDA_PROBE " + json.dumps(res))
'''


class LinkFailed(RuntimeError):
    pass


def cuda_home() -> str:
    """Same order as flashinfer/jit/cpp_ext.py:48-62: CUDA_HOME, CUDA_PATH, dirname(dirname(which nvcc)), /usr/local/cuda."""
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if home:
        return home
    nvcc = shutil.which("nvcc")
    return os.path.dirname(os.path.dirname(nvcc)) if nvcc else "/usr/local/cuda"


def run(cmd, env: dict | None = None, cwd: str | None = None, shell: bool = False, echo=print) -> dict:
    """Run one command; return and print its complete output and exit code (never shortened)."""
    shown = cmd if isinstance(cmd, str) else " ".join(str(c) for c in cmd)
    try:
        p = subprocess.run(cmd, env=env, cwd=cwd, shell=shell, capture_output=True, text=True,
                           executable="/bin/bash" if shell else None)
        res = {"cmd": shown, "exit": p.returncode, "output": (p.stdout or "") + (p.stderr or "")}
    except FileNotFoundError as e:
        res = {"cmd": shown, "exit": None, "output": f"not found: {e}"}
    echo(f"$ {shown}\n[exit {res['exit']}]\n{res['output']}")
    return res


def toolchain_report(home: str, echo=print) -> list[dict]:
    cmds = [f"ls -la {home}/lib64/stubs/ | grep -i cuda",
            'ldconfig -p | grep -E "libcuda|libcudart"',
            f"{home}/bin/nvcc --version",
            "nvcc --version",
            "c++ --version",
            f"{sys.executable} --version"]
    return [run(c, shell=True, echo=echo) for c in cmds]


def link_commands(work: Path, home: str, cxx: str | None = None) -> tuple[list[str], list[str], Path]:
    work = Path(work)
    cu, obj, so = work / "pramaan_link_test.cu", work / "pramaan_link_test.cuda.o", work / "pramaan_link_test.so"
    compile_cmd = [f"{home}/bin/nvcc", "-arch=sm_75", "--compiler-options=-fPIC", "-c", str(cu), "-o", str(obj)]
    link_cmd = [cxx or os.environ.get("CXX", "c++"), str(obj), "-shared", f"-L{home}/lib64", f"-L{home}/lib64/stubs",
                "-lcudart", "-lcuda", "-o", str(so)]
    return compile_cmd, link_cmd, so


def link_test(work: Path, home: str, env: dict | None = None, echo=print) -> dict:
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "pramaan_link_test.cu").write_text(LINK_TEST_CU, encoding="utf-8")
    compile_cmd, link_cmd, so = link_commands(work, home)
    if so.exists():
        so.unlink()
    comp = run(compile_cmd, env=env, cwd=str(work), echo=echo)
    if comp["exit"] != 0:
        return {"compile": comp, "link": None, "ok": False}
    link = run(link_cmd, env=env, cwd=str(work), echo=echo)
    res = {"compile": comp, "link": link, "ok": link["exit"] == 0 and so.exists()}
    if not res["ok"]:                          # same command with -v: the linker's search paths (diagnostic only)
        res["link_verbose"] = run(link_cmd + ["-v"], env=env, cwd=str(work), echo=echo)
    return res


def parse_ldconfig(text: str) -> dict[str, list[str]]:
    """`ldconfig -p` lines '\tlibcuda.so.1 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libcuda.so.1' -> {name: [paths]}."""
    out: dict[str, list[str]] = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\S+)\s+\(([^)]*)\)\s+=>\s+(\S+)", line)
        if m:
            out.setdefault(m.group(1), []).append(m.group(3))
    return out


def probe_libcuda(echo=print, python: str | None = None) -> dict:
    """Step 1: load libcuda.so.1 with ctypes in a subprocess and read its /proc/self/maps.
    Returns {loaded, error, maps, realpaths, exit, output}."""
    res = run([python or sys.executable, "-c", CTYPES_PROBE], echo=echo)
    out = {"loaded": False, "error": None, "maps": [], "realpaths": [], "exit": res["exit"], "output": res["output"]}
    for line in (res["output"] or "").splitlines():
        if line.startswith("LIBCUDA_PROBE "):
            try:
                out.update(json.loads(line[len("LIBCUDA_PROBE "):]))
            except json.JSONDecodeError:
                pass
    echo(f"libcuda probe (ctypes + /proc/self/maps): loaded {out['loaded']}; mapped {out['maps'] or 'nothing'}; "
         f"real files {out['realpaths'] or 'none'}" + (f"; error {out['error']}" if out["error"] else ""))
    return out


def search_libcuda_dirs(dirs=LIBCUDA_SEARCH_DIRS, echo=print) -> dict[str, list[dict]]:
    """Step 2: every libcuda* entry (not libcudart / libcudadebugger) in each directory, with symlink target and
    real path. {dir: [entries]}; [] for a directory without one; None for a directory that does not exist."""
    found: dict = {}
    for d in dirs:
        if not os.path.isdir(d):
            found[d] = None
            echo(f"  {d}: does not exist")
            continue
        hits = []
        for name in sorted(os.listdir(d)):
            if not name.startswith("libcuda") or name.startswith("libcudart") or name.startswith("libcudadebugger"):
                continue
            p = os.path.join(d, name)
            hits.append({"path": p, "name": name, "symlink": os.readlink(p) if os.path.islink(p) else None,
                         "realpath": os.path.realpath(p), "exists": os.path.exists(p)})
        found[d] = hits
        echo(f"  {d}: " + ("; ".join(f"{h['name']}" + (f" -> {h['symlink']}" if h["symlink"] else "")
                                     + ("" if h["exists"] else " (dangling)") for h in hits) or "no libcuda*"))
    return found


def libcuda_candidates(probe: dict, dir_hits: dict, ldconfig_text: str = "", exists=os.path.exists,
                       stubs_dir: str | None = None) -> list[str]:
    """Real driver libraries to point the shim at, best first: the file(s) ctypes actually mapped, then libcuda.so.1
    and libcuda.so.<version> found in the search directories, then libcuda.so.1 from the ldconfig cache. A stub
    library (under a .../stubs directory) is never a candidate. Duplicates (same real file) are dropped."""
    ordered = list(probe.get("maps") or [])
    hits = [h for v in dir_hits.values() if v for h in v]
    ordered += [h["path"] for h in hits if h["name"] == "libcuda.so.1"]
    ordered += [h["path"] for h in hits if re.match(r"^libcuda\.so\.\d+\.", h["name"])]
    ordered += parse_ldconfig(ldconfig_text).get("libcuda.so.1", [])
    out, seen = [], set()
    for p in ordered:
        if "/stubs/" in p.replace("\\", "/") or (stubs_dir and p.startswith(stubs_dir)):
            continue
        if not exists(p):
            continue
        real = os.path.realpath(p)
        if real in seen:
            continue
        seen.add(real)
        out.append(p)
    return out


def shim_decision(link_output: str, ldconfig_text: str, stubs_listing: str, exists=os.path.exists,
                  candidates: list[str] | None = None) -> dict:
    """Whether the libcuda.so symlink applies: the link said 'cannot find -lcuda', no libcuda.so is in the stubs dir
    or the ldconfig cache, and a real driver library exists (candidates from libcuda_candidates; when None, only
    libcuda.so.1 entries of the ldconfig cache are considered). Returns {apply, target, reason}."""
    if not CANNOT_FIND_LCUDA.search(link_output or ""):
        return {"apply": False, "target": None, "reason": "the link did not fail with 'cannot find -lcuda'"}
    libs = parse_ldconfig(ldconfig_text)
    if re.search(r"(^|\s)libcuda\.so(\s|$)", stubs_listing or "", re.M) or libs.get("libcuda.so"):
        return {"apply": False, "target": None, "reason": "a libcuda.so exists (stubs dir or ldconfig), yet -lcuda was "
                "not found; a symlink would not explain or fix this"}
    targets = candidates if candidates is not None else [p for p in libs.get("libcuda.so.1", []) if exists(p)]
    if not targets:
        return {"apply": False, "target": None, "reason": "no real libcuda driver library found (ctypes probe, the "
                "search directories and the ldconfig cache)"}
    return {"apply": True, "target": targets[0], "reason": f"libcuda.so is missing but {targets[0]} exists"}


def make_shim(private_dir: Path, target: str) -> dict:
    """private_dir/libcuda.so -> target. Only private_dir is written."""
    private_dir = Path(private_dir)
    private_dir.mkdir(parents=True, exist_ok=True)
    link = private_dir / SHIM_LIB
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink(target, link)
    return {"action": "symlink", "link": str(link), "target": target}


def diagnose(work: Path, echo=print, search_dirs=LIBCUDA_SEARCH_DIRS, probe=None) -> dict:
    """a) toolchain, b) link test, c) find the driver library, libcuda.so shim + retry when it applies.
    Returns everything, with worker_env and link_ok (True when the plain link or the retry with the shim links).
    probe: callable(echo) -> probe dict (default probe_libcuda; tests pass a stub)."""
    work = Path(work)
    home = cuda_home()
    echo(f"cuda_home = {home}  (flashinfer order: CUDA_HOME, CUDA_PATH, which nvcc, /usr/local/cuda)")
    report = {"cuda_home": home, "toolchain": toolchain_report(home, echo), "actions": [], "worker_env": {},
              "link_ok": False}
    report["link_test"] = lt = link_test(work / "link_test", home, echo=echo)
    if lt["ok"]:
        report["link_ok"] = True
        echo("LINK TEST PASSED: nvcc + the flashinfer link command work on this image; no change made")
        return report
    link_out = (lt.get("link") or {}).get("output", "")
    ldc = run('ldconfig -p | grep -E "libcuda"', shell=True, echo=echo)["output"]
    stubs = run(f"ls -1 {home}/lib64/stubs/", shell=True, echo=echo)["output"]
    if CANNOT_FIND_LCUDA.search(link_out or ""):
        echo("step 1: where does the dynamic loader find the driver library? (ctypes.CDLL('libcuda.so.1'))")
        report["libcuda_probe"] = pr = (probe or probe_libcuda)(echo)
        echo(f"step 2: libcuda* in {len(search_dirs)} directories")
        report["libcuda_dirs"] = hits = search_libcuda_dirs(search_dirs, echo)
        report["libcuda_candidates"] = cands = libcuda_candidates(pr, hits, ldc, stubs_dir=f"{home}/lib64/stubs")
        echo(f"driver library candidates, best first: {cands or 'none'}")
    else:
        cands = None
    report["shim_decision"] = d = shim_decision(link_out, ldc, stubs, candidates=cands)
    echo(f"libcuda.so shim: {'APPLY' if d['apply'] else 'not applied'}: {d['reason']}")
    if not d["apply"]:
        echo("LINK TEST FAILED; no change made (see the full output above)")
        return report
    private = work / "libcuda_shim"
    report["actions"].append(make_shim(private, d["target"]))
    echo(f"step 3: ACTION: created symlink {private / SHIM_LIB} -> {d['target']} (private directory; nothing else "
         "changed)")
    lib_path = os.pathsep.join(p for p in (str(private), os.environ.get("LIBRARY_PATH", "")) if p)
    env = {**os.environ, "LIBRARY_PATH": lib_path}
    echo(f"step 3: retrying the link test with LIBRARY_PATH={lib_path}")
    report["link_test_retry"] = rt = link_test(work / "link_test_retry", home, env=env, echo=echo)
    echo(f"retry: compile exit {rt['compile']['exit']}, link exit {(rt.get('link') or {}).get('exit')}")
    if rt["ok"]:
        report["worker_env"] = {"LIBRARY_PATH": lib_path}
        report["link_ok"] = True
        echo(f"step 4: RETRY PASSED: the vLLM workers get LIBRARY_PATH={lib_path} (prepended; only they do)")
    else:
        echo("RETRY FAILED: the shim does not fix the link; vLLM workers run without it")
    return report


def require_link_ok(report: dict) -> None:
    """Raise LinkFailed with the complete linker output when diagnose() could not make the link work."""
    if report.get("link_ok"):
        return
    parts = []
    for key in ("link_test", "link_test_retry"):
        lt = report.get(key)
        if not lt:
            continue
        for step in ("compile", "link", "link_verbose"):
            r = lt.get(step)
            if r:
                parts.append(f"[{key} {step}] $ {r['cmd']}\n[exit {r['exit']}]\n{r['output']}")
    if report.get("shim_decision"):
        parts.append(f"libcuda.so shim decision: {report['shim_decision']}")
    raise LinkFailed("the flashinfer-style link fails on this image even after the libcuda.so shim; vLLM cannot "
                     "JIT-build its norm module. Full output:\n" + "\n".join(parts))
