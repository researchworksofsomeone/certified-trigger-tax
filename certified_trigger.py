# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "h5py",
#     "requests",
#     "matplotlib",
#     "psutil",
#     "huggingface_hub>=2.4.0",
#     "scikit-learn",
#     "pandas",
#     "tables",
# ]
# ///
# Complete reproduction notebook for the letter
#   "How Many Collisions Certify a Trigger? The Price of a Guaranteed 1e-5 False-Alarm Rate"
# Part A (sections 1-18): CMS ADC2021 Level-1 data, five detectors x five seeds, scoring,
#         certified thresholds, Table I.
# Part B (sections 19-25): rate sweep on ADC2021, LHC Olympics R&D, radar CFAR in K clutter,
#         Gaussian check, gamma-only tax prediction, Fig. 1, Fig. 2 and Table II.
#
# Runs on molab (marimo). torch is not pinned: molab ships a CUDA build for the GPU.
# Test on CPU with synthetic data:  SMOKE=1 python certified_trigger.py

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    # ---- 1. SETUP: environment, imports, budgets, helpers ----------------------------
    import os
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import gc
    import ctypes
    import json
    import time
    import hashlib
    import importlib.util
    import importlib.metadata
    import subprocess
    import sys
    import marimo as mo
    import numpy as np

    def _ensure(pkg, min_version=None):
        """Install or upgrade a package before its first import (no try/except imports)."""
        _need = importlib.util.find_spec(pkg.replace('-', '_')) is None
        if not _need and min_version is not None:
            _have = importlib.metadata.version(pkg)
            _need = tuple((int(x) for x in _have.split('.')[:2])) < tuple((int(x) for x in min_version.split('.')[:2]))
        if _need:
            _spec = pkg if min_version is None else f'{pkg}>={min_version}'
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', _spec])
    _ensure('psutil')
    _ensure('huggingface_hub', '2.4')
    _ensure('h5py')
    _ensure('requests')
    import psutil
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    RAM_CAP_GB = 30.0
    RAM_SOFT_GB = 26.0
    VRAM_CAP_GB = 70.0

    def rss_gb():
        return psutil.Process().memory_info().rss / 2 ** 30

    def ram_guard(extra_gb, what='allocation'):
        _used = rss_gb()
        if _used + extra_gb > RAM_SOFT_GB:
            raise MemoryError(f'{what}: need ~{extra_gb:.1f} GB on top of {_used:.1f} GB; soft limit {RAM_SOFT_GB} GB (hard cap {RAM_CAP_GB} GB).')

    def trim_ram():
        gc.collect()
        try:
            ctypes.CDLL('libc.so.6').malloc_trim(0)
        except OSError:
            pass
        return rss_gb()

    def gpu_setup():
        if not torch.cuda.is_available():
            return {'device': 'cpu', 'torch': torch.__version__}
        _free, _total = torch.cuda.mem_get_info()
        _total_gb = _total / 2 ** 30
        _cap = min(VRAM_CAP_GB, _total_gb * 0.95)
        torch.cuda.set_per_process_memory_fraction(min(1.0, _cap / _total_gb))
        torch.backends.cuda.matmul.allow_tf32 = False
        return {'device': 'cuda', 'name': torch.cuda.get_device_name(0), 'total_gb': round(_total_gb, 1), 'cap_gb': round(_cap, 1), 'torch': torch.__version__}

    def gpu_free():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # keep float paths deterministic-ish

    def vram_report():
        if not torch.cuda.is_available():
            return {}
        return {'allocated_gb': round(torch.cuda.memory_allocated() / 2 ** 30, 2), 'peak_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    RUN_START = time.time()

    def atomic_write(path, writer):
        _base, _ext = os.path.splitext(path)
        _tmp = f'{_base}.tmp{_ext}'
        writer(_tmp)
        os.replace(_tmp, path)

    return (
        RAM_SOFT_GB,
        RUN_START,
        VRAM_CAP_GB,
        atomic_write,
        gpu_free,
        gpu_setup,
        hashlib,
        json,
        mo,
        nn,
        np,
        os,
        ram_guard,
        rss_gb,
        time,
        torch,
        trim_ram,
        vram_report,
    )


@app.cell
def _(gpu_setup, mo, rss_gb):
    # ---- 2. HARDWARE REPORT ----------------------------------------------------------
    HW = gpu_setup()
    DEVICE = HW["device"]
    mo.md(f"**Hardware:** `{HW}`  \n**RAM in use at start:** {rss_gb():.2f} GB")
    return (DEVICE,)


@app.cell
def _(hashlib, json, os):
    # ---- 3. CONFIG: every size, count and path in one place --------------------------
    # SMOKE=1 swaps the real dataset for a small synthetic one with the same layout,
    # so the whole notebook can be checked on a CPU in a few minutes.
    SMOKE = os.environ.get("SMOKE", "0") == "1"
    ROOT = os.environ.get("TRIGGER_ROOT", "trigger_work")
    CFG = {
        "smoke": SMOKE,
        "data_dir": os.path.join(ROOT, "data"),
        "ckpt_dir": os.path.join(ROOT, "ckpt"),
        "score_dir": os.path.join(ROOT, "scores"),
        "fig_dir": os.path.join(ROOT, "figures"),
        # background split (fixed for every model and seed, so models are comparable)
        "split_seed": 12345,
        "n_train": 3_000 if SMOKE else 1_500_000,
        "n_val": 1_000 if SMOKE else 200_000,
        # everything else in the background file is the calibration/test pool
        # trigger working point
        "alpha": 1e-3 if SMOKE else 1e-5,  # target false-positive rate
        "delta": 0.05,  # P(true FPR > alpha) <= delta
        "delta_sig": 0.05,  # one-sided level for the signal-efficiency lower bound
        # training
        "seeds": [0, 1] if SMOKE else [0, 1, 2, 3, 4],
        "epochs": 2 if SMOKE else 30,
        "snn_epochs": 2 if SMOKE else 30,
        "batch": 512 if SMOKE else 4096,
        "lr": 1e-3,
        # spiking models
        "dillon_T": 5,
        "dillon_beta": 0.9,
        "dillon_thr": 1.2,
        "q_T": 2,  # time steps of the integer spiking AE
        "q_bits": 8,
        "feat_version": 3,  # 2 = standardized pT incl. padding, summed errors (changes every model)
        # statistics
        "n_splits": 20 if SMOKE else 200,  # random cal/test splits of the pool
        "score_chunk": 20_000 if SMOKE else 500_000,
        # session clock: molab stops notebooks at 12 h; stop starting new units at 11 h
        "deadline_h": 11.0,
        "log_path": os.path.join(ROOT, "progress.log"),
    }
    for _k in ("data_dir", "ckpt_dir", "score_dir", "fig_dir"):
        os.makedirs(CFG[_k], exist_ok=True)
    # Checkpoint names carry a hash of everything that changes the trained weights.
    _train_keys = {k: CFG[k] for k in ("smoke", "split_seed", "n_train", "n_val", "epochs",
                                        "snn_epochs", "batch", "lr", "dillon_T", "dillon_beta",
                                        "dillon_thr", "q_T", "q_bits", "feat_version")}
    CFG_HASH = hashlib.md5(json.dumps(_train_keys, sort_keys=True).encode()).hexdigest()[:8]
    CFG_HASH
    return CFG, CFG_HASH, SMOKE


@app.cell
def _(CFG, RUN_START, SMOKE, os, rss_gb, time):
    # ---- 3a. HUGGING FACE BUCKET SYNC: every checkpoint, score file and log line -------
    # Everything the run writes under trigger_work/ is mirrored to the bucket at
    # certified_trigger/<same relative path>. At start, everything in the bucket is pulled
    # back, so a crashed or expired session resumes exactly where it stopped and no finished
    # unit (model x seed, epoch, scoring) is ever run twice.
    import shutil
    import huggingface_hub
    import huggingface_hub.utils  # submodule is lazy: load it explicitly
    HF_TOKEN = ''
    HF_BUCKET = 'APassionateResearchers/CERN'  # paste your own Hugging Face token here to mirror the run to a bucket; empty = local only

    def _make_hub():
        """All sync state lives inside this function, so no helper name can be
        overwritten by another cell (matters when the notebook runs as plain Jupyter)."""
        _hfh, _shutil = (huggingface_hub, shutil)
        _ROOT = os.path.dirname(CFG['data_dir'])
        _PREFIX = 'certified_trigger'
        _hfh.utils.disable_progress_bars()  # keep the notebook output readable

        class _LocalBucket:
            """Stand-in with the same three calls, used only by SMOKE tests (never touches HF)."""

            def __init__(self, root):
                self.root = root
                os.makedirs(root, exist_ok=True)

            def list_bucket_tree(self, bucket_id, prefix=None, *, recursive=None, token=None):
                _out = []
                for _d, _, _fs in os.walk(self.root):
                    for _f in _fs:
                        _full = os.path.join(_d, _f)
                        _out.append(type('F', (), {'path': os.path.relpath(_full, self.root).replace(os.sep, '/'), 'size': os.path.getsize(_full)})())
                return [o for o in _out if prefix is None or o.path.startswith(prefix)]

            def batch_bucket_files(self, bucket_id, *, add=None, delete=None, token=None):
                for _local, _remote in add or []:
                    _dst = os.path.join(self.root, _remote)
                    os.makedirs(os.path.dirname(_dst), exist_ok=True)
                    _shutil.copyfile(_local, _dst)
                for _remote in delete or []:
                    _p = os.path.join(self.root, _remote)
                    if os.path.exists(_p):
                        os.remove(_p)

            def download_bucket_files(self, bucket_id, files, *, raise_on_missing_files=False, token=None):
                for _remote, _local in files:
                    _shutil.copyfile(os.path.join(self.root, _remote), _local)
        _use_local = SMOKE and os.environ.get('TRIGGER_TEST_REAL_HUB', '0') != '1'
        _api = _LocalBucket(_ROOT + '_mockbucket') if _use_local else _hfh
      # SMOKE tests use the stand-in unless TRIGGER_TEST_REAL_HUB=1 (test hook, off by default).
        class _NoBucket:
            """Used when no token is set: the run stays purely local (nothing to resume from)."""

            def list_bucket_tree(self, *a, **k):
                return []

            def batch_bucket_files(self, *a, **k):
                return True

            def download_bucket_files(self, *a, **k):
                return True
        if not _use_local and (not HF_TOKEN):
            _api = _NoBucket()

        def _remote(local):
            return f'{_PREFIX}/{os.path.relpath(local, _ROOT)}'.replace(os.sep, '/')
        _state = {'down_until': 0.0, 'pending': set()}

        def _call(fn, budget):
            """Run one bucket call with a hard time limit: a stalled upload must never freeze
            the experiment (the Xet transfer client can retry silently for a very long time)."""
            import threading  # If the bucket is unreachable, back off for 10 minutes instead of retrying on every
            _box = {}  # log line, and remember which files still need uploading; they go up with the next
      # successful push (at the latest at the end of the run).
            def _run():
                try:
                    _box['v'] = fn()
                except BaseException as _e:
                    _box['e'] = _e
            _t = threading.Thread(target=_run, daemon=True)
            _t.start()
            _t.join(budget)
            if _t.is_alive():
                raise TimeoutError(f'bucket call still running after {budget:.0f} s')
            if 'e' in _box:
                raise _box['e']
            return _box.get('v')

        def _budget(paths):
            return 300 + sum((os.path.getsize(p) for p in paths if os.path.exists(p))) / 1000000.0

        def _retry(fn, budget=300):
            if time.time() < _state['down_until']:
                return None
            _err = None
            for _i in range(4):
                try:
                    return _call(fn, budget)
                except TimeoutError as _e:
                    _err = _e  # 5 min, plus 1 s per MB (assumes at least 1 MB/s to Hugging Face)
                    break
                except Exception as _e:
                    _err = _e
                    time.sleep(2 ** _i)
            _state['down_until'] = time.time() + 600
            print(f'[bucket] unreachable ({type(_err).__name__}: {str(_err)[:200]}); continuing locally, will retry in 10 min', flush=True)
            return None

        def _list():
            _out = {}  # stalled: do not pile up more stuck transfers
            for _it in _api.list_bucket_tree(HF_BUCKET, prefix=_PREFIX, recursive=True, token=HF_TOKEN):
                if getattr(_it, 'size', None) is not None:
                    _out[_it.path] = _it.size  # network trouble must never stop the experiment
            return _out

        def hub_push(*paths):
            """Mirror local files to the bucket (overwrites in place)."""
            _want = set((p for p in paths if p)) | _state['pending']
            _pairs = sorted(((p, _remote(p)) for p in _want if os.path.exists(p)))
            if not _pairs:
                return
            _ok = _retry(lambda: _api.batch_bucket_files(HF_BUCKET, add=_pairs, token=HF_TOKEN) or True, _budget([p for p, _ in _pairs]))
            _state['pending'] = set() if _ok else set((p for p, _ in _pairs))
      # files only, not folders
        def hub_delete(*paths):
            _rs = [_remote(p) for p in paths]
            _retry(lambda: _api.batch_bucket_files(HF_BUCKET, delete=_rs, token=HF_TOKEN))

        def hub_pull():
            """Download every bucket file that is missing locally or has a different size."""
            _listing = _retry(_list)
            if _listing is None:
                return {'bucket reachable': False}
            _todo = []
            for _r, _size in _listing.items():
                _local = os.path.join(_ROOT, _r[len(_PREFIX) + 1:])
                if not os.path.exists(_local) or os.path.getsize(_local) != _size:
                    os.makedirs(os.path.dirname(_local), exist_ok=True)
                    _todo.append((_r, _local))
            _todo.sort(key=lambda t: _listing[t[0]])
            _chunks, _cur, _cur_b = ([], [], 0)
            for _r, _local in _todo:
                if _cur and _cur_b + _listing[_r] > 200000000.0:
                    _chunks.append(_cur)
                    _cur, _cur_b = ([], 0)
                _cur.append((_r, _local))
                _cur_b += _listing[_r]
            if _cur:
                _chunks.append(_cur)
            _pulled = 0
            for _chunk in _chunks:
                _stage = [(_r, _local + '.pulling') for _r, _local in _chunk]
                _ok = _retry(lambda: _api.download_bucket_files(HF_BUCKET, files=_stage, raise_on_missing_files=True, token=HF_TOKEN) or True, 300 + sum((_listing[_r] for _r, _ in _chunk)) / 1000000.0)  # Small files (logs, checkpoints, scores) first, in chunks of at most ~200 MB, each
                if not _ok:  # with its own time limit. Files land under a temporary name and are moved into
                    break  # place only when complete, so an interrupted pull never leaves a truncated file
                for (_r, _local), (_, _tmp) in zip(_chunk, _stage):  # that a later cell would trust.
                    if os.path.exists(_tmp) and os.path.getsize(_tmp) == _listing[_r]:
                        os.replace(_tmp, _local)
                        _pulled += 1
                    elif os.path.exists(_tmp):
                        os.remove(_tmp)
            return {'bucket reachable': True, 'files in bucket': len(_listing), 'pulled': _pulled, 'still missing': len(_todo) - _pulled}

        def log_progress(path, msg):
            """One line per unit of work: screen, local file, and the bucket."""
            _line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {(time.time() - RUN_START) / 60:7.1f} min | RAM {rss_gb():5.1f} GB | {msg}"
            print(_line, flush=True)
            with open(path, 'a') as _f:
                _f.write(_line + '\n')
            hub_push(path)
        return (hub_pull, hub_push, hub_delete, log_progress, _use_local)
    hub_pull, hub_push, hub_delete, log_progress, _use_local = _make_hub()
    HUB_STATUS = hub_pull()
    log_progress(CFG['log_path'], f"session start; bucket sync {HUB_STATUS}; backend {('local stand-in' if _use_local else 'Hugging Face bucket ' + HF_BUCKET if HF_TOKEN else 'local only (no token)')}")  # bucket slow or down: continue with what we have
    HUB_STATUS  # resume point: bring back everything a previous session made
    return hub_delete, hub_push, log_progress, shutil


@app.cell
def _(CFG, RAM_SOFT_GB, VRAM_CAP_GB, log_progress, mo, shutil):
    # ---- 3b. MEMORY / DISK / TIME PLAN (arithmetic done before anything is allocated) ----

    _n_bkg = 4.0e6  # ADC2021 training background is ~4M events (exact count read at load)
    _raw_gb = _n_bkg * 19 * 3 * 4 / 2**30  # float32 cache of (pT, eta, phi)
    _feat_gb = (CFG["n_train"] + CFG["n_val"]) * 61 * 4 / 2**30  # one feature set, train+val
    _blk_gb = 500_000 * 19 * 4 * 4 / 2**30  # one decoded HDF5 block during conversion
    _ram_peak = 1.5 + _raw_gb + 2 * _blk_gb + 3 * _feat_gb  # python+torch, cache, blocks, copies
    _vram_peak = 1.0 + 2 * _feat_gb + 0.5  # CUDA context, train+val on GPU, activations
    _free_disk = shutil.disk_usage(".").free / 2**30
    PLAN = {
        "peak RAM (GB)": round(_ram_peak, 1), "RAM soft limit (GB)": RAM_SOFT_GB,
        "peak VRAM (GB)": round(_vram_peak, 1), "VRAM budget (GB)": VRAM_CAP_GB,
        "disk needed (GB)": round(0.8 + _raw_gb + 0.5, 1), "disk free (GB)": round(_free_disk, 1),
        "expected wall-clock (h, GPU)": "2-3",
    }
    assert _ram_peak < RAM_SOFT_GB and _vram_peak < VRAM_CAP_GB, f"plan does not fit: {PLAN}"
    assert _free_disk > 3, f"less than 3 GB free disk: {_free_disk:.1f} GB"
    log_progress(CFG["log_path"], f"start; plan {PLAN}")
    mo.md("\n".join(f"- **{k}:** {v}" for k, v in PLAN.items()))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Data: CMS ADC2021 (Zenodo, CC-BY-4.0)

    Each event is 19 objects x (pT, eta, phi): slot 0 = MET, 1-4 = electrons,
    5-8 = muons, 9-18 = jets, zero-padded. The HDF5 key `Particles` has a 4th column
    (object class), which we use only to check the slot layout.

    | file | size |
    |---|---|
    | background_for_training.h5 | 646 MB |
    | Ato4l_lepFilter_13TeV_filtered.h5 | 5 MB |
    | leptoquark_LOWMASS_lepFilter_13TeV_filtered.h5 | 29 MB |
    | hToTauTau_13TeV_PU20_filtered.h5 | 50 MB |
    | hChToTauNu_13TeV_PU20_filtered.h5 | 66 MB |
    """)
    return


@app.cell
def _(CFG, SMOKE, hashlib, hub_push, log_progress, np, os, time):
    # ---- 4. DOWNLOAD (resumable, md5-checked) or build the synthetic smoke dataset ----
    FILES = {
        "bkg": ("https://zenodo.org/records/5046428/files/background_for_training.h5?download=1",
                "background_for_training.h5", "08cb4801229f9d480567f8d3f5cac134"),
        "A4l": ("https://zenodo.org/records/7152590/files/Ato4l_lepFilter_13TeV_filtered.h5?download=1",
                "Ato4l_lepFilter_13TeV_filtered.h5", "8735ed96a96c39dd13fde7d5f7c85967"),
        "LQ": ("https://zenodo.org/records/7152599/files/leptoquark_LOWMASS_lepFilter_13TeV_filtered.h5?download=1",
               "leptoquark_LOWMASS_lepFilter_13TeV_filtered.h5", "ecd9750e5c51aef54918689eec1e7415"),
        "h0": ("https://zenodo.org/records/7152614/files/hToTauTau_13TeV_PU20_filtered.h5?download=1",
               "hToTauTau_13TeV_PU20_filtered.h5", "b66e930ca0e5d5841ae9de43dea7f839"),
        "hpm": ("https://zenodo.org/records/7152617/files/hChToTauNu_13TeV_PU20_filtered.h5?download=1",
                "hChToTauNu_13TeV_PU20_filtered.h5", "5e01840e4669632769951f51c483e344"),
    }
    SIGNALS = ["LQ", "A4l", "hpm", "h0"]

    def _md5(path):
        _h = hashlib.md5()
        with open(path, "rb") as _f:
            for _blk in iter(lambda: _f.read(1 << 22), b""):
                _h.update(_blk)
        return _h.hexdigest()

    def _download(url, path, md5, log):
        """Robust download: resumes with HTTP Range, writes raw bytes, checks the size the
        server announced, then the md5. A mismatching file is deleted and fetched again from
        scratch (up to 4 full attempts). If two complete downloads give the same md5 that
        differs from the listed one and the file is a readable HDF5 with 'Particles', it is
        accepted with a warning (the published checksum would then be the stale part)."""
        import requests
        import h5py

        if os.path.exists(path) and _md5(path) == md5:
            return "ok (cached)"
        if os.path.exists(path):  # restored or left over but wrong: start clean
            os.remove(path)
        _part = path + ".part"
        _seen = []
        for _full in range(4):
            _total = None
            for _attempt in range(40):
                _have = os.path.getsize(_part) if os.path.exists(_part) else 0
                if _total is not None and _have >= _total:
                    break
                _hdr = {"Accept-Encoding": "identity"}
                if _have:
                    _hdr["Range"] = f"bytes={_have}-"
                try:
                    with requests.get(url, headers=_hdr, stream=True, timeout=(30, 120)) as _r:
                        if _r.status_code == 416:  # nothing left to fetch
                            break
                        _r.raise_for_status()
                        if _have and _r.status_code != 206:  # server ignored Range: restart
                            _have = 0
                            open(_part, "wb").close()
                        _len = int(_r.headers.get("Content-Length", 0)) or None
                        _total = (_have + _len) if _len is not None else _total
                        with open(_part, "ab") as _f:
                            for _blk in _r.raw.stream(1 << 22, decode_content=False):
                                _f.write(_blk)
                    if _total is None or os.path.getsize(_part) >= _total:
                        break
                except Exception as _e:  # connection dropped: resume from what we have
                    log(f"download {os.path.basename(path)}: resume after {type(_e).__name__} "
                        f"at {os.path.getsize(_part) if os.path.exists(_part) else 0:,} bytes")
                    time.sleep(min(30, 2 ** min(_attempt, 5)))
            _got = _md5(_part) if os.path.exists(_part) else None
            if _got == md5:
                os.replace(_part, path)
                return "downloaded"
            _seen.append(_got)
            if _got is not None and _seen.count(_got) >= 2:
                with h5py.File(_part, "r") as _h:
                    _ok = "Particles" in _h and _h["Particles"].shape[1:] == (19, 4)
                if _ok:
                    log(f"WARNING {os.path.basename(path)}: md5 {_got} differs from listed {md5} twice in a row; "
                        "file is a valid HDF5, accepting it")
                    os.replace(_part, path)
                    return "downloaded (md5 differs from listing)"
            log(f"download {os.path.basename(path)}: md5 {_got} != {md5}; deleting and fetching again from scratch")
            if os.path.exists(_part):
                os.remove(_part)
        raise IOError(f"could not download {url} intact after 4 full attempts")

    def _make_synthetic(path, n, kind, seed):
        """Same layout as the real files. Background: lepton + jets; signals shift tails."""
        import h5py

        _rng = np.random.default_rng(seed)
        _P = np.zeros((n, 19, 4), np.float32)
        _shift = {"bkg": 0.0, "A4l": 1.0, "LQ": 0.4, "h0": 0.2, "hpm": 0.5}[kind]
        _nlep = {"bkg": 1, "A4l": 4, "LQ": 1, "h0": 2, "hpm": 1}[kind]
        _P[:, 0, 0] = _rng.exponential(20 * (1 + _shift), n)
        _P[:, 0, 2] = _rng.uniform(-np.pi, np.pi, n)
        _P[:, 0, 3] = 1
        for _j in range(18):
            _slot = 1 + _j
            _cls = 2 if _slot <= 4 else (3 if _slot <= 8 else 4)
            _p_present = (0.6 if _j % 4 < _nlep else 0.08) if _slot <= 8 else 0.7 ** ((_slot - 9) + 1)
            _on = _rng.random(n) < _p_present
            _pt = 23 + _rng.exponential(15 * (1 + _shift), n)
            _P[:, _slot, 0] = np.where(_on, _pt, 0)
            _P[:, _slot, 1] = np.where(_on, _rng.normal(0, 1.5, n), 0)
            _P[:, _slot, 2] = np.where(_on, _rng.uniform(-np.pi, np.pi, n), 0)
            _P[:, _slot, 3] = np.where(_on, _cls, 0)
        for _s in (slice(1, 5), slice(5, 9), slice(9, 19)):  # pT-order within type
            _o = np.argsort(-_P[:, _s, 0], axis=1)
            _P[:, _s] = np.take_along_axis(_P[:, _s], _o[..., None], axis=1)
        with h5py.File(path, "w") as _f:
            _f.create_dataset("Particles", data=_P)

    DATA_STATUS = {}
    for _name, (_url, _fn, _md) in FILES.items():
        _path = os.path.join(CFG["data_dir"], ("smoke_" if SMOKE else "") + _fn)
        if SMOKE:
            if not os.path.exists(_path):
                _n = 60_000 if _name == "bkg" else 8_000
                _make_synthetic(_path, _n, _name, seed=list(FILES).index(_name) + 1)
            DATA_STATUS[_name] = (_path, "synthetic")
        else:
            _st = _download(_url, _path, _md, lambda m: log_progress(CFG["log_path"], m))
            if _st == "downloaded":
                hub_push(_path)  # next session restores it from the bucket, not Zenodo
            log_progress(CFG["log_path"], f"data {_name}: {_fn} {_st}")
            DATA_STATUS[_name] = (_path, _st)
    DATA_STATUS
    return DATA_STATUS, SIGNALS


@app.cell
def _(DATA_STATUS, SIGNALS, atomic_write, np, os, ram_guard):
    # ---- 5. LOAD into float32 .npy (19 x 3 per event), check the slot layout ----------
    def _load(name):
        import h5py

        _path = DATA_STATUS[name][0]
        _npy = _path + ".f32.npy"
        if os.path.exists(_npy):
            return np.load(_npy, mmap_mode="r"), None
        with h5py.File(_path, "r") as _f:
            if "Particles" not in _f:
                raise KeyError(f"{_path}: no 'Particles' dataset; keys are {list(_f.keys())}")
            _ds = _f["Particles"]
            ram_guard(_ds.shape[0] * 19 * 4 * 4 * 2 / 2**30, f"load {name}")
            _out = np.empty((_ds.shape[0], 19, 3), np.float32)
            _cls_seen = np.zeros((19, 8), np.int64)
            _step = 500_000
            for _a in range(0, _ds.shape[0], _step):
                _blk = np.asarray(_ds[_a:_a + _step], dtype=np.float32)
                _out[_a:_a + _step] = _blk[..., :3]
                _c = np.clip(_blk[..., 3].astype(np.int64), 0, 7)
                for _slot in range(19):
                    _cls_seen[_slot] += np.bincount(_c[:, _slot], minlength=8)
        atomic_write(_npy, lambda p: np.save(p, _out))
        return np.load(_npy, mmap_mode="r"), _cls_seen

    RAW = {}
    LAYOUT_CHECK = {}
    for _name in ["bkg"] + SIGNALS:
        RAW[_name], _cls = _load(_name)
        if _cls is not None:
            # most common non-zero class id per slot; expected: MET, e x4, mu x4, jet x10
            LAYOUT_CHECK[_name] = [int(np.argmax(_cls[_s, 1:]) + 1) for _s in range(19)]
    _met_eta_max = float(np.abs(RAW["bkg"][:100_000, 0, 1]).max())
    N_EVENTS = {k: int(v.shape[0]) for k, v in RAW.items()}
    {"events": N_EVENTS, "class id per slot (first load only)": LAYOUT_CHECK,
     "max |eta| of MET (should be 0)": _met_eta_max}
    return N_EVENTS, RAW


@app.cell
def _(CFG, N_EVENTS, np):
    # ---- 6. FIXED BACKGROUND SPLIT ---------------------------------------------------
    _rng = np.random.default_rng(CFG["split_seed"])
    _perm = _rng.permutation(N_EVENTS["bkg"])
    IDX_TRAIN = np.sort(_perm[: CFG["n_train"]])
    IDX_VAL = np.sort(_perm[CFG["n_train"]: CFG["n_train"] + CFG["n_val"]])
    IDX_POOL = np.sort(_perm[CFG["n_train"] + CFG["n_val"]:])
    assert len(IDX_POOL) > 0, "background file smaller than n_train + n_val"
    {"train": len(IDX_TRAIN), "val": len(IDX_VAL), "calibration/test pool": len(IDX_POOL)}
    return IDX_POOL, IDX_TRAIN, IDX_VAL


@app.cell
def _(mo):
    mo.md(r"""
    ## Input representations

    * **raw57**: pT, eta, phi for all 19 objects (AE and VAE baselines, as in
      Govorkova et al. 2022). Every entry is standardized with statistics that include
      the zero padding (what an input BatchNorm layer sees), and padded entries are left
      in place, so the network can tell an absent object from an average one. The
      reconstruction error is summed over the entries of objects that are present.
    * **pt19**: the 19 pT values scaled to the background maximum, non-zero values
      moved to [0.1, 1] (Dillon et al. 2025 spiking AE).
    * **sym**: symmetry-canonical form. The event is rotated so the leading visible
      object has phi = 0, mirrored in eta so it has eta >= 0, and mirrored in phi so the
      next object has phi >= 0. Those three always-constant numbers are dropped and the
      object counts (n_e, n_mu, n_jet) and log HT are appended. Rotations in phi and the
      two mirrors are exact symmetries of unpolarised pp collisions, so the detector
      cannot waste capacity on them.
    """)
    return


@app.cell
def _(np):
    # ---- 7. FEATURE MAPS (pure numpy, chunk-friendly) --------------------------------
    def wrap_phi(p):
        return (p + np.pi) % (2 * np.pi) - np.pi

    def feat_raw57(X):
        _pt, _eta, _phi = X[..., 0], X[..., 1], X[..., 2]
        _f = np.stack([_pt, _eta, _phi], axis=-1)  # standardized pT, as in Govorkova et al. 2022
        _mask = np.repeat((_pt > 0)[..., None], 3, axis=-1)
        _mask[:, 0, :] = True  # MET always present
        return _f.reshape(len(X), -1).astype(np.float32), _mask.reshape(len(X), -1)

    def feat_pt19(X, pt_max):
        _x = X[..., 0] / pt_max[None, :]
        _x = np.where(X[..., 0] > 0, 0.1 + 0.9 * np.clip(_x, 0, 1), 0.0)
        _mask = np.ones_like(_x, dtype=bool)
        return _x.astype(np.float32), _mask

    def feat_sym(X):
        _pt, _eta, _phi = X[..., 0], X[..., 1], X[..., 2]
        _present = _pt > 0
        _n = len(X)
        # leading visible object (slots 1..18); fall back to MET if the event has none
        _vis_pt = _pt[:, 1:]
        _lead = np.argmax(_vis_pt, axis=1) + 1
        _has_vis = _vis_pt.max(axis=1) > 0
        _lead = np.where(_has_vis, _lead, 0)
        _ar = np.arange(_n)
        _phi0 = _phi[_ar, _lead]
        _eta_sign = np.where(_eta[_ar, _lead] < 0, -1.0, 1.0)
        _dphi = np.where(_present, wrap_phi(_phi - _phi0[:, None]), 0.0)
        _eta2 = np.where(_present, _eta * _eta_sign[:, None], 0.0)
        # phi mirror: make the highest-pT object other than the leader sit at phi >= 0
        _pt_other = np.where(np.arange(19)[None, :] == _lead[:, None], -1.0, _pt)
        _second = np.argmax(_pt_other, axis=1)
        _phi_sign = np.where(_dphi[_ar, _second] < 0, -1.0, 1.0)
        _dphi = _dphi * _phi_sign[:, None]
        _f = np.stack([_pt, _eta2, _dphi], axis=-1).reshape(_n, -1)
        _mask = np.repeat(_present[..., None], 3, axis=-1)
        _mask[:, 0, :] = True
        _mask = _mask.reshape(_n, -1)
        # MET eta is identically 0; leader phi is 0 by construction -> both carry no info
        _counts = np.stack([_present[:, 1:5].sum(1), _present[:, 5:9].sum(1),
                            _present[:, 9:19].sum(1), np.log1p(_pt[:, 9:19].sum(1))], 1)
        _f = np.concatenate([_f, _counts], axis=1).astype(np.float32)
        _mask = np.concatenate([_mask, np.ones((_n, 4), bool)], axis=1)
        return _f, _mask

    return feat_pt19, feat_raw57, feat_sym


@app.cell
def _(IDX_TRAIN, RAW, feat_pt19, feat_raw57, feat_sym, np):
    # ---- 8. FEATURE NORMALISATION from training background only -----------------------
    _Xtr = np.asarray(RAW["bkg"][IDX_TRAIN])
    PT_MAX = np.maximum(_Xtr[..., 0].max(axis=0), 1e-6).astype(np.float32)

    def _stats(fn):
        import warnings

        warnings.filterwarnings("ignore", category=RuntimeWarning)
        _f, _m = fn(_Xtr)
        # statistics over ALL entries, zero padding included (what an input BatchNorm sees),
        # so an absent object stays distinguishable from an average one
        _mu = _f.mean(axis=0)
        _sd = _f.std(axis=0)
        _sd = np.where(_sd < 1e-6, 1.0, _sd)
        return _mu.astype(np.float32), _sd.astype(np.float32)

    NORM = {"raw57": _stats(feat_raw57), "sym": _stats(feat_sym)}

    def featurize(kind, X):
        """Returns (x, mask) float32/bool; padded objects are set to 0 after scaling."""
        if kind == "pt19":
            return feat_pt19(X, PT_MAX)
        _fn = feat_raw57 if kind == "raw57" else feat_sym
        _f, _m = _fn(X)
        _mu, _sd = NORM[kind]
        _f = ((_f - _mu) / _sd).astype(np.float32)  # padding kept (not overwritten)
        return _f, _m

    FEAT_DIM = {k: featurize(k, _Xtr[:2])[0].shape[1] for k in ("raw57", "pt19", "sym")}
    del _Xtr
    FEAT_DIM
    return FEAT_DIM, featurize


@app.cell
def _(nn, torch):
    # ---- 9. MODELS -----------------------------------------------------------------
    class SpikeFn(torch.autograd.Function):
        """Heaviside forward, fast-sigmoid surrogate gradient backward."""

        @staticmethod
        def forward(ctx, v):
            ctx.save_for_backward(v)
            return (v >= 0).to(v.dtype)

        @staticmethod
        def backward(ctx, g):
            (v,) = ctx.saved_tensors
            return g / (1.0 + 5.0 * v.abs()) ** 2

    spike = SpikeFn.apply

    # Errors are SUMMED over the entries of objects that are present (padding ignored), as in
    # Govorkova et al. 2022. Averaging instead would dilute events with extra objects, which
    # is exactly what several signals look like.
    def masked_mse(xh, x, m):
        return (((xh - x) ** 2) * m).sum(1)

    def masked_l1(xh, x, m):
        return ((xh - x).abs() * m).sum(1)

    class DenseAE(nn.Module):
        """Govorkova et al. 2022 DNN AE: 57-32-16-3-16-32-57, score = masked MSE."""

        def __init__(self, d, latent=3):
            super().__init__()
            _act = lambda: nn.LeakyReLU(0.3)
            self.enc = nn.Sequential(nn.Linear(d, 32), nn.BatchNorm1d(32), _act(),
                                     nn.Linear(32, 16), nn.BatchNorm1d(16), _act(),
                                     nn.Linear(16, latent))
            self.dec = nn.Sequential(nn.Linear(latent, 16), nn.BatchNorm1d(16), _act(),
                                     nn.Linear(16, 32), nn.BatchNorm1d(32), _act(),
                                     nn.Linear(32, d))

        def loss(self, x, m):
            return masked_mse(self.dec(self.enc(x)), x, m).mean()

        def score(self, x, m):
            return masked_mse(self.dec(self.enc(x)), x, m)

        def macs(self):
            return sum(l.in_features * l.out_features for l in self.modules() if isinstance(l, nn.Linear))

    class AxoVAE(nn.Module):
        """AXOL1TL-style VAE, latent 8; deployed score = sum of squared latent means
        (encoder only on the FPGA)."""

        def __init__(self, d, latent=8, beta=0.8):
            super().__init__()
            self.beta = beta
            _act = lambda: nn.LeakyReLU(0.3)
            self.enc = nn.Sequential(nn.Linear(d, 32), nn.BatchNorm1d(32), _act(),
                                     nn.Linear(32, 16), nn.BatchNorm1d(16), _act())
            self.mu = nn.Linear(16, latent)
            self.logvar = nn.Linear(16, latent)
            self.dec = nn.Sequential(nn.Linear(latent, 16), _act(), nn.Linear(16, 32), _act(),
                                     nn.Linear(32, d))

        def loss(self, x, m):
            _h = self.enc(x)
            _mu, _lv = self.mu(_h), self.logvar(_h).clamp(-10, 10)
            _z = _mu + torch.randn_like(_mu) * torch.exp(0.5 * _lv)
            _rec = masked_mse(self.dec(_z), x, m)
            _kl = -0.5 * (1 + _lv - _mu ** 2 - _lv.exp()).sum(1)
            return ((1 - self.beta) * _rec + self.beta * _kl).mean()

        def score(self, x, m):
            return (self.mu(self.enc(x)) ** 2).sum(1)

        def macs(self):
            return sum(l.in_features * l.out_features for l in [self.enc[0], self.enc[3], self.mu])

    class DillonSNNAE(nn.Module):
        """Dillon, Harkin, Javed 2025: LIF autoencoder 19-24-12-4-12-24-19, pT only.
        Constant-current input for T steps, subtract reset, membrane readout at output."""

        def __init__(self, d=19, T=5, beta=0.9, thr=1.2):
            super().__init__()
            self.T, self.beta, self.thr = T, beta, thr
            self.sizes = [d, 24, 12, 4, 12, 24, d]
            self.fcs = nn.ModuleList(nn.Linear(a, b) for a, b in zip(self.sizes[:-1], self.sizes[1:]))

        def forward(self, x, count=False):
            _mem = [torch.zeros(x.shape[0], s, device=x.device) for s in self.sizes[1:]]
            _out = 0.0
            _spk_count = torch.zeros(x.shape[0], device=x.device)
            _ac = torch.zeros(x.shape[0], device=x.device)
            for _t in range(self.T):
                _h = x
                for _i, _fc in enumerate(self.fcs):
                    _cur = _fc(_h)
                    if _i == len(self.fcs) - 1:
                        _out = _out + _cur
                        break
                    _mem[_i] = self.beta * _mem[_i] + _cur
                    _s = spike(_mem[_i] - self.thr)
                    _mem[_i] = _mem[_i] - _s * self.thr
                    if count:
                        _spk_count = _spk_count + _s.sum(1)
                        _ac = _ac + _s.sum(1) * self.fcs[_i + 1].out_features
                    _h = _s
            return _out / self.T, _spk_count, _ac

        def loss(self, x, m):
            return masked_mse(self.forward(x)[0], x, m).mean()

        def score(self, x, m):
            return masked_mse(self.forward(x)[0], x, m)

        def ops(self, x, m):
            _, _spk, _ac = self.forward(x, count=True)
            _n_neurons = sum(self.sizes[1:-1]) * self.T
            _mac_in = self.sizes[0] * self.sizes[1] * self.T  # analog input layer
            return _mac_in, _ac, _spk / _n_neurons

    def fake_quant(w, bits):
        _qmax = 2 ** (bits - 1) - 1
        _s = w.detach().abs().max().clamp(min=1e-8) / _qmax
        _wq = torch.clamp(torch.round(w / _s), -_qmax, _qmax)
        return w + (_wq * _s - w).detach(), _s  # straight-through estimator

    class QSpikeAE(nn.Module):
        """Integer spiking AE (ours). Non-leaky integrate-and-fire with subtract reset,
        int8 weights, learnable per-neuron integer thresholds, one output bias.
        The input layer is a single int16 x int8 MAC pass whose current is reused for all T
        steps; every later layer only adds the weights of neurons that spiked
        (accumulate-only). Output = summed integer currents. Score = masked L1.
        Training uses fake-quantised weights AND thresholds, so the float graph and the
        integer graph make the same spike decisions up to float32 round-off."""

        def __init__(self, d, T=2, bits=8, sizes=(32, 16, 8, 16, 32)):
            super().__init__()
            self.T, self.bits = T, bits
            self.sizes = [d, *sizes, d]
            self.fcs = nn.ModuleList(nn.Linear(a, b, bias=False)
                                     for a, b in zip(self.sizes[:-1], self.sizes[1:]))
            for _fc in self.fcs:
                nn.init.normal_(_fc.weight, 0.0, 1.0 / _fc.in_features ** 0.5)
            self.thr = nn.ParameterList(nn.Parameter(torch.full((s,), 0.3)) for s in self.sizes[1:-1])
            self.out_bias = nn.Parameter(torch.zeros(d))
            # Inputs are int16 (weights stay int8). Standardized pT has an extremely long tail
            # (background reaches ~250 sd at the 1e-5 quantile, A->4l thousands of sd), and the
            # 1e-5 operating point lives in that tail: clipping or compressing it costs ~40x in
            # A->4l efficiency. int16 covers +-4096 sd in steps of 0.125 sd.
            self.in_bits = 16
            self.x_scale = 4096.0 / (2 ** (self.in_bits - 1) - 1)

        def quant_input(self, x):
            _qmax = 2 ** (self.in_bits - 1) - 1
            _xq = torch.clamp(torch.round(x / self.x_scale), -_qmax, _qmax)
            return x + (_xq * self.x_scale - x).detach()

        def _qthr(self, i, s):
            _t = self.thr[i].clamp(min=0.02)
            return _t + (torch.ceil(_t / s - 1e-6) * s - _t).detach()

        def forward(self, x):
            _x = self.quant_input(x)
            _wq = [fake_quant(fc.weight, self.bits) for fc in self.fcs]
            _ws = [w for w, _ in _wq]
            _sc = [self.x_scale * _wq[0][1]] + [s for _, s in _wq[1:]]
            _cur0 = _x @ _ws[0].t()
            _mem = [torch.zeros(x.shape[0], s, device=x.device) for s in self.sizes[1:-1]]
            _th = [self._qthr(i, _sc[i]) for i in range(len(self.sizes) - 2)]
            _out = 0.0
            for _t in range(self.T):
                _h = None
                for _i in range(len(_ws)):
                    _cur = _cur0 if _i == 0 else _h @ _ws[_i].t()
                    if _i == len(_ws) - 1:
                        _out = _out + _cur
                        break
                    _mem[_i] = _mem[_i] + _cur
                    _s = spike(_mem[_i] - _th[_i])
                    _mem[_i] = _mem[_i] - _s * _th[_i]
                    _h = _s
            return _out / self.T + self.out_bias

        def loss(self, x, m):
            return masked_l1(self.forward(x), x, m).mean()

        def score(self, x, m):
            return masked_l1(self.forward(x), x, m)

        @torch.no_grad()
        def export_int(self):
            """Integer parameters: int weights, integer thresholds, integer output bias."""
            _qmax = 2 ** (self.bits - 1) - 1
            _W, _S = [], []
            for fc in self.fcs:
                _s = fc.weight.abs().max().clamp(min=1e-8) / _qmax
                _W.append(torch.clamp(torch.round(fc.weight / _s), -_qmax, _qmax).to(torch.int64).cpu())
                _S.append(float(_s))
            _sc = [_S[0] * self.x_scale] + _S[1:]
            _thr = [torch.ceil(self.thr[i].clamp(min=0.02).double().cpu() / _sc[i] - 1e-6).to(torch.int64)
                    for i in range(len(self.thr))]
            _bias = torch.round(self.out_bias.double().cpu() * self.T / _S[-1]).to(torch.int64)
            return {"W": _W, "scales": _S, "thr": _thr, "bias": _bias, "x_scale": self.x_scale,
                    "T": self.T, "out_scale": _S[-1], "qmax": _qmax,
                    "qmax_in": 2 ** (self.in_bits - 1) - 1}

    def _imm(a, b):
        """Exact integer matrix product a @ b.T for int64 tensors on any device.
        CUDA has no integer matmul, so the product runs in float64, which is exact for
        integers while every partial sum stays below 2**53; the bound is checked first."""
        _bound = int(a.abs().max()) * int(b.abs().max()) * a.shape[1] if a.numel() and b.numel() else 0
        assert _bound < 2 ** 52, f"integer matmul could lose exactness (bound {_bound})"
        return torch.round(a.double() @ b.double().t()).to(torch.int64)

    def int_forward(P, x, m):
        """Exact integer inference (int64). Score = sum_j m_j |tgt_j - out_j - bias_j| with
        tgt = round(T * x_q * x_scale / out_scale) (a per-feature constant multiply).
        Also returns exact accumulate counts and spike counts per event."""
        _dev = x.device
        _qmax = P["qmax_in"]
        _xq = torch.clamp(torch.round(x / P["x_scale"]), -_qmax, _qmax).to(torch.int64)
        _W = [w.to(_dev) for w in P["W"]]
        _thr = [t.to(_dev) for t in P["thr"]]
        _cur0 = _imm(_xq, _W[0])  # the only multiply-accumulate layer
        _mem = [torch.zeros(x.shape[0], w.shape[0], dtype=torch.int64, device=_dev) for w in _W[:-1]]
        _out = torch.zeros(x.shape[0], _W[-1].shape[0], dtype=torch.int64, device=_dev)
        _acs = torch.zeros(x.shape[0], dtype=torch.int64, device=_dev)
        _spikes = torch.zeros(x.shape[0], dtype=torch.int64, device=_dev)
        for _t in range(P["T"]):
            _h = None
            for _i in range(len(_W)):
                _cur = _cur0 if _i == 0 else _imm(_h, _W[_i])
                if _i == len(_W) - 1:
                    _out = _out + _cur
                    break
                _mem[_i] = _mem[_i] + _cur
                _s = (_mem[_i] >= _thr[_i]).to(torch.int64)
                _mem[_i] = _mem[_i] - _s * _thr[_i]
                _spikes = _spikes + _s.sum(1)
                _acs = _acs + _s.sum(1) * _W[_i + 1].shape[0]
                _h = _s
        _tgt = torch.round(_xq.double() * (P["T"] * P["x_scale"] / P["out_scale"])).to(torch.int64)
        _score = ((_tgt - _out - P["bias"].to(_dev)).abs() * m.to(torch.int64)).sum(1)
        return _score, _acs, _spikes

    return AxoVAE, DenseAE, DillonSNNAE, QSpikeAE, int_forward


@app.cell
def _(mo):
    mo.md(r"""
    **Note on the integer model.** Training uses float fake-quantisation. Deployment
    and *all* reported scores use `int_forward`, which is pure int64 arithmetic: one
    int16 x int8 multiply-accumulate layer, then accumulate-only layers driven by binary
    spikes, integer thresholds and an integer L1 score. (GPUs have no integer matrix multiply, so that one
    layer is computed in float64, which is exact here: every sum is an integer far below 2^53,
    and the code checks this bound.) The membrane reset subtracts the
    integer threshold, which equals the float reset up to the rounding of 1/scale, so the
    integer path is the definition of the detector and is what a C++ or FPGA kernel must
    reproduce bit for bit.
    """)
    return


@app.cell
def _(
    AxoVAE,
    CFG,
    CFG_HASH,
    DEVICE,
    DenseAE,
    DillonSNNAE,
    FEAT_DIM,
    IDX_TRAIN,
    IDX_VAL,
    QSpikeAE,
    RAW,
    RUN_START,
    atomic_write,
    featurize,
    gpu_free,
    hub_delete,
    hub_push,
    log_progress,
    np,
    os,
    time,
    torch,
    trim_ram,
    vram_report,
):
    # ---- 10. TRAIN every (model, seed); resumable per unit -----------------------------
    MODELS = {
        # name: (input kind, constructor, epochs)
        "AE": ("raw57", lambda d: DenseAE(d), CFG["epochs"]),
        "VAE": ("raw57", lambda d: AxoVAE(d), CFG["epochs"]),
        "SNN-Dillon": ("pt19", lambda d: DillonSNNAE(d, CFG["dillon_T"], CFG["dillon_beta"], CFG["dillon_thr"]), CFG["snn_epochs"]),
        "QSNN-raw": ("raw57", lambda d: QSpikeAE(d, CFG["q_T"], CFG["q_bits"]), CFG["snn_epochs"]),
        "QSNN-sym": ("sym", lambda d: QSpikeAE(d, CFG["q_T"], CFG["q_bits"]), CFG["snn_epochs"]),
    }

    def ckpt_path(name, seed):
        return os.path.join(CFG["ckpt_dir"], f"{name}_s{seed}_{CFG_HASH}.pt")

    def _to_dev(kind, idx):
        _X = np.asarray(RAW["bkg"][idx])
        _f, _m = featurize(kind, _X)
        return torch.from_numpy(_f).to(DEVICE), torch.from_numpy(_m.astype(np.float32)).to(DEVICE)

    def _train_one(name, seed, data):
        _kind, _ctor, _epochs = MODELS[name]
        _xtr, _mtr, _xva, _mva = data
        torch.manual_seed(seed)
        np.random.seed(seed)
        _model = _ctor(FEAT_DIM[_kind]).to(DEVICE)
        _opt = torch.optim.Adam(_model.parameters(), lr=CFG["lr"])
        _sched = torch.optim.lr_scheduler.CosineAnnealingLR(_opt, T_max=max(1, _epochs))
        _best, _best_state, _log = float("inf"), None, []
        _g = torch.Generator(device="cpu").manual_seed(seed)
        _start = 0
        _part = ckpt_path(name, seed).replace(".pt", ".partial.pt")
        if os.path.exists(_part):  # resume mid-unit from the last finished epoch
            _ck = torch.load(_part, map_location=DEVICE, weights_only=False)
            _model.load_state_dict(_ck["model"])
            _opt.load_state_dict(_ck["opt"])
            _sched.load_state_dict(_ck["sched"])
            _g.set_state(_ck["gen"])
            torch.set_rng_state(_ck["torch_rng"])
            _best, _best_state, _log, _start = _ck["best"], _ck["best_state"], _ck["log"], _ck["epoch"] + 1
            log_progress(CFG["log_path"], f"resuming {name} seed {seed} at epoch {_start}/{_epochs}")
        for _ep in range(_start, _epochs):
            _model.train()
            _perm = torch.randperm(_xtr.shape[0], generator=_g).to(DEVICE)
            _tot, _nb = 0.0, 0
            for _a in range(0, _xtr.shape[0], CFG["batch"]):
                _ix = _perm[_a:_a + CFG["batch"]]
                if len(_ix) < 2:
                    continue
                _loss = _model.loss(_xtr[_ix], _mtr[_ix])
                _opt.zero_grad(set_to_none=True)
                _loss.backward()
                _opt.step()
                _tot += _loss.item()
                _nb += 1
            _sched.step()
            _model.eval()
            with torch.no_grad():
                _vl = np.mean([_model.loss(_xva[a:a + 65536], _mva[a:a + 65536]).item()
                               for a in range(0, _xva.shape[0], 65536)])
            _log.append((_ep, _tot / max(_nb, 1), float(_vl)))
            if _vl < _best:
                _best = _vl
                _best_state = {k: v.detach().cpu().clone() for k, v in _model.state_dict().items()}
            _snap = {"model": _model.state_dict(), "opt": _opt.state_dict(), "sched": _sched.state_dict(),
                     "gen": _g.get_state(), "torch_rng": torch.get_rng_state(), "best": _best,
                     "best_state": _best_state, "log": _log, "epoch": _ep}
            atomic_write(_part, lambda p, s=_snap: torch.save(s, p))
            hub_push(_part)
        return _best_state, _log

    TRAIN_LOG = {}
    _cache = {}
    for _name in MODELS:
        _kind = MODELS[_name][0]
        for _seed in CFG["seeds"]:
            _p = ckpt_path(_name, _seed)
            if os.path.exists(_p):
                TRAIN_LOG[(_name, _seed)] = torch.load(_p, map_location="cpu", weights_only=False)["log"]
                continue
            if _kind not in _cache:
                _cache.clear()
                gpu_free()
                _cache[_kind] = (*_to_dev(_kind, IDX_TRAIN), *_to_dev(_kind, IDX_VAL))
            if time.time() - RUN_START > CFG["deadline_h"] * 3600:
                log_progress(CFG["log_path"], f"deadline reached; skipping {_name} seed {_seed} (re-run to resume)")
                continue
            _t0 = time.time()
            try:
                _state, _lg = _train_one(_name, _seed, _cache[_kind])
                if _state is None or not np.isfinite(min(x[2] for x in _lg)):
                    raise FloatingPointError("validation loss never finite")
            except Exception as _e:  # one bad unit must not kill an unattended run
                log_progress(CFG["log_path"], f"FAILED {_name} seed {_seed}: {type(_e).__name__}: {_e}")
                gpu_free()
                continue
            atomic_write(_p, lambda p, s=_state, l=_lg: torch.save({"state": s, "log": l}, p))
            hub_push(_p)
            _part = _p.replace(".pt", ".partial.pt")
            if os.path.exists(_part):
                os.remove(_part)
                hub_delete(_part)
            TRAIN_LOG[(_name, _seed)] = _lg
            log_progress(CFG["log_path"], f"trained {_name} seed {_seed} in {time.time() - _t0:.0f}s, "
                                          f"best val {min(x[2] for x in _lg):.4g}, VRAM {vram_report()}")
    _cache.clear()
    gpu_free()
    trim_ram()
    {k: round(min(x[2] for x in v), 5) for k, v in TRAIN_LOG.items()}
    return MODELS, ckpt_path


@app.cell
def _(
    CFG,
    CFG_HASH,
    DEVICE,
    FEAT_DIM,
    IDX_POOL,
    MODELS,
    RAW,
    SIGNALS,
    atomic_write,
    ckpt_path,
    featurize,
    gpu_free,
    hub_push,
    int_forward,
    log_progress,
    np,
    os,
    torch,
    trim_ram,
):
    # ---- 11. SCORE pool + signals; exact ops for spiking models; resumable -------------
    def score_path(name, seed, ds):
        return os.path.join(CFG["score_dir"], f"{name}_s{seed}_{ds}_{CFG_HASH}.npy")

    def _rows(ds):
        return IDX_POOL if ds == "bkg" else np.arange(RAW[ds].shape[0])

    @torch.inference_mode()
    def _score_all(name, seed):
        _kind, _ctor, _ = MODELS[name]
        _model = _ctor(FEAT_DIM[_kind]).to(DEVICE)
        _model.load_state_dict(torch.load(ckpt_path(name, seed), map_location=DEVICE, weights_only=False)["state"])
        _model.eval()
        _P = _model.export_int() if name.startswith("QSNN") else None
        _ops = {"acs": [], "spk": [], "macs": None}
        for _ds in ["bkg"] + SIGNALS:
            _out_p = score_path(name, seed, _ds)
            # spiking models: the operation counts come from the background pass, so after an
            # interruption the background is scored again to recover them
            if os.path.exists(_out_p) and not (_ds == "bkg" and name not in ("AE", "VAE")):
                continue
            _r = _rows(_ds)
            _res = np.empty(len(_r), np.float64)
            for _a in range(0, len(_r), CFG["score_chunk"]):
                _X = np.asarray(RAW[_ds][_r[_a:_a + CFG["score_chunk"]]])
                _f, _m = featurize(_kind, _X)
                _x = torch.from_numpy(_f).to(DEVICE)
                _mt = torch.from_numpy(_m.astype(np.float32)).to(DEVICE)
                if _P is not None:
                    _s, _ac, _sp = int_forward(_P, _x, _mt)
                    _res[_a:_a + len(_X)] = _s.cpu().numpy().astype(np.float64)
                    if _ds == "bkg":
                        _ops["acs"].append(_ac.cpu().numpy())
                        _ops["spk"].append(_sp.cpu().numpy())
                else:
                    _res[_a:_a + len(_X)] = _model.score(_x, _mt).double().cpu().numpy()
                    if _ds == "bkg" and name == "SNN-Dillon":
                        _mi, _ac, _fr = _model.ops(_x, _mt)
                        _ops["acs"].append(_ac.cpu().numpy())
                        _ops["spk"].append(_fr.cpu().numpy())
                        _ops["macs"] = _mi
            atomic_write(_out_p, lambda p, r=_res: np.save(p, r))
            hub_push(_out_p)
        # operation summary (background pool)
        if name in ("AE", "VAE"):
            _summ = {"MAC": _model.macs(), "AC": 0, "firing_%": None}
        elif _ops["acs"]:
            _ac = np.concatenate(_ops["acs"]).astype(np.float64)
            _sp = np.concatenate(_ops["spk"]).astype(np.float64)
            if name == "SNN-Dillon":
                _summ = {"MAC": _ops["macs"], "AC": float(_ac.mean()), "firing_%": 100 * float(_sp.mean())}
            else:
                _n_neur = sum(w.shape[0] for w in _P["W"][:-1]) * _P["T"]
                _summ = {"MAC": int(_P["W"][0].numel()), "AC": float(_ac.mean()),
                         "AC_p99": float(np.percentile(_ac, 99)), "AC_max": float(_ac.max()),
                         "firing_%": 100 * float(_sp.mean()) / _n_neur}
        else:
            _summ = None
        del _model
        gpu_free()
        return _summ

    OPS = {}
    DONE_MODELS = {}  # model -> seeds whose scores exist; every later cell uses only these
    for _name in MODELS:
        for _seed in CFG["seeds"]:
            if not os.path.exists(ckpt_path(_name, _seed)):
                continue  # failed or skipped in training; logged there
            _op_p = os.path.join(CFG["score_dir"], f"{_name}_s{_seed}_ops_{CFG_HASH}.npy")
            if os.path.exists(_op_p):
                OPS[(_name, _seed)] = np.load(_op_p, allow_pickle=True).item()
                DONE_MODELS.setdefault(_name, []).append(_seed)
                continue
            try:
                _summ = _score_all(_name, _seed)
            except Exception as _e:  # one bad unit must not kill an unattended run
                log_progress(CFG["log_path"], f"FAILED scoring {_name} seed {_seed}: {type(_e).__name__}: {_e}")
                gpu_free()
                continue
            DONE_MODELS.setdefault(_name, []).append(_seed)
            if _summ is not None:
                atomic_write(_op_p, lambda p, s=_summ: np.save(p, np.array(s, dtype=object)))
                hub_push(_op_p)
            OPS[(_name, _seed)] = _summ
            log_progress(CFG["log_path"], f"scored {_name} seed {_seed}: {_summ}")
    assert DONE_MODELS, "no model finished training; see progress.log"
    trim_ram()

    def load_scores(name, seed):
        """Integer scores (QSNN) tie a lot. Ties are broken by an independent uniform
        jitter in [0, 0.5), i.e. randomised tie-breaking, which keeps the order-statistic
        guarantee exact (in hardware: one pseudo-random bit pattern per event)."""
        _out = {}
        for _i, _ds in enumerate(["bkg"] + SIGNALS):
            _v = np.load(score_path(name, seed, _ds))
            if name.startswith("QSNN"):
                _v = _v + 0.5 * np.random.default_rng(1000 * seed + _i).random(len(_v))
            _out[_ds] = _v
        return _out

    {"finished (model: seeds)": DONE_MODELS}
    return DONE_MODELS, OPS, load_scores


@app.cell
def _(mo):
    mo.md(r"""
    ## Certified threshold (the core of the letter)

    Score $n$ background events never used in training, sort them in decreasing order
    $s_{(1)} \ge \dots \ge s_{(n)}$ and accept an event when its score is **strictly
    above** $t_k = s_{(k+1)}$. If background scores are exchangeable, the true
    false-positive rate of this rule, $U_k = P(S > t_k)$, satisfies
    $U_k \preceq \mathrm{Beta}(k+1,\, n-k)$ (equality without ties). Choosing

    $$k^\* = \max\{k : F_{\mathrm{Beta}(k+1,n-k)}(\alpha) \ge 1-\delta\}$$

    gives $P(U_{k^\*} \le \alpha) \ge 1-\delta$ for *any* score function, model or
    input representation (Wilks 1941; the binomial dual is Clopper-Pearson). The usual
    "empirical quantile" rule takes $k = \lfloor n\alpha \rfloor$ and has no such
    guarantee: its true rate is $\approx\alpha$ only in median.

    **Certification tax.** To first order the signal efficiency given up is
    $\Delta\mathrm{TPR} \approx \Lambda(t)\,(\alpha - k^\*/n)$ with $\Lambda$ the ROC
    slope (local likelihood ratio) at the operating point, and
    $k^\*/n = \alpha\,[1 - z_{1-\delta}/\sqrt{n\alpha} + O(1/(n\alpha))]$.
    """)
    return


@app.cell
def _(np):
    # ---- 12. CERTIFICATION + STATISTICS LIBRARY ---------------------------------------
    from scipy import stats as _st

    def cert_k(n, alpha, delta):
        """Largest k with P(Beta(k+1, n-k) <= alpha) >= 1-delta; -1 if even k=0 fails."""
        _k = int(np.floor(n * alpha))
        while _k >= 0 and _st.beta.cdf(alpha, _k + 1, n - _k) < 1 - delta:
            _k -= 1
        return _k

    def threshold_from(scores_desc, k):
        """Accept if score > threshold. k events of the calibration set pass."""
        if k < 0:
            return np.inf
        return scores_desc[k]

    def nominal_k(n, alpha):
        return max(int(np.floor(n * alpha)), 0)

    def tpr(sig_scores, t):
        return float(np.mean(sig_scores > t))

    def cp_lower(x, n, delta):
        """One-sided Clopper-Pearson lower bound: P(p >= bound) >= 1 - delta."""
        return 0.0 if x == 0 else float(_st.beta.ppf(delta, x, n - x + 1))

    def cp_upper(x, n, delta):
        return 1.0 if x == n else float(_st.beta.ppf(1 - delta, x + 1, n - x))

    def auc(bkg, sig, max_n=2_000_000, seed=0):
        """Mann-Whitney AUC with average ranks for ties (subsampled for speed)."""
        _r = np.random.default_rng(seed)
        _b = bkg if len(bkg) <= max_n else _r.choice(bkg, max_n, replace=False)
        _s = sig if len(sig) <= max_n else _r.choice(sig, max_n, replace=False)
        _all = np.concatenate([_b, _s])
        _ranks = _st.rankdata(_all)
        return float((_ranks[len(_b):].sum() - len(_s) * (len(_s) + 1) / 2) / (len(_b) * len(_s)))

    def realized_fpr_band(n, alpha, q=(0.05, 0.95)):
        _k = nominal_k(n, alpha)
        return _st.beta.ppf(q, _k + 1, n - _k)

    def betabinom_pmf(c, m, k, n):
        """P(C=c) for test exceedances over the (k+1)-th largest of n calibration scores."""
        return _st.betabinom.pmf(c, m, k + 1, n - k)

    def local_slope(bkg_desc, sig, t_hi_k, t_lo_k):
        """ROC slope between two background ranks: d TPR / d FPR."""
        _n = len(bkg_desc)
        _t_hi, _t_lo = bkg_desc[t_hi_k], bkg_desc[t_lo_k]
        _dfpr = (np.sum(bkg_desc > _t_lo) - np.sum(bkg_desc > _t_hi)) / _n
        _dtpr = np.mean(sig > _t_lo) - np.mean(sig > _t_hi)
        return float(_dtpr / _dfpr) if _dfpr > 0 else np.nan

    return (
        auc,
        betabinom_pmf,
        cert_k,
        cp_lower,
        local_slope,
        nominal_k,
        realized_fpr_band,
        threshold_from,
        tpr,
    )


@app.cell
def _(CFG, cert_k, mo, nominal_k, realized_fpr_band):
    # ---- 13. THEORY TABLE: what a finite background sample can certify ------------------
    _rows = []
    for _n in ([5_000, 20_000, 60_000] if CFG["smoke"] else [300_000, 1_000_000, 2_000_000, 3_200_000, 5_000_000, 10_000_000]):
        _k = cert_k(_n, CFG["alpha"], CFG["delta"])
        _lo, _hi = realized_fpr_band(_n, CFG["alpha"])
        _rows.append(f"| {_n:,} | {nominal_k(_n, CFG['alpha'])} | {_k} | {max(_k, 0) / _n / CFG['alpha']:.2f} | {_lo / CFG['alpha']:.2f} - {_hi / CFG['alpha']:.2f} |")
    mo.md(
        "| calibration n | nominal k | certified k* | certified empirical rate / alpha | nominal true-rate 90% band / alpha |\n|---|---|---|---|---|\n"
        + "\n".join(_rows)
    )
    return


@app.cell
def _(
    CFG,
    DONE_MODELS,
    OPS,
    SIGNALS,
    auc,
    cert_k,
    cp_lower,
    load_scores,
    nominal_k,
    np,
    threshold_from,
    tpr,
):
    # ---- 14. MAIN TABLE: full pool as calibration ------------------------------------
    # Per (model, seed, signal): AUC, TPR at the nominal threshold, TPR at the certified
    # threshold, and a Clopper-Pearson lower bound on the certified TPR. The background
    # guarantee holds with prob >= 1-delta; the signal bound with >= 1-delta_sig, so both
    # hold jointly with prob >= 1-delta-delta_sig (union bound).
    MAIN = []
    for _name in DONE_MODELS:
        for _seed in DONE_MODELS[_name]:
            _S = load_scores(_name, _seed)
            _b = np.sort(_S["bkg"])[::-1]
            _n = len(_b)
            _kn, _kc = nominal_k(_n, CFG["alpha"]), cert_k(_n, CFG["alpha"], CFG["delta"])
            _tn, _tc = threshold_from(_b, _kn), threshold_from(_b, _kc)
            for _sig in SIGNALS:
                _x = int(np.sum(_S[_sig] > _tc))
                MAIN.append({
                    "model": _name, "seed": _seed, "signal": _sig,
                    "AUC": auc(_S["bkg"], _S[_sig], seed=_seed),
                    "TPR_nominal_%": 100 * tpr(_S[_sig], _tn),
                    "TPR_cert_%": 100 * _x / len(_S[_sig]),
                    "TPR_cert_lower_%": 100 * cp_lower(_x, len(_S[_sig]), CFG["delta_sig"]),
                    "bkg_pass_nominal": int(np.sum(_b > _tn)), "bkg_pass_cert": int(np.sum(_b > _tc)),
                    "n_cal": _n, "k_cert": _kc,
                })

    def summarise_main(rows):
        _out = {}
        for _r in rows:
            _key = (_r["model"], _r["signal"])
            _out.setdefault(_key, []).append(_r)
        _tab = []
        for (_m, _s), _rs in _out.items():
            _d = {"model": _m, "signal": _s}
            for _f in ("AUC", "TPR_nominal_%", "TPR_cert_%", "TPR_cert_lower_%"):
                _v = np.array([r[_f] for r in _rs])
                _d[_f] = f"{_v.mean():.4g} ± {_v.std(ddof=1) if len(_v) > 1 else 0:.2g}"
            _op = OPS.get((_m, _rs[0]["seed"]))
            _d["MAC/event"] = None if _op is None else _op["MAC"]
            _d["AC/event"] = None if _op is None else round(_op["AC"], 1)
            _d["firing_%"] = None if (_op is None or _op["firing_%"] is None) else round(_op["firing_%"], 2)
            _tab.append(_d)
        return _tab

    MAIN_TABLE = summarise_main(MAIN)
    MAIN_TABLE
    return MAIN, MAIN_TABLE


@app.cell
def _(
    CFG,
    DONE_MODELS,
    SIGNALS,
    cert_k,
    load_scores,
    local_slope,
    nominal_k,
    np,
    threshold_from,
):
    # ---- 15. SPLIT STUDY: coverage, rank instability, certification tax ------------------
    # Repeatedly split the pool into calibration (half) and test (half), and each signal
    # into halves A and B. For each split:
    #  * count test-background exceedances above the nominal and certified thresholds
    #    (theory: Beta-Binomial(m, k+1, n-k), exact under exchangeability);
    #  * record TPR (signal half B) at both thresholds for every model -> rank flips;
    #  * predict the tax OUT OF SAMPLE: ROC slope Lambda from test background + signal
    #    half A over the FPR window [k_cert/n, k_nom/n]; tax_pred = Lambda (k_nom-k_cert)/n.
    #    Compare with the tax measured on signal half B.
    _SC = {m: load_scores(m, DONE_MODELS[m][0]) for m in DONE_MODELS}
    _npool = len(_SC[next(iter(DONE_MODELS))]["bkg"])
    _ncal = _npool // 2
    _m_test = _npool - _ncal
    _kn = nominal_k(_ncal, CFG["alpha"])
    _kc = cert_k(_ncal, CFG["alpha"], CFG["delta"])
    _rng = np.random.default_rng(777)
    SPLITS = {"exceed_nom": {m: [] for m in DONE_MODELS}, "exceed_cert": {m: [] for m in DONE_MODELS},
              "tpr_nom": {(m, s): [] for m in DONE_MODELS for s in SIGNALS},
              "tpr_cert": {(m, s): [] for m in DONE_MODELS for s in SIGNALS},
              "tax_pred": {(m, s): [] for m in DONE_MODELS for s in SIGNALS}}
    for _r in range(CFG["n_splits"]):
        _perm = _rng.permutation(_npool)
        _cal_i, _test_i = _perm[:_ncal], _perm[_ncal:]
        _sig_half = {s: _rng.random(len(_SC[next(iter(DONE_MODELS))][s])) < 0.5 for s in SIGNALS}
        for _m in DONE_MODELS:
            _bc = np.sort(_SC[_m]["bkg"][_cal_i])[::-1]
            _bt_desc = np.sort(_SC[_m]["bkg"][_test_i])[::-1]
            _tn, _tc = threshold_from(_bc, _kn), threshold_from(_bc, _kc)
            SPLITS["exceed_nom"][_m].append(int(np.sum(_bt_desc > _tn)))
            SPLITS["exceed_cert"][_m].append(int(np.sum(_bt_desc > _tc)))
            # test ranks matching FPR k_cert/n and k_nom/n
            _r_lo = max(int(round(max(_kc, 0) * _m_test / _ncal)), 0)
            _r_hi = min(max(int(round(_kn * _m_test / _ncal)), _r_lo + 1), len(_bt_desc) - 1)
            for _s in SIGNALS:
                _sigA = _SC[_m][_s][_sig_half[_s]]
                _sigB = _SC[_m][_s][~_sig_half[_s]]
                SPLITS["tpr_nom"][(_m, _s)].append(float(np.mean(_sigB > _tn)))
                SPLITS["tpr_cert"][(_m, _s)].append(float(np.mean(_sigB > _tc)))
                _lam = local_slope(_bt_desc, _sigA, _r_lo, _r_hi)
                SPLITS["tax_pred"][(_m, _s)].append(_lam * (_kn - max(_kc, 0)) / _ncal)

    def _coverage(counts, k):
        # Given the pool, each random split is an independent random labelling, so the test
        # exceedance counts are i.i.d. across splits with the law below (continuous scores).
        # The p-values test the data against that law.
        from scipy import stats as _st3

        _counts = np.asarray(counts)
        _R = len(_counts)
        _theory_frac = float(1 - _st_cdf(np.floor(CFG["alpha"] * _m_test), _m_test, k, _ncal))
        _over = int(np.sum(_counts / _m_test > CFG["alpha"]))
        _bb = _st3.betabinom(_m_test, k + 1, _ncal - k)
        _z_mean = (_counts.mean() - _bb.mean()) / (_bb.std() / np.sqrt(_R))
        return {
            "mean_test_FPR/alpha": float(_counts.mean() / _m_test / CFG["alpha"]),
            "theory_mean/alpha": float((k + 1) / (_ncal + 1) / CFG["alpha"]),
            "frac_splits_test_FPR>alpha": _over / _R,
            "theory_frac": _theory_frac,
            "p_value_frac (binomial, two-sided)": float(_st3.binomtest(_over, _R, _theory_frac).pvalue),
            "z_mean_count": float(_z_mean),
            "p_value_mean (two-sided)": float(2 * _st3.norm.sf(abs(_z_mean))),
        }

    def _st_cdf(c, m, k, n):
        from scipy import stats as _st2
        return _st2.betabinom.cdf(c, m, k + 1, n - k)

    COVERAGE = {m: {"nominal": _coverage(SPLITS["exceed_nom"][m], _kn),
                    "certified": _coverage(SPLITS["exceed_cert"][m], _kc)} for m in DONE_MODELS}
    SPLIT_META = {"n_cal": _ncal, "m_test": _m_test, "k_nominal": _kn, "k_cert": _kc,
                  "n_splits": CFG["n_splits"]}
    {"meta": SPLIT_META, "coverage (every model)": COVERAGE}
    return COVERAGE, SPLITS, SPLIT_META


@app.cell
def _(DONE_MODELS, SIGNALS, SPLITS, np):
    # ---- 16. RANK INSTABILITY + TAX: theory vs measurement -----------------------------
    _names = list(DONE_MODELS)
    RANK_FLIPS = []
    for _s in SIGNALS:
        for _i in range(len(_names)):
            for _j in range(_i + 1, len(_names)):
                _a = np.array(SPLITS["tpr_nom"][(_names[_i], _s)])
                _b = np.array(SPLITS["tpr_nom"][(_names[_j], _s)])
                _winner = np.sign(_a.mean() - _b.mean())
                RANK_FLIPS.append({
                    "signal": _s, "pair": f"{_names[_i]} vs {_names[_j]}",
                    "mean_gap_%": round(100 * float(_a.mean() - _b.mean()), 4),
                    "P(flip) across calibration draws": float(np.mean(np.sign(_a - _b) == -_winner)) if _winner != 0 else 0.5,
                })
    TAX = []
    for _m in _names:
        for _s in SIGNALS:
            _meas = np.array(SPLITS["tpr_nom"][(_m, _s)]) - np.array(SPLITS["tpr_cert"][(_m, _s)])
            _pred = np.array(SPLITS["tax_pred"][(_m, _s)])
            TAX.append({"model": _m, "signal": _s,
                        "tax_measured_%": round(100 * float(np.mean(_meas)), 4),
                        "tax_predicted_%": round(100 * float(np.nanmean(_pred)), 4),
                        "TPR_nom_spread_%(sd)": round(100 * float(np.std(SPLITS["tpr_nom"][(_m, _s)])), 4)})
    {"rank flips (worst 8)": sorted(RANK_FLIPS, key=lambda d: -d["P(flip) across calibration draws"])[:8],
     "tax (first 8)": TAX[:8]}
    return RANK_FLIPS, TAX


@app.cell
def _(
    CFG,
    DONE_MODELS,
    SIGNALS,
    cert_k,
    load_scores,
    local_slope,
    nominal_k,
    np,
    threshold_from,
):
    # ---- 16b. TAX vs CALIBRATION SIZE: the 1/sqrt(n alpha) law -------------------------
    # Subsample the calibration set to n = pool/16 ... pool/2 and measure the tax
    # TPR(nominal) - TPR(certified). Prediction uses Lambda from the full pool:
    #   tax(n) ~ Lambda * (floor(n alpha) - k*(n)) / n.
    TAX_VS_N = []
    _rng = np.random.default_rng(4242)
    for _m in DONE_MODELS:
        _S = load_scores(_m, DONE_MODELS[_m][0])
        _pool = _S["bkg"]
        _full_desc = np.sort(_pool)[::-1]
        for _frac in (1 / 16, 1 / 8, 1 / 4, 1 / 2):
            _n = int(len(_pool) * _frac)
            _kn, _kc = nominal_k(_n, CFG["alpha"]), cert_k(_n, CFG["alpha"], CFG["delta"])
            _meas = {s: [] for s in SIGNALS}
            for _r in range(max(10, CFG["n_splits"] // 4)):
                _bc = np.sort(_rng.choice(_pool, _n, replace=False))[::-1]
                _tn, _tc = threshold_from(_bc, _kn), threshold_from(_bc, _kc)
                for _s in SIGNALS:
                    _meas[_s].append(np.mean(_S[_s] > _tn) - np.mean(_S[_s] > _tc))
            for _s in SIGNALS:
                _N = len(_pool)
                _lo = int(round(max(_kc, 0) / _n * _N))
                _hi = min(max(int(round(_kn / _n * _N)), _lo + 1), _N - 1)
                _lam = local_slope(_full_desc, _S[_s], _lo, _hi)
                TAX_VS_N.append({"model": _m, "signal": _s, "n_cal": _n, "k_nom": _kn, "k_cert": _kc,
                                 "tax_measured_%": 100 * float(np.mean(_meas[_s])),
                                 "tax_predicted_%": (100 * _lam * (_kn - _kc) / _n) if _kc >= 0 else None})
    TAX_VS_N[:8]
    return (TAX_VS_N,)


@app.cell
def _(
    CFG,
    DONE_MODELS,
    SIGNALS,
    cert_k,
    load_scores,
    log_progress,
    np,
    threshold_from,
):
    # ---- 16c. CERTIFIED OR-COMBINATION of detectors ----------------------------------
    # Different detectors win on different signals (e.g. 4-lepton vs tau final states).
    # Run them as one OR-trigger and certify the JOINT rate:
    #   1. reference set R (part of the pool): map each detector's score to its background
    #      level u_m(s) = fraction of R below s (ties beyond R's maximum broken by excess);
    #   2. combined score c(x) = max_m u_m(s_m(x))  (= OR of per-detector cuts at equal level);
    #   3. certify c's threshold on a disjoint calibration set C with the same order statistic;
    #   4. check the realised rate on a disjoint test set T.
    # R, C, T are disjoint and independent of training, so the guarantee is exact.
    _names = list(DONE_MODELS)
    _SC = {m: load_scores(m, DONE_MODELS[m][0]) for m in _names}
    _npool = len(_SC[_names[0]]["bkg"])
    _groups = {"ALL": _names, "SPIKING": [m for m in _names if "SNN" in m]}
    _groups = {g: v for g, v in _groups.items() if len(v) >= 2}
    _rng = np.random.default_rng(31337)
    _reps = max(5, CFG["n_splits"] // 10)
    _rows = {}

    def _level(ref_sorted, s):
        _u = np.searchsorted(ref_sorted, s, side="right") / len(ref_sorted)
        _mx = ref_sorted[-1]
        _excess = np.clip((s - _mx) / (abs(_mx) + 1e-12), 0, None)
        return _u + 1e-6 * np.tanh(_excess)  # strictly increasing beyond the reference max

    for _r in range(_reps):
        _perm = _rng.permutation(_npool)
        _a, _b = int(0.3 * _npool), int(0.65 * _npool)
        _R, _C, _T = _perm[:_a], _perm[_a:_b], _perm[_b:]
        _n = len(_C)
        _kc = cert_k(_n, CFG["alpha"], CFG["delta"])
        _lev = {}
        for _m in _names:
            _ref = np.sort(_SC[_m]["bkg"][_R])
            _lev[_m] = {"C": _level(_ref, _SC[_m]["bkg"][_C]), "T": _level(_ref, _SC[_m]["bkg"][_T]),
                        **{s: _level(_ref, _SC[_m][s]) for s in SIGNALS}}
        _cands = {**{_m: [_m] for _m in _names}, **{f"OR-{g}": v for g, v in _groups.items()}}
        for _cname, _members in _cands.items():
            _cC = np.max([_lev[m]["C"] for m in _members], axis=0)
            _cT = np.max([_lev[m]["T"] for m in _members], axis=0)
            _t = threshold_from(np.sort(_cC)[::-1], _kc)
            _d = _rows.setdefault(_cname, {"test_FPR/alpha": [], **{s: [] for s in SIGNALS}})
            _d["test_FPR/alpha"].append(float(np.mean(_cT > _t)) / CFG["alpha"])
            for _s in SIGNALS:
                _cs = np.max([_lev[m][_s] for m in _members], axis=0)
                _d[_s].append(float(np.mean(_cs > _t)))

    COMBO = []
    for _cname, _d in _rows.items():
        _row = {"detector": _cname, "test_FPR/alpha (mean)": round(float(np.mean(_d["test_FPR/alpha"])), 3)}
        for _s in SIGNALS:
            _v = 100 * np.array(_d[_s])
            _row[f"{_s} cert TPR %"] = f"{_v.mean():.4g} ± {_v.std(ddof=1):.2g}"
        COMBO.append(_row)
    # paired gain of the OR over the best single detector, per signal (same splits)
    COMBO_GAIN = {}
    for _g in [k for k in _rows if k.startswith("OR-")]:
        _members = _groups[_g[3:]]
        for _s in SIGNALS:
            _best = max(_members, key=lambda m: np.mean(_rows[m][_s]))
            _diff = 100 * (np.array(_rows[_g][_s]) - np.array(_rows[_best][_s]))
            COMBO_GAIN[f"{_g} vs best single ({_best}) on {_s}"] = {
                "gain_pp": round(float(_diff.mean()), 4),
                "sd_pp": round(float(_diff.std(ddof=1)), 4),
                "frac_splits_OR_better": round(float(np.mean(_diff > 0)), 3)}
    log_progress(CFG["log_path"], f"combination done over {_reps} splits")
    {"table": COMBO, "paired gain": COMBO_GAIN}
    return COMBO, COMBO_GAIN


@app.cell
def _(
    CFG,
    DONE_MODELS,
    SIGNALS,
    SPLITS,
    SPLIT_META,
    TAX,
    TAX_VS_N,
    betabinom_pmf,
    np,
    os,
):
    # ---- 17. FIGURES (saved as PNG for the paper) -------------------------------------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGS = {}
    _m0 = next(iter(DONE_MODELS))
    # (a) test-exceedance histogram vs exact Beta-Binomial theory
    _fig, _ax = plt.subplots(figsize=(3.5, 2.6), dpi=200)
    for _lab, _key, _k in (("nominal", "exceed_nom", SPLIT_META["k_nominal"]),
                           ("certified", "exceed_cert", SPLIT_META["k_cert"])):
        _c = np.asarray(SPLITS[_key][_m0])
        _grid = np.arange(0, max(_c.max(), 1) + 3)
        _ax.hist(_c, bins=np.arange(-0.5, _grid[-1] + 1), density=True, alpha=0.45, label=f"{_lab} (data)")
        _ax.plot(_grid, betabinom_pmf(_grid, SPLIT_META["m_test"], _k, SPLIT_META["n_cal"]), "-", lw=1.2,
                 label=f"{_lab} (theory)")
    _ax.axvline(CFG["alpha"] * SPLIT_META["m_test"], color="k", ls=":", lw=1)
    _ax.set_xlabel("background events passing on test half")
    _ax.set_ylabel("probability")
    _ax.legend(fontsize=6)
    _fig.tight_layout()
    FIGS["coverage"] = os.path.join(CFG["fig_dir"], "coverage.png")
    _fig.savefig(FIGS["coverage"])
    plt.close(_fig)
    # (b) TPR spread across calibration draws, per model, for each signal
    _fig, _axs = plt.subplots(1, len(SIGNALS), figsize=(7.2, 2.4), dpi=200)
    for _ax, _s in zip(_axs, SIGNALS):
        _data = [100 * np.array(SPLITS["tpr_nom"][(_m, _s)]) for _m in DONE_MODELS]
        _ax.boxplot(_data, showfliers=False)
        _ax.set_xticks(range(1, len(DONE_MODELS) + 1), list(DONE_MODELS), rotation=60, fontsize=5)
        _ax.set_title(_s, fontsize=7)
        _ax.tick_params(labelsize=6)
    _axs[0].set_ylabel("TPR at nominal threshold (%)", fontsize=6)
    _fig.tight_layout()
    FIGS["tpr_spread"] = os.path.join(CFG["fig_dir"], "tpr_spread.png")
    _fig.savefig(FIGS["tpr_spread"])
    plt.close(_fig)
    # (c) certification tax: predicted vs measured
    _fig, _ax = plt.subplots(figsize=(3.2, 2.8), dpi=200)
    _p = np.array([d["tax_predicted_%"] for d in TAX])
    _q = np.array([d["tax_measured_%"] for d in TAX])
    _ax.loglog(np.clip(_p, 1e-5, None), np.clip(_q, 1e-5, None), "o", ms=3)
    _lim = [1e-5, max(1e-3, float(np.nanmax(np.r_[_p, _q])) * 2)]
    _ax.plot(_lim, _lim, "k:", lw=1)
    _ax.set_xlabel("predicted tax (%)")
    _ax.set_ylabel("measured tax (%)")
    _fig.tight_layout()
    FIGS["tax"] = os.path.join(CFG["fig_dir"], "tax.png")
    _fig.savefig(FIGS["tax"])
    plt.close(_fig)
    # (d) tax vs calibration size, measured (markers) and predicted (dashed)
    _fig, _axs = plt.subplots(1, len(SIGNALS), figsize=(7.2, 2.3), dpi=200)
    for _ax, _s in zip(_axs, SIGNALS):
        for _m in DONE_MODELS:
            _rows = [d for d in TAX_VS_N if d["model"] == _m and d["signal"] == _s]
            _n = [d["n_cal"] for d in _rows]
            _l = _ax.plot(_n, [d["tax_measured_%"] for d in _rows], "o-", ms=2.5, lw=0.8, label=_m)
            _ax.plot([d["n_cal"] for d in _rows if d["tax_predicted_%"] is not None],
                     [d["tax_predicted_%"] for d in _rows if d["tax_predicted_%"] is not None],
                     "--", lw=0.8, color=_l[0].get_color())
        _ax.set_xscale("log")
        _ax.set_title(_s, fontsize=7)
        _ax.tick_params(labelsize=5)
        _ax.set_xlabel("calibration events", fontsize=6)
    _axs[0].set_ylabel("certification tax (% TPR)", fontsize=6)
    _axs[0].legend(fontsize=4)
    _fig.tight_layout()
    FIGS["tax_vs_n"] = os.path.join(CFG["fig_dir"], "tax_vs_n.png")
    _fig.savefig(FIGS["tax_vs_n"])
    plt.close(_fig)
    FIGS
    return (FIGS,)


@app.cell
def _(
    CFG,
    CFG_HASH,
    COMBO,
    COMBO_GAIN,
    COVERAGE,
    FIGS,
    MAIN,
    MAIN_TABLE,
    OPS,
    RANK_FLIPS,
    SPLIT_META,
    TAX,
    TAX_VS_N,
    atomic_write,
    hub_push,
    json,
    log_progress,
    mo,
    os,
    rss_gb,
    vram_report,
):
    # ---- 18. SAVE all results as one JSON + report where everything lives ---------------
    RESULTS_PATH = os.path.join(CFG["score_dir"], f"results_{CFG_HASH}.json")
    _blob = {"config": {k: v for k, v in CFG.items()}, "main_rows": MAIN, "main_table": MAIN_TABLE,
             "ops": {f"{k[0]}|s{k[1]}": v for k, v in OPS.items()}, "coverage": COVERAGE,
             "split_meta": SPLIT_META, "rank_flips": RANK_FLIPS, "tax": TAX, "tax_vs_n": TAX_VS_N,
             "combination": COMBO, "combination_gain": COMBO_GAIN,
             "figures": FIGS}

    def _w(p):
        with open(p, "w") as _f:
            json.dump(_blob, _f, indent=1, default=float)

    atomic_write(RESULTS_PATH, _w)
    # One small archive to download: results JSON, figures, progress log (not the raw scores).
    import zipfile

    BUNDLE_PATH = os.path.join(os.path.dirname(CFG["score_dir"]), f"results_bundle_{CFG_HASH}.zip")

    def _zip(p):
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as _z:
            for _f in [RESULTS_PATH, CFG["log_path"], *FIGS.values()]:
                if os.path.exists(_f):
                    _z.write(_f, os.path.basename(_f))

    atomic_write(BUNDLE_PATH, _zip)
    hub_push(RESULTS_PATH, BUNDLE_PATH, *FIGS.values())
    log_progress(CFG["log_path"], f"done; bundle {BUNDLE_PATH}")
    _cols = ["model", "signal", "AUC", "TPR_nominal_%", "TPR_cert_%", "TPR_cert_lower_%", "MAC/event", "AC/event", "firing_%"]
    _tab = "| " + " | ".join(_cols) + " |\n|" + "---|" * len(_cols) + "\n" + "\n".join(
        "| " + " | ".join(str(r[c]) for c in _cols) + " |" for r in MAIN_TABLE)
    mo.md(
        f"## Headline results\n\n{_tab}\n\n"
        f"### Certified OR-combination (rate certified jointly)\n\n"
        + "| " + " | ".join(COMBO[0].keys()) + " |\n|" + "---|" * len(COMBO[0]) + "\n"
        + "\n".join("| " + " | ".join(str(v) for v in r.values()) + " |" for r in COMBO) + "\n\n"
        f"**Download this one file:** `{BUNDLE_PATH}` (results JSON, figures, progress log).  \n"
        f"Full scores stay in `{CFG['score_dir']}`.  \n"
        f"**RAM now:** {rss_gb():.2f} GB · **VRAM:** {vram_report()}  \n"
        "Everything is also mirrored to the Hugging Face bucket under `certified_trigger/`."
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Part B: the price of certification across three domains

    Sections 19 to 25 produce every remaining number in the letter. Each unit
    (one detector and seed, one dataset sweep) is written to disk as soon as it finishes
    and mirrored like everything else, so an interrupted session resumes where it stopped.

    * **19** shared sweep code: certified rank $k^\star$, draws, $\gamma$ fit on calibration data only
    * **20** ADC2021 rate sweep, $\alpha=10^{-4}\dots10^{-6}$, 100 draws per model and seed
    * **21 to 22** LHC Olympics R&D (Zenodo 4536377): dense AE, Gaussian mixture, jet mass
    * **23** radar CA/OS-CFAR in heterogeneous K-distributed clutter, and the classical threshold
    * **24** Gaussian location check of the $\gamma$-only prediction
    * **25** $\gamma$-only prediction vs measured tax, coverage tests, Table I, Table II, Fig. 1, Fig. 2
    """)
    return


@app.cell
def _(CFG, SMOKE, atomic_write, hub_push, json, log_progress, np, os, time):
    # ---- 19. SHARED SWEEP CODE -------------------------------------------------------
    from scipy import stats as _pst

    PAPER_DIR = os.path.join(os.path.dirname(CFG["score_dir"]), "paper")
    os.makedirs(PAPER_DIR, exist_ok=True)
    PAPER_DELTA = 0.05

    def paper_cert_k(n, a, d=PAPER_DELTA):
        """Largest rank k with P(Beta(k+1, n-k) <= a) >= 1-d (the certified rank k*)."""
        _k = int(np.floor(n * a))
        while _k >= 0 and _pst.beta.cdf(a, _k + 1, n - _k) < 1 - d:
            _k -= 1
        return _k

    def paper_top_desc(x, m):
        m = min(m, len(x))
        _i = np.argpartition(x, len(x) - m)[-m:]
        return np.sort(x[_i])[::-1]

    def paper_tpr(sorted_sig, t):
        """Fraction of a sorted signal sample strictly above threshold(s) t."""
        return 1.0 - np.searchsorted(sorted_sig, t, side="right") / len(sorted_sig)

    def paper_sweep(model, seed, L, sigs, alphas, draws, rng_seed, top):
        """Random calibration/test halves of the background and A/B halves of each signal.
        Per draw and rate: test-half counts above the nominal and certified thresholds
        (coverage), gamma fitted on calibration background + signal half A only, and the
        efficiencies on signal half B at both thresholds (measured tax)."""
        _N = len(L["bkg"])
        _n = _N // 2
        _m = _N - _n
        _rng = np.random.default_rng(rng_seed)
        _rows = []
        for _r in range(draws):
            _p = _rng.permutation(_N)
            _cal = paper_top_desc(L["bkg"][_p[:_n]], top)
            _test = paper_top_desc(L["bkg"][_p[_n:]], top)
            _half = {s: _rng.random(len(L[s])) < 0.5 for s in sigs}
            _AB = {s: (np.sort(L[s][_half[s]]), np.sort(L[s][~_half[s]])) for s in sigs}
            for _a in alphas:
                _kn, _kc = int(np.floor(_n * _a)), paper_cert_k(_n, _a)
                _tn = _cal[_kn]
                _tc = _cal[_kc] if _kc >= 0 else np.inf
                _row = {"model": model, "seed": seed, "split": _r, "alpha": _a, "n": _n, "m": _m,
                        "k_nom": _kn, "k_cert": _kc,
                        "exc_nom": int((_test > _tn).sum()), "exc_cert": int((_test > _tc).sum())}
                # fit window: 5% quantile of U_{k*} to 95% quantile of U_{k0}, twelve log-spaced ranks
                _lo = max(_n * _pst.beta.ppf(0.05, max(_kc, 0) + 1, _n - max(_kc, 0)), 1.0)
                _hi = _n * _pst.beta.ppf(0.95, _kn + 1, _n - _kn)
                _ks = np.unique(np.geomspace(_lo, _hi, 12).round().astype(int))
                _ks = _ks[_ks < len(_cal)]
                for _s in sigs:
                    _A, _B = _AB[_s]
                    _ra = paper_tpr(_A, _cal[_ks])
                    _ok = _ra > 0
                    _row[f"gamma_{_s}"] = (float(np.polyfit(np.log(_ks[_ok] / _n), np.log(_ra[_ok]), 1)[0])
                                           if _ok.sum() >= 3 else float("nan"))
                    _row[f"tpr_nom_{_s}"] = float(paper_tpr(_B, _tn))
                    _row[f"tpr_cert_{_s}"] = float(paper_tpr(_B, _tc)) if _kc >= 0 else 0.0
                _rows.append(_row)
        return _rows

    def paper_unit(path, fn, what):
        """Run fn() once; its JSON result is kept on disk (and in the bucket) for resumption."""
        if os.path.exists(path):
            with open(path) as _f:
                return json.load(_f)
        _t0 = time.time()
        _res = fn()

        def _w(p):
            with open(p, "w") as _f:
                json.dump(_res, _f, default=float)

        atomic_write(path, _w)
        hub_push(path)
        log_progress(CFG["log_path"], f"{what} done in {time.time() - _t0:.0f} s")
        return _res

    PAPER_SMOKE = SMOKE
    return PAPER_DIR, PAPER_SMOKE, paper_cert_k, paper_sweep, paper_unit


@app.cell
def _(
    DONE_MODELS,
    PAPER_DIR,
    PAPER_SMOKE,
    SIGNALS,
    load_scores,
    os,
    paper_sweep,
    paper_unit,
):
    # ---- 20. ADC2021 RATE SWEEP ------------------------------------------------------
    # Same draws (seed 4242 + training seed) for coverage and for the gamma-only prediction.
    ADC_ALPHAS = [1e-2, 3e-3, 1e-3] if PAPER_SMOKE else [1e-4, 3e-5, 1e-5, 3e-6, 1e-6]
    _draws = 5 if PAPER_SMOKE else 100
    _dir = os.path.join(PAPER_DIR, "adc_sweep")
    os.makedirs(_dir, exist_ok=True)
    ADC_SWEEP = []
    for _name in DONE_MODELS:
        for _seed in DONE_MODELS[_name]:
            _L = load_scores(_name, _seed)
            ADC_SWEEP += paper_unit(
                os.path.join(_dir, f"{_name}_s{_seed}.json"),
                lambda L=_L, nm=_name, sd=_seed: paper_sweep(nm, sd, L, SIGNALS, ADC_ALPHAS, _draws, 4242 + sd, 3000),
                f"ADC2021 sweep {_name} seed {_seed}")
            del _L
    {"ADC2021 sweep rows": len(ADC_SWEEP)}
    return (ADC_SWEEP,)


@app.cell
def _(CFG, PAPER_DIR, PAPER_SMOKE, log_progress, np, os, time):
    # ---- 21. LHC OLYMPICS R&D: download (md5-checked) and jet features ----------------
    import hashlib as _hl
    import importlib.util as _ilu21
    import subprocess as _sp21
    import sys as _sys21

    for _mod, _pkg in (("pandas", "pandas"), ("tables", "tables")):
        if _ilu21.find_spec(_mod) is None:
            _sp21.check_call([_sys21.executable, "-m", "pip", "install", "-q", _pkg])
    import pandas as _pd
    import requests as _rq

    _LHCO_FILES = {
        "events_anomalydetection_v2.features.h5": "271cf5e71fc756b2a8d2b32730689bdb",
        "events_anomalydetection_Z_XY_qqq.features.h5": "1e729f7dff225451182c28afaa4bb411",
    }
    _ddir = os.path.join(os.path.dirname(CFG["data_dir"]), "lhco_data")
    os.makedirs(_ddir, exist_ok=True)

    def _md5(p):
        _h = _hl.md5()
        with open(p, "rb") as _f:
            for _b in iter(lambda: _f.read(1 << 22), b""):
                _h.update(_b)
        return _h.hexdigest()

    def _fetch(name, md5):
        _p = os.path.join(_ddir, name)
        if os.path.exists(_p) and _md5(_p) == md5:
            return _p
        _url = f"https://zenodo.org/records/4536377/files/{name}?download=1"
        for _attempt in range(6):
            _tmp = _p + ".part"
            if os.path.exists(_tmp):
                os.remove(_tmp)
            _ok = False
            _err = ""
            try:
                _resp = _rq.get(_url, stream=True, timeout=60, headers={"Accept-Encoding": "identity"})
                if _resp.status_code == 200:
                    with open(_tmp, "wb") as _f:
                        for _b in _resp.raw.stream(1 << 20, decode_content=False):
                            _f.write(_b)
                    _ok = _md5(_tmp) == md5
                    _err = "md5 mismatch"
                else:
                    _err = f"HTTP {_resp.status_code}"
            except Exception as _e:  # dropped connection: start the file again
                _err = f"{type(_e).__name__}: {_e}"
            if _ok:
                os.replace(_tmp, _p)
                log_progress(CFG["log_path"], f"downloaded {name}")
                return _p
            log_progress(CFG["log_path"], f"download {name} attempt {_attempt + 1} failed ({_err}); retrying")
            time.sleep(10 * (_attempt + 1))
        raise RuntimeError(f"could not download {name} from Zenodo")

    def _read_df(p):
        """The files are pandas HDF5 tables with Blosc compression, which needs pytables."""
        return _pd.read_hdf(p)

    def lhco_feats(df):
        """Ten features: log mjj, log pT (heavy, light), log1p m (heavy, light),
        tau21 and tau32 (heavy, light), |delta eta|."""
        _j = []
        for _s in ("j1", "j2"):
            _px, _py, _pz, _mm = (np.asarray(df[f"{v}{_s}"], np.float64) for v in ("px", "py", "pz", "m"))
            _pt = np.hypot(_px, _py)
            _E = np.sqrt(_px ** 2 + _py ** 2 + _pz ** 2 + _mm ** 2)
            _t1, _t2, _t3 = (np.asarray(df[f"tau{i}{_s}"], np.float64) for i in (1, 2, 3))
            _j.append(dict(px=_px, py=_py, pz=_pz, E=_E, m=_mm, pt=_pt,
                           eta=np.arcsinh(_pz / np.maximum(_pt, 1e-9)),
                           t21=_t2 / np.maximum(_t1, 1e-9), t32=_t3 / np.maximum(_t2, 1e-9)))
        _heavy = _j[0]["m"] >= _j[1]["m"]
        _H = {k: np.where(_heavy, _j[0][k], _j[1][k]) for k in _j[0]}
        _Lj = {k: np.where(_heavy, _j[1][k], _j[0][k]) for k in _j[0]}
        _mjj = np.sqrt(np.maximum((_H["E"] + _Lj["E"]) ** 2 - (_H["px"] + _Lj["px"]) ** 2
                                  - (_H["py"] + _Lj["py"]) ** 2 - (_H["pz"] + _Lj["pz"]) ** 2, 0))
        _X = np.stack([np.log(_mjj), np.log(_H["pt"]), np.log(_Lj["pt"]), np.log1p(_H["m"]), np.log1p(_Lj["m"]),
                       _H["t21"], _Lj["t21"], _H["t32"], _Lj["t32"], np.abs(_H["eta"] - _Lj["eta"])], 1)
        return np.nan_to_num(_X).astype(np.float32)

    _paths = {k: _fetch(k, v) for k, v in _LHCO_FILES.items()}
    _d = _read_df(_paths["events_anomalydetection_v2.features.h5"])
    _X = lhco_feats(_d)
    _y = np.asarray(_d["label"])
    LHCO_BKG = _X[_y == 0]
    LHCO_SIG = {"Wqq": _X[_y == 1], "Zqqq": lhco_feats(_read_df(_paths["events_anomalydetection_Z_XY_qqq.features.h5"]))}
    if PAPER_SMOKE:  # small, same code path
        LHCO_BKG = LHCO_BKG[:60_000]
        LHCO_SIG = {k: v[:10_000] for k, v in LHCO_SIG.items()}
    LHCO_DIR = os.path.join(PAPER_DIR, "lhco")
    os.makedirs(LHCO_DIR, exist_ok=True)
    {"LHCO background": LHCO_BKG.shape, **{k: v.shape for k, v in LHCO_SIG.items()}}
    return LHCO_BKG, LHCO_DIR, LHCO_SIG


@app.cell
def _(
    CFG,
    DEVICE,
    LHCO_BKG,
    LHCO_DIR,
    LHCO_SIG,
    PAPER_SMOKE,
    atomic_write,
    gpu_free,
    hub_push,
    log_progress,
    nn,
    np,
    os,
    paper_sweep,
    paper_unit,
    torch,
):
    # ---- 22. LHCO DETECTORS (AE, GMM: five seeds; heavier-jet mass) + SWEEP ------------
    import importlib.util as _ilu
    import subprocess as _sp
    import sys as _sys

    if _ilu.find_spec("sklearn") is None:
        _sp.check_call([_sys.executable, "-m", "pip", "install", "-q", "scikit-learn"])
    import sklearn.mixture as _skm

    _ntr = 20_000 if PAPER_SMOKE else 300_000
    _seeds = [0, 1] if PAPER_SMOKE else [0, 1, 2, 3, 4]
    _epochs = 2 if PAPER_SMOKE else 30
    _p = np.random.default_rng(0).permutation(len(LHCO_BKG))
    _TR, _POOL = LHCO_BKG[_p[:_ntr]], LHCO_BKG[_p[_ntr:]]
    _mu, _sd = _TR.mean(0), _TR.std(0) + 1e-6

    def _z(a):
        return ((a - _mu) / _sd).astype(np.float32)

    class _AE(nn.Module):
        def __init__(self, d=10):
            super().__init__()
            self.e = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
            self.d = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, d))

        def forward(self, x):
            return self.d(self.e(x))

    @torch.inference_mode()
    def _ae_score(model, a):
        _out = []
        for _t in torch.from_numpy(_z(a)).split(65536):
            _t = _t.to(DEVICE)
            _out.append(((model(_t) - _t) ** 2).sum(1).double().cpu().numpy())
        return np.concatenate(_out)

    def _spath(model, seed, ds):
        return os.path.join(LHCO_DIR, f"{model}_s{seed}_{ds}.npy")

    def _save(model, seed, ds, v):
        _q = _spath(model, seed, ds)
        atomic_write(_q, lambda p, v=v: np.save(p, np.asarray(v, np.float64)))
        hub_push(_q)

    _sets = {"bkg": _POOL, **LHCO_SIG}
    for _seed in _seeds:
        if not all(os.path.exists(_spath("AE", _seed, k)) for k in _sets):
            torch.manual_seed(_seed)
            _m = _AE().to(DEVICE)
            _opt = torch.optim.Adam(_m.parameters(), 1e-3)
            _xt = torch.from_numpy(_z(_TR)).to(DEVICE)
            for _ep in range(_epochs):
                for _idx in torch.randperm(len(_xt), device=DEVICE).split(1024):
                    _b = _xt[_idx]
                    _loss = ((_m(_b) - _b) ** 2).sum(1).mean()
                    _opt.zero_grad()
                    _loss.backward()
                    _opt.step()
            _m.eval()
            for _k, _v in _sets.items():
                _save("AE", _seed, _k, _ae_score(_m, _v))
            del _m, _opt, _xt
            gpu_free()
            log_progress(CFG["log_path"], f"LHCO AE seed {_seed} trained and scored")
        if not all(os.path.exists(_spath("GMM", _seed, k)) for k in _sets):
            _g = _skm.GaussianMixture(16, covariance_type="full", random_state=_seed, max_iter=300).fit(_z(_TR))
            for _k, _v in _sets.items():
                _save("GMM", _seed, _k, -_g.score_samples(_z(_v)))
            log_progress(CFG["log_path"], f"LHCO GMM seed {_seed} fitted and scored")
        for _k, _v in _sets.items():  # untrained physics score: heavier-jet mass (feature 3)
            if not os.path.exists(_spath("mJ", _seed, _k)):
                _save("mJ", _seed, _k, _v[:, 3])

    LHCO_ALPHAS = [3e-2, 1e-2, 3e-3] if PAPER_SMOKE else [1e-3, 3e-4, 1e-4, 3e-5]
    _draws = 5 if PAPER_SMOKE else 200
    LHCO_SWEEP = []
    for _M in ["AE", "GMM", "mJ"]:
        for _seed in _seeds:
            _L = {k: np.load(_spath(_M, _seed, k)) for k in _sets}
            for _i, _k in enumerate(_sets):  # break float32 ties with a tiny independent jitter
                _L[_k] = _L[_k] + 1e-9 * (np.abs(_L[_k]).max() + 1) * np.random.default_rng(99 + 10 * _seed + _i).random(len(_L[_k]))
            LHCO_SWEEP += paper_unit(
                os.path.join(LHCO_DIR, f"sweep_{_M}_s{_seed}.json"),
                lambda L=_L, M=_M, sd=_seed: paper_sweep(M, sd, L, list(LHCO_SIG), LHCO_ALPHAS, _draws, 777 + sd, 1000),
                f"LHCO sweep {_M} seed {_seed}")
    {"LHCO sweep rows": len(LHCO_SWEEP)}
    return (LHCO_SWEEP,)


@app.cell
def _(
    CFG,
    PAPER_DIR,
    PAPER_SMOKE,
    atomic_write,
    log_progress,
    np,
    os,
    paper_sweep,
    paper_unit,
):
    # ---- 23. RADAR CFAR IN HETEROGENEOUS K-DISTRIBUTED CLUTTER -------------------------
    # Clutter intensity z = tau * x, x ~ Exp(1), texture tau ~ Gamma(nu, 1/nu) drawn
    # independently for the cell under test and each of the 16 reference cells (nu = inf:
    # exponential clutter). Swerling-I target of power P_s: z_cut = (tau_cut + P_s) * Exp(1).
    # Detectors: CA ratio z_cut / mean(ref) and OS ratio z_cut / ref_(12).
    _NREF, _KOS, _CH = 16, 12, 1_000_000
    _NPOOL = 400_000 if PAPER_SMOKE else 12_000_000
    _NSIG = 20_000 if PAPER_SMOKE else 200_000
    RADAR_DIR = os.path.join(PAPER_DIR, "radar")
    os.makedirs(RADAR_DIR, exist_ok=True)

    def _stats(rng, n, nu, ps):
        _ca = np.empty(n)
        _os = np.empty(n)
        for _i in range(0, n, _CH):
            _m = min(_CH, n - _i)
            _tau = rng.gamma(nu, 1.0 / nu, (_m, _NREF + 1)) if np.isfinite(nu) else np.ones((_m, _NREF + 1))
            _ref = rng.exponential(1.0, (_m, _NREF)) * _tau[:, 1:]
            _cut = rng.exponential(1.0, _m) * (_tau[:, 0] + ps)
            _ca[_i:_i + _m] = _cut / _ref.mean(1)
            _os[_i:_i + _m] = _cut / np.partition(_ref, _KOS - 1, axis=1)[:, _KOS - 1]
        return _ca, _os

    def _rp(det, tag, ds):
        return os.path.join(RADAR_DIR, f"{det}_nu{tag}_{ds}.npy")

    for _nu in [0.5, 2.0, np.inf]:
        _tag = "inf" if not np.isfinite(_nu) else f"{_nu:g}"
        if all(os.path.exists(_rp(d, _tag, k)) for d in ("CA", "OS") for k in ("bkg", "snr10", "snr15")):
            continue
        _rng = np.random.default_rng(int(1000 * (_nu if np.isfinite(_nu) else 99)))
        _out = {"bkg": _stats(_rng, _NPOOL, _nu, 0.0)}
        for _snr in (10, 15):
            _out[f"snr{_snr}"] = _stats(_rng, _NSIG, _nu, 10 ** (_snr / 10))
        for _k, (_ca, _os) in _out.items():
            for _det, _v in (("CA", _ca), ("OS", _os)):
                atomic_write(_rp(_det, _tag, _k), lambda p, v=_v: np.save(p, v))
        log_progress(CFG["log_path"], f"radar clutter nu={_tag} generated")

    RADAR_ALPHAS = [1e-3, 3e-4, 1e-4] if PAPER_SMOKE else [1e-4, 3e-5, 1e-5, 3e-6, 1e-6]
    _draws = 5 if PAPER_SMOKE else 150
    RADAR_SWEEP = []
    for _det in ("CA", "OS"):
        for _tag in ("0.5", "2", "inf"):
            _L = {k: np.load(_rp(_det, _tag, k)) for k in ("bkg", "snr10", "snr15")}
            RADAR_SWEEP += paper_unit(
                os.path.join(RADAR_DIR, f"sweep_{_det}_nu{_tag}.json"),
                lambda L=_L, M=f"{_det}-nu{_tag}": paper_sweep(M, 0, L, ["snr10", "snr15"], RADAR_ALPHAS, _draws, 555, 1500),
                f"radar sweep {_det} nu={_tag}")

    # Classical CA-CFAR threshold designed for exponential clutter, T = N (a^(-1/N) - 1):
    # realized false-alarm rate on the full clutter pool, as a multiple of the design rate.
    def _classical():
        _c = {}
        for _tag in ("0.5", "2", "inf"):
            _b = np.load(_rp("CA", _tag, "bkg"))
            for _a in RADAR_ALPHAS:
                _T = _NREF * (_a ** (-1 / _NREF) - 1)
                _c[f"{_tag}|{_a}"] = float((_b > _T).mean() / _a)
        return _c

    RADAR_CLASSICAL = paper_unit(os.path.join(RADAR_DIR, "classical.json"), _classical, "radar classical threshold")
    {"radar sweep rows": len(RADAR_SWEEP), "classical CA-CFAR rate / design rate": RADAR_CLASSICAL}
    return RADAR_CLASSICAL, RADAR_SWEEP


@app.cell
def _(PAPER_DIR, np, os, paper_cert_k, paper_unit):
    # ---- 24. GAUSSIAN LOCATION CHECK (Supplementary Sec. S3) ---------------------------
    # Background N(0,1), signal N(mu,1): the elasticity varies continuously. Exact tax by
    # quadrature over the Beta laws of U_k0 and U_k*, against the gamma-only prediction (8)
    # with gamma the elasticity at u = alpha, and the large-sample form (7).
    from scipy import integrate as _int, special as _spc, stats as _gst

    _Z = _gst.norm.ppf(0.95)

    def _gauss():
        _out = []
        for _a in [1e-4, 1e-5, 1e-6]:
            for _na in [10, 20, 50, 100, 300, 1000, 3000, 10000]:
                _n = int(round(_na / _a))
                _k0, _ks = int(np.floor(_n * _a)), paper_cert_k(_n, _a)
                if _ks < 0:
                    continue
                for _mu in [3.0, 4.0, 5.0]:
                    def _R(u, mu=_mu):
                        return _gst.norm.sf(_gst.norm.isf(u) - mu)

                    def _ER(k):
                        _d = _gst.beta(k + 1, _n - k)
                        return _int.quad(lambda u: _R(u) * _d.pdf(u), _d.ppf(1e-10), _d.ppf(1 - 1e-10),
                                         limit=200, epsabs=0, epsrel=1e-9)[0]

                    # elasticity d ln R / d ln u of the exact ROC curve at u = alpha
                    _eps = 1e-3
                    _g = float((np.log(_R(_a * (1 + _eps))) - np.log(_R(_a * (1 - _eps))))
                               / (np.log(1 + _eps) - np.log(1 - _eps)))
                    _exact = 1 - _ER(_ks) / _ER(_k0)
                    _pred = 1 - np.exp(_spc.gammaln(_ks + 1 + _g) - _spc.gammaln(_ks + 1)
                                       - _spc.gammaln(_k0 + 1 + _g) + _spc.gammaln(_k0 + 1))
                    _out.append({"alpha": _a, "na": _na, "mu": _mu, "gamma": _g, "exact": float(_exact),
                                 "pred": float(_pred), "first": float(_g * _Z / np.sqrt(_n * _a))})
        return _out

    GAUSS = paper_unit(os.path.join(PAPER_DIR, "gauss_check.json"), _gauss, "Gaussian location check")
    _big = [g for g in GAUSS if g["na"] >= 50]
    GAUSS_SUMMARY = {
        "gamma-only max abs log error (n alpha >= 50)": max(abs(np.log(g["pred"] / g["exact"])) for g in _big),
        "first-order max abs log error (n alpha >= 50)": max(abs(np.log(g["first"] / g["exact"])) for g in _big),
    }
    GAUSS_SUMMARY
    return


@app.cell
def _(
    ADC_SWEEP,
    CFG,
    LHCO_SWEEP,
    MAIN,
    OPS,
    PAPER_DIR,
    PAPER_SMOKE,
    RADAR_CLASSICAL,
    RADAR_SWEEP,
    atomic_write,
    hub_push,
    json,
    log_progress,
    mo,
    np,
    os,
    paper_cert_k,
):
    # ---- 25. GAMMA-ONLY PREDICTION, COVERAGE TESTS, TABLES I-II, FIGURES 1-2 -----------
    import matplotlib as _mpl

    _mpl.use("Agg")
    import matplotlib.pyplot as _plt
    from scipy import special as _sps, stats as _sts

    _Z = _sts.norm.ppf(0.95)

    def _exact(k0, ks, g):
        return 1 - np.exp(_sps.gammaln(ks + 1 + g) - _sps.gammaln(ks + 1) - _sps.gammaln(k0 + 1 + g) + _sps.gammaln(k0 + 1))

    def _cells(rows, sigs, label):
        _out = []
        if not rows:
            return _out
        for _a in sorted({r["alpha"] for r in rows}, reverse=True):
            for _M in sorted({r["model"] for r in rows}):
                _rs = [r for r in rows if r["alpha"] == _a and r["model"] == _M]
                _n = _rs[0]["n"]
                _k0, _ks = int(np.floor(_n * _a)), _rs[0]["k_cert"]
                for _s in sigs:
                    _tn = np.array([r[f"tpr_nom_{_s}"] for r in _rs])
                    _tc = np.array([r[f"tpr_cert_{_s}"] for r in _rs])
                    _g = np.array([r[f"gamma_{_s}"] for r in _rs])
                    _g = _g[np.isfinite(_g)]
                    if _tn.mean() <= 0 or len(_g) == 0 or _ks < 0:
                        continue
                    _gm = float(np.median(_g))
                    _out.append(dict(data=label, model=_M, sig=_s, alpha=_a, na=_n * _a, k0=_k0, ks=_ks,
                                     meas=float(1 - _tc.mean() / _tn.mean()),
                                     se=float(np.std(_tn - _tc, ddof=1) / np.sqrt(len(_tn)) / _tn.mean()) if len(_tn) > 1 else 0.0,
                                     gamma=_gm, pred=float(_exact(_k0, _ks, _gm)), pred_first=float(_gm * _Z / np.sqrt(_n * _a)),
                                     bound=float((_k0 - _ks) / (_k0 + 1))))
        return _out

    _SIGS = {"ADC2021": ["LQ", "A4l", "hpm", "h0"], "LHCO": ["Wqq", "Zqqq"], "Radar": ["snr10", "snr15"]}
    _SRC = {"ADC2021": ADC_SWEEP, "LHCO": LHCO_SWEEP, "Radar": RADAR_SWEEP}
    GAMMA_CELLS = sum((_cells(_SRC[d], _SIGS[d], d) for d in _SRC), [])
    _pos = [c for c in GAMMA_CELLS if c["meas"] > 0]
    _e = np.array([np.log(c["meas"] / c["pred"]) for c in _pos])
    _e1 = np.array([np.log(c["meas"] / c["pred_first"]) for c in _pos])
    _big = np.array([abs(np.log(c["meas"] / c["pred"])) for c in _pos if c["na"] >= 30])
    _conc = [c for c in GAMMA_CELLS if c["gamma"] <= 1]

    # coverage: certified-threshold exceedance fraction vs the exact Beta-Binomial value,
    # exact two-sided binomial test per detector and rate
    _pv = []
    for _d, _rows in _SRC.items():
        for _a in sorted({r["alpha"] for r in _rows}):
            _rs = [r for r in _rows if r["alpha"] == _a]
            _n, _m, _k = _rs[0]["n"], _rs[0]["m"], _rs[0]["k_cert"]
            _th = 1 - _sts.betabinom(_m, _k + 1, _n - _k).cdf(np.floor(_a * _m))
            for _M in sorted({r["model"] for r in _rs}):
                _x = np.array([r["exc_cert"] for r in _rs if r["model"] == _M])
                _pv.append(_sts.binomtest(int((_x / _m > _a).sum()), len(_x), _th).pvalue)
    PAPER_NUMBERS = {
        "cells": len(GAMMA_CELLS),
        "gamma-only median ratio measured/predicted": float(np.exp(np.median(_e))),
        "gamma-only mean abs log error": float(np.mean(np.abs(_e))),
        "gamma-only mean abs log error, n*alpha>=30": float(np.mean(_big)) if len(_big) else None,
        "cells with n*alpha>=30": int(len(_big)),
        "first-order mean abs log error": float(np.mean(np.abs(_e1))),
        "cells gamma<=1": len(_conc),
        "cells gamma<=1 above concave bound by >2 s.e.": sum(c["meas"] > c["bound"] + 2 * c["se"] for c in _conc),
        "coverage tests": len(_pv),
        "coverage smallest p": float(min(_pv)),
        "coverage Bonferroni level": 0.05 / len(_pv),
        "radar classical CA-CFAR rate / design rate (max)": max(RADAR_CLASSICAL.values()),
    }
    with open(os.path.join(PAPER_DIR, "gamma_eval.json"), "w") as _f:
        json.dump(GAMMA_CELLS, _f, default=float)

    # ---- Fig. 2: measured vs predicted tax
    _plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})
    _cm = _plt.get_cmap("viridis")

    def _lna(x):
        return min(max((np.log10(x) - 0.7) / (3.0 - 0.7), 0), 1)

    _fig, _ax = _plt.subplots(figsize=(3.4, 1.65))
    _mk = {"ADC2021": ("o", 3.0), "LHCO": ("s", 3.6), "Radar": ("^", 3.6)}
    for _c in _pos:
        _col = _cm(_lna(_c["na"]))
        _sym, _ms = _mk[_c["data"]]
        _ax.loglog(_c["pred"], _c["meas"], _sym, ms=_ms, mfc=_col if _sym == "o" else "none", mec=_col, mew=0.8)
    _lo, _hi = 0.008, 1.2
    _ax.plot([_lo, _hi], [_lo, _hi], "k--", lw=0.6)
    for _lab, (_sym, _ms) in zip(["ADC2021", "LHC Olympics", "radar CFAR"], _mk.values()):
        _ax.plot([], [], _sym, ms=_ms, mfc="0.4" if _sym == "o" else "none", mec="0.4", label=_lab)
    _ax.legend(fontsize=6, loc="upper left", frameon=False)
    _sm = _plt.cm.ScalarMappable(cmap=_cm, norm=_mpl.colors.LogNorm(10 ** 0.7, 10 ** 3.0))
    _cb = _fig.colorbar(_sm, ax=_ax, pad=0.02)
    _cb.set_label(r"$n\alpha$", fontsize=7)
    _ax.set_xlim(_lo, _hi)
    _ax.set_ylim(_lo, _hi)
    _ax.set_xlabel(r"predicted relative tax from $\hat\gamma$ alone, eq. (8)")
    _ax.set_ylabel("measured relative tax")
    _fig.tight_layout()
    _fig.savefig(os.path.join(PAPER_DIR, "fig_law.pdf"))
    _fig.savefig(os.path.join(PAPER_DIR, "fig_law.png"), dpi=200)
    _plt.close(_fig)

    # ---- Fig. 1: exact tax vs n*alpha, and calibration events needed
    def _rho(n, a, g):
        _k0, _ks = int(np.floor(n * a)), paper_cert_k(n, a)
        return np.nan if _ks < 0 else _exact(_k0, _ks, g)

    def _need(a, g, eps):
        _l, _h = 10.0 / a, 1e6 / a
        if _rho(int(_h), a, g) > eps:
            return np.nan
        for _ in range(45):
            _mid = np.sqrt(_l * _h)
            _l, _h = (_l, _mid) if _rho(int(_mid), a, g) <= eps else (_mid, _h)
        return _h

    _plt.rcParams.update({"font.size": 7.5})
    _fig, (_A, _B) = _plt.subplots(2, 1, figsize=(3.45, 3.0))
    _a = 1e-5
    _nas = np.unique(np.round(np.geomspace(3, 3000, 200 if PAPER_SMOKE else 400)))
    _cols = {0.5: "#1b9e77", 1.0: "#d95f02", 1.5: "#7570b3"}
    for _g, _c in _cols.items():
        _A.loglog(_nas, [_rho(int(x / _a), _a, _g) for x in _nas], color=_c, lw=0.9,
                  label=rf"exact, $\gamma={_g:g}$" + (" (concave bound)" if _g == 1 else ""))
        _A.loglog(_nas, _g * _Z / np.sqrt(_nas), color=_c, lw=0.7, ls=":")
    _A.plot([], [], color="0.3", ls=":", lw=0.7, label=r"first order $\gamma z_{1-\delta}/\sqrt{n\alpha}$")
    _A.set_xlabel(r"expected background events above threshold, $n\alpha$")
    _A.set_ylabel(r"relative tax $\rho$")
    _A.set_xlim(3, 3000)
    _A.set_ylim(0.004, 1.3)
    _A.legend(fontsize=5.4, frameon=False, loc="lower left", ncol=2, columnspacing=0.8, handlelength=1.6)
    _A.text(0.97, 0.95, "(a)", transform=_A.transAxes, ha="right", va="top")
    _alphas = np.geomspace(1e-7, 1e-3, 9 if PAPER_SMOKE else 25)
    for _eps, _ls in [(0.05, "-"), (0.1, "--"), (0.2, ":")]:
        for _g, _c in [(1.0, "#d95f02"), (0.5, "#1b9e77")]:
            _B.loglog(_alphas, [_need(x, _g, _eps) for x in _alphas], color=_c, ls=_ls, lw=1.3 if _g == 1 else 0.8)
        _B.plot([], [], color="k", ls=_ls, lw=0.9, label=rf"$\rho\leq {int(_eps * 100)}\%$")
    _B.plot([], [], color="#d95f02", lw=2, label=r"concave bound ($\gamma=1$)")
    _B.plot([], [], color="#1b9e77", lw=2, label=r"$\gamma=0.5$")
    _B.axhline(5.876e6, color="0.4", lw=0.6)
    _B.text(9.5e-4, 6.8e6, "ADC2021 $n$", fontsize=5.4, color="0.3", ha="right", va="bottom")
    _B.axhline(4e7, color="0.4", lw=0.6, ls="-.")
    _B.text(9.5e-4, 4.6e7, "1 s at 40 MHz", fontsize=5.4, color="0.3", ha="right", va="bottom")
    _B.axvline(1e-5, color="0.7", lw=0.5)
    _B.set_xlabel(r"target false-alarm rate $\alpha$")
    _B.set_ylabel(r"calibration events $n$ needed")
    _B.legend(fontsize=5.4, frameon=False, loc="lower left", ncol=2, columnspacing=0.8, handlelength=1.6)
    _B.text(0.97, 0.92, "(b)", transform=_B.transAxes, ha="right")
    _B.set_ylim(3e1, 3e10)
    _fig.tight_layout(h_pad=0.6)
    _fig.savefig(os.path.join(PAPER_DIR, "fig_n.pdf"))
    _fig.savefig(os.path.join(PAPER_DIR, "fig_n.png"), dpi=200)
    _plt.close(_fig)
    PAPER_NUMBERS["events for 5% tax at 1e-5, concave"] = float(_need(1e-5, 1.0, 0.05))
    PAPER_NUMBERS["events for 5% tax at 1e-5, gamma=0.5"] = float(_need(1e-5, 0.5, 0.05))

    # ---- Table I (ADC2021 detectors) and Table II (coverage and price), LaTeX
    _NAMES = [("AE", r"DNN AE \cite{govorkova2022nmi}"), ("VAE", r"VAE ($\sum\mu^2$) \cite{gandrakota2024}"),
              ("SNN-Dillon", r"LIF spiking AE \cite{dillon2025}"), ("QSNN-raw", "Integer spiking AE"),
              ("QSNN-sym", "Integer spiking AE, sym.")]
    _MULT = {"AE": "4{,}768", "VAE": "2{,}464", "SNN-Dillon": "931", "QSNN-raw": "1{,}824", "QSNN-sym": "1{,}952"}
    _t1 = []
    _a1 = min(sorted({r["alpha"] for r in ADC_SWEEP}), key=lambda x: abs(np.log(x / 1e-5)))
    for _M, _lab in _NAMES:
        _rs = [r for r in MAIN if r["model"] == _M]
        if not _rs:
            continue
        _c = []
        for _s, _scale, _dd in [("A4l", 1, 2), ("LQ", 1e3, 1), ("h0", 1e3, 1), ("hpm", 1e3, 1)]:
            _x = np.array([r["TPR_cert_%"] for r in _rs if r["signal"] == _s]) * _scale
            _c.append(f"{_x.mean():.{_dd}f}$\\pm${(_x.std(ddof=1) if len(_x) > 1 else 0):.{_dd}f}")
        _gc = [q for q in GAMMA_CELLS if q["data"] == "ADC2021" and q["model"] == _M and q["sig"] == "A4l" and q["alpha"] == _a1]
        _gam = f"{_gc[0]['gamma']:.2f} & {100 * _gc[0]['meas']:.0f}" if _gc else "-- & --"
        _ops = [OPS[k] for k in OPS if k[0] == _M and OPS[k] is not None]
        _ac = np.mean([o["AC"] for o in _ops]) if _ops else 0.0
        _t1.append(f"{_lab} & " + " & ".join(_c) + f" & {_gam} & {_MULT[_M]} & " + f"{_ac:,.0f}".replace(",", "{,}") + r" \\")

    def _al(a):
        _mant, _ex = f"{a:.0e}".split("e")
        return f"$10^{{{int(_ex)}}}$" if _mant == "1" else f"${_mant}{{\\times}}10^{{{int(_ex)}}}$"

    _t2 = []
    for _d, _rows in _SRC.items():
        _als = sorted({r["alpha"] for r in _rows}, reverse=True)
        _sel = [_als[0], _als[len(_als) // 2], _als[-1]] if len(_als) >= 3 else _als
        for _a in _sel:
            _rs = [r for r in _rows if r["alpha"] == _a]
            _n, _m, _k, _k0 = _rs[0]["n"], _rs[0]["m"], _rs[0]["k_cert"], _rs[0]["k_nom"]
            _models = sorted({r["model"] for r in _rs})
            _th = 1 - _sts.betabinom(_m, _k + 1, _n - _k).cdf(np.floor(_a * _m))
            _fn = [np.mean([r["exc_nom"] / _m > _a for r in _rs if r["model"] == M]) for M in _models]
            _fc = [np.mean([r["exc_cert"] / _m > _a for r in _rs if r["model"] == M]) for M in _models]
            _c = [x for x in GAMMA_CELLS if x["data"] == _d and x["alpha"] == _a and x["meas"] > 0]
            if not _c:
                continue
            _ee = np.array([np.log(x["meas"] / x["pred"]) for x in _c])
            _ee1 = np.array([np.log(x["meas"] / x["pred_first"]) for x in _c])
            _nb = sum(x["gamma"] <= 1 for x in _c)
            _nv = sum(x["gamma"] <= 1 and x["meas"] > x["bound"] + 2 * x["se"] for x in _c)
            _t2.append(f"{_d} & {_al(_a)} & {_k0} & {_k} & {min(_fn):.2f}--{max(_fn):.2f} & {min(_fc):.3f}--{max(_fc):.3f} & "
                       f"{_th:.3f} & {len(_c)} & {100 * min(x['meas'] for x in _c):.0f}--{100 * max(x['meas'] for x in _c):.0f} & "
                       f"{100 * _c[0]['bound']:.1f} & {np.exp(np.median(_ee)):.2f} & {100 * np.mean(np.abs(_ee)):.1f} & "
                       f"{100 * np.mean(np.abs(_ee1)):.1f} & {_nv}/{_nb} \\\\")
        _t2.append(r"\midrule")
    _t2 = _t2[:-1]
    TABLES_TEX = (r"\begin{tabular}{lrrrrrrrr}" "\n" r"\toprule" "\n"
                  r"Detector & A$\to4\ell$ & LQ & $h^0$ & $h^\pm$ & $\gamma$ & $\rho$ & Mult. & Add. \\" "\n" r"\midrule" "\n"
                  + "\n".join(_t1) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n\n"
                  r"\begin{tabular}{llrrcccrcrcrrc}" "\n" r"\toprule" "\n"
                  r"Data & $\alpha$ & $k_0$ & $k^\star$ & nominal & certified & theory & cells & $\rho$ (\%) & bound & ratio & err.\ (8) & err.\ (7) & viol. \\"
                  "\n" r"\midrule" "\n" + "\n".join(_t2) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    _tp = os.path.join(PAPER_DIR, "tables.tex")
    atomic_write(_tp, lambda p: open(p, "w").write(TABLES_TEX))
    _np_ = os.path.join(PAPER_DIR, "paper_numbers.json")
    atomic_write(_np_, lambda p: json.dump(PAPER_NUMBERS, open(p, "w"), indent=1, default=float))
    hub_push(_tp, _np_, os.path.join(PAPER_DIR, "gamma_eval.json"),
             *[os.path.join(PAPER_DIR, f) for f in ("fig_law.pdf", "fig_law.png", "fig_n.pdf", "fig_n.png")])
    log_progress(CFG["log_path"], f"paper numbers: {PAPER_NUMBERS}")
    mo.md("## Paper numbers\n\n" + "\n".join(f"* **{k}:** {v:.4g}" if isinstance(v, float) else f"* **{k}:** {v}"
                                             for k, v in PAPER_NUMBERS.items())
          + f"\n\nTables (LaTeX) and figures are in `{PAPER_DIR}`.")
    return


if __name__ == "__main__":
    app.run()
