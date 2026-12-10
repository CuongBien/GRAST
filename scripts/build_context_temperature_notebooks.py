"""Generate two checksum-pinned notebook frontends for the same portable inference worker."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, source, tag):
    return {
        "id": tag,
        "cell_type": kind,
        "metadata": {"tags": [tag]},
        "source": source.strip() + "\n",
        **({"outputs": [], "execution_count": None} if kind == "code" else {}),
    }


def build(platform, receipt):
    intro = """
# GRAST: contextual arithmetic temperature pilot (inference only)

Same selected400 weights, 48 metadata-selected core prompts + four targeted regressions.
Temperatures 0.4/0.8/1.2; seeds 42/43; K=1/2/4/8/16 from shared prefixes per arm.
FP32, batch8, max384, top-k40/top-p0.95. No training or confidence calibration.
These are reused observed DEVELOPMENT facts/forms, not heldout evaluation.

Run all: a 50-completion smoke checks this GPU, then the full 5,140-completion pipeline
(4,992 bank draws, 96 repeat probes, 52 greedy). Expect several hours; speed depends on
GPU. Keep RUN_FULL=True for results; False runs the smoke interface check only.
Always stream logs. Full runs commit every four questions. On interruption rerun setup
with the same kit and OUTPUT_BASE: complete shards are verified/reused; incomplete writes
are retained. Runtime/model/precision/layout must match. Never switch GPU type mid-run.

Download the final **results ZIP**, which contains reusable banks and separate scoring
references, not weights. Do not upload a smoke-only report as the completed experiment.
"""
    setup = f"""
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
KIT_PATH = ''
RUN_FULL = True
KIT_FILENAME = '{receipt["kit_filename"]}'
KIT_SHA256 = '{receipt["kit_sha256"]}'
MANIFEST_SHA256 = '{receipt["manifest_sha256"]}'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()
"""
    if platform == "colab":
        acquire = """
from google.colab import drive, files
drive.mount('/content/drive')
if not KIT_PATH:
    print('Upload the private inference kit: ' + KIT_FILENAME, flush=True)
    uploaded = files.upload()
    if KIT_FILENAME not in uploaded:
        raise ValueError('Expected ' + KIT_FILENAME)
    KIT_PATH = str(Path(KIT_FILENAME).resolve())
OUTPUT_BASE = Path('/content/drive/MyDrive/GRAST/context-temperature-pilot-v1')
"""
    else:
        acquire = """
# Add the kit as a PRIVATE Kaggle dataset and enable GPU; one GPU is used.
if not KIT_PATH:
    matches = list(Path('/kaggle/input').rglob(KIT_FILENAME))
    if len(matches) == 1:
        KIT_PATH = str(matches[0])
    else:
        roots = [p.parent for p in Path('/kaggle/input').rglob('bundle_manifest.json')
                 if sha(p) == MANIFEST_SHA256]
        if len(roots) != 1:
            raise ValueError('Set KIT_PATH to the matching ZIP or extracted kit directory.')
        KIT_PATH = str(roots[0])
OUTPUT_BASE = Path('/kaggle/working/context-temperature-pilot-v1')
"""
    install = """
import importlib.util

source = Path(KIT_PATH)
if source.is_file():
    if sha(source) != KIT_SHA256:
        raise ValueError('Inference kit ZIP checksum mismatch')
    KIT = Path(tempfile.mkdtemp(prefix='grast-temperature-')) / 'kit'
    with zipfile.ZipFile(source) as z:
        info = z.getinfo('bundle_manifest.json')
        if info.file_size > 1024**2:
            raise ValueError('Oversized manifest')
        manifest_bytes = z.read('bundle_manifest.json')
        if hashlib.sha256(manifest_bytes).hexdigest() != MANIFEST_SHA256:
            raise ValueError('Manifest checksum mismatch')
        names = set(json.loads(manifest_bytes)['files']) | {'bundle_manifest.json'}
        if (set(z.namelist()) != names or len(z.namelist()) != len(names)
                or sum(i.file_size for i in z.infolist()) > 1024**3
                or any(Path(n).is_absolute() or '..' in Path(n).parts or '\\\\' in n for n in names)
                or any((i.external_attr >> 16) & 0o170000 == 0o120000 for i in z.infolist())):
            raise ValueError('Unsafe or unexpected kit entries')
        KIT.mkdir()
        z.extractall(KIT)
else:
    KIT = source.resolve()
if sha(KIT / 'bundle_manifest.json') != MANIFEST_SHA256:
    raise ValueError('Extracted manifest checksum mismatch')
manifest = json.loads((KIT / 'bundle_manifest.json').read_text())
actual = {p.relative_to(KIT).as_posix() for p in KIT.rglob('*') if p.is_file()}
if actual != set(manifest['files']) | {'bundle_manifest.json'}:
    raise ValueError('Unexpected extracted kit files')
for name, expected in manifest['files'].items():
    path = KIT / name
    if path.is_symlink() or sha(path) != expected:
        raise ValueError('Kit payload checksum mismatch: ' + name)
if importlib.util.find_spec('torch') is None:
    raise RuntimeError('Use a GPU notebook runtime with PyTorch installed')
if importlib.util.find_spec('numpy') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'numpy>=1.26,<3'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--force-reinstall',
                str(KIT / 'grast-0.1.0-py3-none-any.whl')], check=True)
print('Verified inference kit', manifest['fingerprint'], flush=True)
"""
    runtime = """
import torch
if not torch.cuda.is_available():
    raise RuntimeError('Enable a GPU runtime first; no CPU fallback')
OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
if shutil.disk_usage(OUTPUT_BASE).free < 2 * 1024**3:
    raise RuntimeError('Keep at least 2 GiB free for banks and results export')
ENV = os.environ.copy()
ENV.update(PYTHONHASHSEED='42', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           CUBLAS_WORKSPACE_CONFIG=':4096:8')
print(json.dumps({'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                  'cuda': torch.version.cuda, 'precision': 'float32', 'python': sys.version,
                  'output': str(OUTPUT_BASE), 'run_full': RUN_FULL}), flush=True)
"""
    run = """
def worker(action, mode):
    cmd = [sys.executable, '-u', str(KIT / 'worker.py'), action, '--kit', str(KIT),
           '--output', str(OUTPUT_BASE / mode)]
    if action == 'run':
        cmd += ['--mode', mode, '--device', 'cuda']
    subprocess.run(cmd, env=ENV, check=True)  # Inherit stdout/stderr: always stream logs.

worker('run', 'smoke')
if RUN_FULL:
    worker('run', 'full')
RESULT_MODE = 'full' if RUN_FULL else 'smoke'
worker('verify', RESULT_MODE)
report = json.loads((OUTPUT_BASE / RESULT_MODE / 'report.json').read_text())
assert report['mode'] == RESULT_MODE
print(json.dumps({'event': 'temperature_pilot_notebook_finished', 'mode': RESULT_MODE,
                  'candidates': sum(a['records'] for a in report['arms'])}), flush=True)
"""
    export = """
RESULT_ZIP = OUTPUT_BASE / ('grast-context-temperature-' + RESULT_MODE + '-results.zip')
subprocess.run([sys.executable, '-u', str(KIT / 'worker.py'), 'export', '--kit', str(KIT),
                '--output', str(OUTPUT_BASE / RESULT_MODE), '--zip', str(RESULT_ZIP)],
               env=ENV, check=True)
print(json.dumps({'results_zip': str(RESULT_ZIP), 'sha256': sha(RESULT_ZIP),
                  'mode': RESULT_MODE}), flush=True)
"""
    download = (
        "files.download(str(RESULT_ZIP))"
        if platform == "colab"
        else "from IPython.display import FileLink, display\n"
        "display(FileLink(str(RESULT_ZIP.relative_to(Path.cwd()))))"
    )
    cells = [cell("markdown", intro, "intro")]
    cells += [
        cell("code", source, tag)
        for source, tag in (
            (setup, "setup"),
            (acquire, "acquire"),
            (install, "install"),
            (runtime, "runtime"),
            (run, "run"),
            (export, "export"),
            (download, "download"),
        )
    ]
    for c in cells:
        if c["cell_type"] == "code":
            compile(c["source"], f"{platform}-{c['metadata']['tags'][0]}", "exec")
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--receipt",
        type=Path,
        default=ROOT / "dist/context-temperature-pilot-v1/build_receipt.json",
    )
    a = p.parse_args()
    receipt = json.loads(a.receipt.read_text())
    for platform in ("colab", "kaggle"):
        path = ROOT / f"notebooks/context_temperature_{platform}.ipynb"
        path.write_text(json.dumps(build(platform, receipt), indent=1) + "\n", encoding="utf-8")
        subprocess.run(
            [sys.executable, "-m", "ruff", "check", "--fix", "--no-cache", str(path)], check=True
        )
        subprocess.run(
            [sys.executable, "-m", "ruff", "format", "--no-cache", str(path)], check=True
        )
        print(path, flush=True)
