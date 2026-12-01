"""Build standalone Colab/Kaggle entry notebooks for the checksum-pinned training kit."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, source):
    return {
        "cell_type": kind,
        "metadata": {},
        "source": source.strip() + "\n",
        **({"execution_count": None, "outputs": []} if kind == "code" else {}),
    }


def build(platform, kit_sha, manifest_sha):
    intro = """
# GRAST arithmetic repair - fixed 2,000-update development experiment

Use one GPU (T4: FP16; A100: BF16). This kit includes the pinned selected900 source
weights, tokenizer, data and wheel. It starts a new SFT stage with fresh optimizer,
scheduler and RNG. Keep its full checkpoint to resume after interruption.

Default: a two-update smoke, with every training/validation/save event printed.
After checking it, set `SMOKE_ONLY=False` and `RESUME` to the printed smoke
`checkpoints/latest.pt`; rerun the training cell. The budget stays 2,000 throughout.
Keep the same precision, arm, kit and GPU/runtime for exact continuation.

`ARM='repair'` trains all 12 regimes. Optional `ARM='control'` starts independently
from the SAME original source with only four familiar-range regimes; both arms
use four instruction templates and identical selection/gate questions. Equal
updates do not imply equal target tokens or epochs. Run control separately with
an empty `RESUME`; never resume one arm into the other.

The new data exclude the old WP09 benchmark fact groups and diagnosis examples.
These are development results, not held-out confidence efficacy. Do not extend
the budget or select thresholds after seeing the gate.
"""
    setup = """
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile

ARM = 'repair'                   # 'repair' or optional 'control'
SMOKE_ONLY = True
RESUME = ''                      # full path to this arm's checkpoints/latest.pt
PRECISION = None                  # auto BF16 if supported, otherwise FP16
KIT_PATH = ''                     # optional explicit ZIP or extracted kit directory
KIT_SHA256 = '__KIT_SHA__'
MANIFEST_SHA256 = '__MANIFEST_SHA__'
KIT_FILENAME = 'grast-arithmetic-repair-v1.zip'
assert ARM in ('repair', 'control')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()
""".replace("__KIT_SHA__", kit_sha).replace("__MANIFEST_SHA__", manifest_sha)
    if platform == "colab":
        acquire = """
from google.colab import drive, files
drive.mount('/content/drive')
if not KIT_PATH:
    print('Upload the single grast-arithmetic-repair-v1.zip training kit.', flush=True)
    uploaded = files.upload()
    if KIT_FILENAME not in uploaded:
        raise ValueError('Expected ' + KIT_FILENAME)
    KIT_PATH = str(Path(KIT_FILENAME).resolve())
OUTPUT_BASE = Path('/content/drive/MyDrive/GRAST/arithmetic-repair-v1')
OUTPUT_ROOT = OUTPUT_BASE / ARM / 'runs'
"""
    else:
        acquire = """
# Add the local training kit as a private Kaggle dataset input; enable GPU.
# Kaggle may preserve the ZIP or expand it. Both layouts are supported.
if not KIT_PATH:
    candidates = list(Path('/kaggle/input').rglob(KIT_FILENAME))
    if len(candidates) == 1:
        KIT_PATH = str(candidates[0])
    else:
        roots = [p.parent for p in Path('/kaggle/input').rglob('bundle_manifest.json')
                 if sha(p) == MANIFEST_SHA256]
        if len(roots) != 1:
            raise ValueError('Set KIT_PATH to the matching kit ZIP or extracted directory.')
        KIT_PATH = str(roots[0])
OUTPUT_BASE = Path('/kaggle/working/arithmetic-repair-v1')
OUTPUT_ROOT = OUTPUT_BASE / ARM / 'runs'
"""
    install = """
import importlib.util

source = Path(KIT_PATH)
if source.is_file():
    if sha(source) != KIT_SHA256:
        raise ValueError('Training kit SHA256 mismatch.')
    KIT = Path(tempfile.mkdtemp(prefix='grast-repair-')) / 'kit'
    allowed = {'bundle_manifest.json', 'data/manifest.json', 'data/train.jsonl',
               'data/selection.jsonl', 'data/gate.jsonl', 'tokenizer/vocab.json',
               'tokenizer/merges.json', 'tokenizer/tokenizer_config.json',
               'tokenizer/tokenizer_manifest.json', 'arithmetic_repair.toml',
               'grast-0.1.0-py3-none-any.whl', 'source_model.pt'}
    with zipfile.ZipFile(source) as z:
        if (set(z.namelist()) != allowed or len(z.namelist()) != len(allowed)
                or sum(i.file_size for i in z.infolist()) > 1024**3
                or any((i.external_attr >> 16) & 0o170000 == 0o120000 for i in z.infolist())):
            raise ValueError('Unsafe or unexpected training kit entries.')
        KIT.mkdir()
        z.extractall(KIT)
else:
    KIT = source.resolve()
if sha(KIT / 'bundle_manifest.json') != MANIFEST_SHA256:
    raise ValueError('Kit manifest checksum mismatch.')
manifest = json.loads((KIT / 'bundle_manifest.json').read_text())
for name, expected in manifest['files'].items():
    path = KIT / name
    if path.is_symlink() or sha(path) != expected:
        raise ValueError('Kit payload checksum mismatch: ' + name)
missing = [package for module, package in
           [('numpy', 'numpy>=1.26,<3'), ('matplotlib', 'matplotlib>=3.9,<4')]
           if importlib.util.find_spec(module) is None]
if missing:
    subprocess.run([sys.executable, '-m', 'pip', 'install', *missing], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--force-reinstall',
                str(KIT / 'grast-0.1.0-py3-none-any.whl')], check=True)
subprocess.run([sys.executable, '-u', '-c',
               'import sys; from llm_scratch.arithmetic_repair.bundle import verify; '
               'print(verify(sys.argv[1]), flush=True)', str(KIT)], check=True)
print('Verified kit', manifest['dataset_fingerprint'], flush=True)
"""
    environment = """
import torch, numpy, matplotlib
if not torch.cuda.is_available():
    raise RuntimeError('Enable a GPU runtime first; no automatic CPU fallback.')
if PRECISION is None:
    PRECISION = 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16'
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
free = shutil.disk_usage(OUTPUT_ROOT).free
if free < 6 * 1024**3:
    raise RuntimeError('Keep at least 6 GiB free for full checkpoints, exports and summaries.')
print(json.dumps({'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                  'gpu': torch.cuda.get_device_name(0), 'precision': PRECISION,
                  'numpy': numpy.__version__, 'matplotlib': matplotlib.__version__,
                  'arm': ARM, 'output_root': str(OUTPUT_ROOT),
                  'free_gib': free / 1024**3}, indent=2), flush=True)
"""
    train = """
OUTPUT_ROOT = OUTPUT_BASE / ARM / 'runs'
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
command = [sys.executable, '-u', '-m', 'llm_scratch.arithmetic_repair.runner',
           '--config', str(KIT / 'arithmetic_repair.toml'),
           '--prepared-root', str(KIT / 'data'), '--tokenizer', str(KIT / 'tokenizer'),
           '--source-checkpoint', str(KIT / 'source_model.pt'), '--device', 'cuda',
           '--precision', PRECISION, '--arm', ARM, '--output-root', str(OUTPUT_ROOT)]
if RESUME:
    if not Path(RESUME).is_file():
        raise FileNotFoundError(RESUME)
    command += ['--resume', RESUME]
if SMOKE_ONLY:
    command += ['--stop-after', '2']
print('Starting', ARM, 'smoke' if SMOKE_ONLY else 'fixed 2,000-update run', flush=True)
transcript = OUTPUT_ROOT.parent / 'last-console.log'
RUN_PATH = None
with transcript.open('w', encoding='utf-8') as log:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding='utf-8', bufsize=1,
                               env={**os.environ, 'PYTHONHASHSEED': '42', 'PYTHONUNBUFFERED': '1'})
    for line in process.stdout:
        print(line, end='', flush=True)
        log.write(line); log.flush()
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get('event') == 'arithmetic_repair_started':
            RUN_PATH = Path(event['run_directory'])
    code = process.wait()
if code:
    raise RuntimeError(f'Training stopped with code {code}; inspect {transcript}. '
                       'Resume the last complete checkpoint.')
if RUN_PATH is None:
    raise RuntimeError('No run directory reported.')
report = json.loads((RUN_PATH / 'artifacts/repair_report.json').read_text())
print(json.dumps(report, indent=2), flush=True)
print('Full checkpoint:', RUN_PATH / 'checkpoints/latest.pt', flush=True)
print('For the full run: set SMOKE_ONLY=False and RESUME to that path; rerun this cell.',
      flush=True)
"""
    export = """
EXPORT = OUTPUT_ROOT.parent / 'export'
EXPORT.mkdir(exist_ok=True)
model_file = EXPORT / f'arithmetic-{ARM}-selected_model.pt'
shutil.copy2(RUN_PATH / 'checkpoints/selected_model.pt', model_file)
summary_file = EXPORT / f'arithmetic-{ARM}-summary.zip'
with zipfile.ZipFile(summary_file, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for folder in ('artifacts', 'logs', 'config_sources'):
        for path in (RUN_PATH / folder).rglob('*'):
            if path.is_file() and path.suffix not in ('.pt', '.pth'):
                z.write(path, path.relative_to(RUN_PATH).as_posix())
    for name in ('config.json', 'metadata.json', 'run.json'):
        if (RUN_PATH / name).exists():
            z.write(RUN_PATH / name, name)
    z.write(transcript, 'console.log')
    z.write(KIT / 'bundle_manifest.json', 'kit_manifest.json')
print(json.dumps({'status': report['status'], 'step': report['step'],
                  'gate_evaluated': report['gate_evaluated'],
                  'selected_step': report['best']['step'],
                  'model': str(model_file), 'model_sha256': sha(model_file),
                  'summary': str(summary_file), 'summary_sha256': sha(summary_file)},
                 indent=2), flush=True)
"""
    last = (
        """
# Download both after the full run. Keep checkpoints/latest.pt on Drive for full resume.
if report['status'] == 'completed':
    files.download(str(model_file))
    files.download(str(summary_file))
else:
    print('Smoke only: run the remaining fixed budget before reporting capability improvement.')
"""
        if platform == "colab"
        else """
print('After the full run, Save Version with outputs; download the model and summary ZIP.')
print('Kaggle working files can disappear; preserve the full checkpoint for resume.')
if report['status'] != 'completed':
    print('Smoke only: no capability-improvement claim yet.')
"""
    )
    content = [cell("markdown", intro)]
    for source in (setup, acquire, install, environment, train, export, last):
        content.append(cell("code", source))
    notebook = {
        "cells": content,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    for i, c in enumerate(notebook["cells"]):
        c["id"] = f"repair-{platform}-{i}"
    path = ROOT / "notebooks" / f"arithmetic_repair_{platform}.ipynb"
    path.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8", newline="\n")
    subprocess.run([sys.executable, "-m", "ruff", "format", "--no-cache", str(path)], check=True)
    subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--fix", "--no-cache", str(path)], check=True
    )
    subprocess.run([sys.executable, "-m", "ruff", "format", "--no-cache", str(path)], check=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit-sha", required=True)
    parser.add_argument("--manifest-sha", required=True)
    args = parser.parse_args()
    for p in ("colab", "kaggle"):
        print(build(p, args.kit_sha, args.manifest_sha))
