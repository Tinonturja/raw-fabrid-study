"""Kaggle training-only OLP benchmark (no test image, mask or annotation geometry is read; nothing is scored for AP).

Run from the folder holding the code (see the notebook cell). Steps:
1. Environment: GPU (nvidia-smi), CUDA, cuDNN, torch, torchvision, numpy, Pillow, Python, CPU, RAM, disk.
2. Transfer from the OLP server to Kaggle's local disk (/kaggle/tmp/olp_data): the same 15 defect-free front-light
   images of Textile_8 scan 2 that the Mac used (hashes must equal the Mac's), with one connection; then 40 further
   defect-free front-light images from four other eligible fabrics with 8 parallel connections (throughput only).
3. The Mac's timing fold with identical code, seeds and images: `olp_run.py --timing --dump`.
Writes /kaggle/working/olp_bench/bench.json and the fold outputs under /kaggle/working/olp_bench/timing/.
Exits non-zero on any failure.
"""
import hashlib, json, os, platform, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path('/kaggle/working/olp_bench')
DATA = Path('/kaggle/tmp/olp_data')
PY = sys.executable


def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def env():
    import numpy, PIL, torch, torchvision
    mem = {l.split(':')[0]: l.split(':')[1].strip() for l in open('/proc/meminfo') if l.split(':')[0] in
           ('MemTotal', 'MemAvailable')}
    return {'gpu': sh('nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader'),
            'cuda_available': torch.cuda.is_available(), 'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(), 'torchvision': torchvision.__version__,
            'numpy': numpy.__version__, 'pillow': PIL.__version__, 'python': platform.python_version(),
            'cpu_count': os.cpu_count(), 'cpu': sh("grep -m1 'model name' /proc/cpuinfo"), 'meminfo': mem,
            'disk': sh('df -h /kaggle/working /kaggle/tmp / 2>/dev/null')}


def fetch(args, label):
    t0 = time.time()
    r = subprocess.run([PY, '-u', str(HERE / 'olp_fetch.py'), str(DATA), '--members', str(HERE / 'olp_members_subset.tsv'),
                        '--annotations', str(HERE / 'olp_annotations')] + args, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
    if r.returncode:
        sys.exit(f'fetch {label} failed ({r.returncode})')
    line = [l for l in r.stdout.splitlines() if l.startswith('done:')][-1]
    return {'label': label, 'args': args, 'wall_s': time.time() - t0, 'summary': line}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--fits', type=int, default=1)
    ap.add_argument('--skip-parallel', action='store_true')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if DATA.exists():
        shutil.rmtree(DATA)
    DATA.mkdir(parents=True)
    rep = {'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'environment': env()}
    print(json.dumps(rep['environment'], indent=1), flush=True)
    # transfer 1: the Mac's 15 images, one connection
    rep['transfer_same_15'] = fetch(['--fabrics', 'Textile_8', '--scans', '2', '--normal-only', '--per-scan', '15'],
                                    'same 15 images, 1 connection')
    mac = dict(reversed(l.split(None, 1)) for l in (HERE / 'mac_files.sha256').read_text().splitlines())
    got = dict(reversed(l.split(None, 1)) for l in (DATA / 'FILES.sha256').read_text().splitlines())
    rep['same_bytes_as_mac'] = all(got.get(p) == h for p, h in mac.items()) and len(mac) == 15
    print('same bytes as the Mac:', rep['same_bytes_as_mac'], flush=True)
    if not rep['same_bytes_as_mac']:
        sys.exit('image hashes differ from the Mac')
    # transfer 2: 40 more images, 8 connections (throughput only; these images are not used further)
    if not a.skip_parallel:
      rep['transfer_40_parallel'] = fetch(['--fabrics', 'Textile_1', 'Textile_6', 'Textile_18', 'Textile_23',
                                         '--normal-only', '--per-scan', '3', '--threads', '8'],
                                          '75 images, 8 connections')
    # the timing fold
    t0 = time.time()
    cmd = [PY, '-u', str(HERE / 'olp_run.py'), '--root', str(DATA), '--fabrics', 'Textile_8', '--timing', '--dump',
           '--fits', str(a.fits), '--out', str(OUT)]
    if shutil.which('/usr/bin/time'):
        cmd = ['/usr/bin/time', '-v'] + cmd
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-4000:], flush=True)
    rep['fold_returncode'] = r.returncode
    rep['fold_wall_s'] = time.time() - t0
    rep['time_v'] = [l.strip() for l in r.stderr.splitlines() if 'Maximum resident' in l or 'Elapsed' in l]
    if r.returncode:
        (OUT / 'bench.json').write_text(json.dumps(rep, indent=1))
        sys.exit(f'olp_run failed ({r.returncode})')
    m = json.loads((OUT / 'timing' / 'Textile_8__1.json').read_text())
    rep['fold'] = {'fits': a.fits, 'bank_build_s': {k: v['build_s'] for k, v in m['banks'].items()},
                   'bank_sha256': {k: v['bank_sha256'] for k, v in m['banks'].items()},
                   'image_seconds': [x['seconds'] for x in m['images']],
                   'layout_seconds': [x['layout_seconds'] for x in m['images']],
                   'unit_seconds': m['seconds'], 'peak_rss_bytes': m['peak_rss_bytes'],
                   'accelerator': m['accelerator'], 'weights_sha256': m['provenance']['weights_sha256'],
                   'code_sha256': m['provenance']['code_sha256']}
    rep['ended_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    (OUT / 'bench.json').write_text(json.dumps(rep, indent=1))
    print('BENCH DONE', json.dumps(rep['fold'], indent=1)[:3000], flush=True)


if __name__ == '__main__':
    main()
