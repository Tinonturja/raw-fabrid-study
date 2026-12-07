"""Kaggle CPU session: Google Drive transfer benchmark with training images only (run once the author has created the
OAuth credential). Reads the Kaggle Secret GDRIVE_TOKEN_JSON (an authorized-user token JSON for the author's own OAuth
client, scope drive.file), fetches about 1 GB of defect-free front-light images from the OLP server, uploads them to a
Drive folder named 'RAW-FABRID revision benchmark', downloads them back, compares SHA-256 and prints MB/s each way.
Nothing is scored. Exits non-zero on any mismatch."""
import hashlib, io, json, subprocess, sys, time
from pathlib import Path

from kaggle_secrets import UserSecretsClient
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaIoBaseUpload

HERE = Path(__file__).resolve().parent
DATA = Path('/kaggle/tmp/olp_drive_bench')
info = json.loads(UserSecretsClient().get_secret('GDRIVE_TOKEN_JSON'))
creds = Credentials.from_authorized_user_info(info, ['https://www.googleapis.com/auth/drive.file'])
svc = build('drive', 'v3', credentials=creds)
r = subprocess.run([sys.executable, '-u', str(HERE / 'olp_fetch.py'), str(DATA), '--fabrics', 'Textile_1', 'Textile_6',
                    '--normal-only', '--per-scan', '25', '--threads', '8', '--members', str(HERE / 'olp_members.tsv'),
                    '--annotations', str(HERE / 'olp_annotations')])
if r.returncode:
    sys.exit('fetch failed')
files = sorted(DATA.rglob('*_fl*.png'))
folder = svc.files().create(body={'name': 'RAW-FABRID revision benchmark', 'mimeType': 'application/vnd.google-apps.folder'},
                            fields='id').execute()['id']
t0, nb, ids = time.time(), 0, {}
for p in files:
    b = p.read_bytes(); nb += len(b)
    ids[p] = svc.files().create(body={'name': p.name, 'parents': [folder]},
                                media_body=MediaIoBaseUpload(io.BytesIO(b), 'image/png', resumable=True),
                                fields='id').execute()['id']
up = nb / (time.time() - t0) / 1e6
t0, bad = time.time(), 0
for p, fid in ids.items():
    buf = io.BytesIO(); dl = MediaIoBaseDownload(buf, svc.files().get_media(fileId=fid))
    done = False
    while not done:
        _, done = dl.next_chunk()
    bad += hashlib.sha256(buf.getvalue()).hexdigest() != hashlib.sha256(p.read_bytes()).hexdigest()
down = nb / (time.time() - t0) / 1e6
print(json.dumps({'files': len(files), 'GB': nb / 1e9, 'upload_MBps': up, 'download_MBps': down, 'hash_mismatches': bad}))
sys.exit(1 if bad else 0)
