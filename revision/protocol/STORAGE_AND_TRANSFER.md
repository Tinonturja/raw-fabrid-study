# OLP storage, transfer and Google Drive plan (1 December 2026)

Nothing in this plan scores a test image. Every benchmark below used defect-free training images only.

## What was checked

| Item | Result | Source |
|---|---|---|
| Kaggle account | phone and identity verified; GPU quota 30 h per week (about 0.8 h used by the two benchmark runs), resets Saturday 5 December 2026 06:00 (GMT+6); TPU 20 h; private dataset storage 9.23 GB used of 214.75 GB | Kaggle Settings and the notebook editor, read 1 December 2026 |
| Kaggle accelerators offered to this account | GPU T4 x2 and TPU v5e-8 (no P100) | notebook editor |
| Kaggle session | Tesla T4 (15 GB; two offered, the runner uses one), 4 vCPU Xeon 2.0 GHz, 31 GB RAM free, Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, cuDNN 9.27, torchvision 0.26.0; `/kaggle/working` 20 GB (kept as output); scratch on the shared root overlay (2.5 TB reported free, not a guaranteed quota) | benchmark run, version 1 |
| Transfer OLP server → Kaggle local disk | 1.4 to 2.8 MB/s with one connection (15 images, byte-identical to the Mac copies); 24.2 MB/s with 8 parallel range requests (75 images, 365 MB) | benchmark run |
| Transfer OLP server → Mac | 0.61 MB/s (one connection) | `logs/olp_fetch_check.log` |
| Google Drive capacity | **not confirmed.** The built-in browser is signed out of Google (account chooser shown), and the Drive connector in this session reads files but not the storage quota | 1 December 2026 |
| Google Drive from Kaggle | not tested: no credential exists yet. Kaggle has no Drive mount; its Add-ons offer Secrets, Google Cloud Services and the Cloud SDK only. An internal Kaggle Drive token exists for Colab links but is not linked ("Missing Drive access token") and is not a documented route | notebook editor |

## Consequences

1. **The full front-light subset (about 28 GB) reaches Kaggle in about 20 minutes** directly from the OLP server with
   parallel range requests, so Google Drive is not needed on the critical path to the GPU. Each Kaggle session can fetch
   exactly the fabrics it scores onto its local disk, check every file against the manifest, score, and discard.
2. Google Drive therefore serves two roles you asked for: a retained copy of the images and a backup of results. Neither
   blocks scoring.
3. Capacity check before any upload: the subset needs about 28 GB (front-light only), or about 50 GB with back-light.
   A free Google account has 15 GB in total (shared with Gmail and Photos), so this needs a paid storage plan or an
   account with enough free space. Please confirm the free space at drive.google.com/settings/storage (I could not read
   it); I will not start an upload until the path and free space are confirmed.

## Supported transfer and authentication method (for the Drive copy and result backups)

Kaggle cannot mount Google Drive, so a Kaggle session must call the Drive API with a credential held in Kaggle
Secrets (Add-ons → Secrets). The supported options are:

- **rclone** with a Google Drive remote that uses your own OAuth client ID. rclone's documentation now recommends your
  own client ID because its shared one is being retired during 2026. The `rclone.conf` content (client ID, client
  secret, token) goes into one Kaggle Secret; the notebook writes it to a temporary file and runs `rclone copy`.
- **Google Drive API v3** in Python (`google-api-python-client` with an OAuth user token stored as a Kaggle Secret).

Service accounts are not suitable for uploads to a personal My Drive (they have no storage quota of their own).

The credential must be created by you: in Google Cloud Console, create a project, enable the Drive API, create an OAuth
client of type "Desktop app", then run `rclone config` once on the Mac to authorise it, and paste the resulting remote
into a Kaggle Secret named `RCLONE_CONF`. I will not create or enter credentials on your behalf. Scope: `drive.file`
(only files rclone creates) is enough for both roles. While the OAuth consent screen is in "Testing" status, Google
issues refresh tokens that expire after 7 days, so either publish the consent screen (personal use, no verification
needed for `drive.file`) or re-authorise weekly.

## Benchmark still to run (needs the credential)

Once `RCLONE_CONF` exists, a CPU-only Kaggle session (no GPU quota) will: fetch 1 GB of front-light images from the
OLP server, upload it to `Drive:/RAW-FABRID revision/olp_frontlight/`, download it back to local disk, compare SHA-256
with the manifest, and record upload and download MB/s. Only after that, and after you confirm the Drive free space,
the full 28 GB copy runs (expected time from the measured rates).

## Data flow for the scoring runs (after the freeze)

1. Manifest: one CPU session fetches the 21 eligible fabrics' front-light images (about 20 min), writes
   `FILES.sha256` (one line per image) and saves it as notebook output; this manifest is added to the frozen code
   package, so every later session and the Mac check every image against the same hashes.
2. Retention: the same session uploads the images to Google Drive (rclone, after the benchmark above).
3. Scoring: each GPU session fetches its fabrics (from the OLP server, or from Drive if the server is unavailable) to
   `/kaggle/tmp/olp_data`, checks them against the frozen manifest, scores, and writes outputs to `/kaggle/working`.
4. Backup: at the end of each session, outputs are copied to `Drive:/RAW-FABRID revision/results/olp/` and downloaded
   to the Mac (`results/olp/full/`); the analysis runs on the Mac.

## Addendum, 1 December 2026 evening: bank files and measured transfer

- Measured: the manifest session (Kaggle CPU, 8 connections) fetched all 5,453 front-light images (about 28 GB) from
  the OLP server at 94 to 145 MB/s per fabric (about 120 MB/s overall), in 244 s. Image fetching is not a bottleneck.
- Protocol 10.7 (version 6) builds every OLP bank on the Mac, so bank files must reach Kaggle: one file per fold,
  138 MB measured for the Textile_8 timing fold (three fits; 81 MB gzip-compressed), 77 folds, about 10.7 GB in total
  (about 6.3 GB compressed). This
  puts Drive (or another transfer route) on the critical path to the GPU.
- Route used so far (small files only): a file uploaded to Drive by the Drive connector and shared as "anyone with the
  link can view"; the notebook downloads it with `drive.usercontent.google.com/download?id=...&confirm=t` and checks
  its SHA-256 before use. The manifest package (0.5 MB, code and public annotations) went this way. The connector can
  add a link permission but cannot remove one; remove it in Drive (Share, General access, Restricted) or trash the file.
- For the 5.8 GB of banks, two routes, both needing a credential that only you can create: (a) the OAuth token as a
  Kaggle Secret (`GDRIVE_TOKEN_JSON`, section above), so files stay private; or (b) a Kaggle API token on the Mac
  (`~/.kaggle/kaggle.json`), so the Mac uploads `results/olp/banks/` as a private Kaggle dataset that the notebooks
  attach as input. Without either, the link-sharing route does not work for bank files: the Drive connector refuses any upload above
  about 3 MB per call.
