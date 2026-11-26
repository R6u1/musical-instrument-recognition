"""Download and extract OpenMIC-2018 (Zenodo record 1432913, CC BY 4.0).

20,000 ten-second clips of real music, annotated for 20 instruments, with an official
train/test split. Resumable download, MD5-checked.
"""
import argparse
import hashlib
import http.client
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request

URL = "https://zenodo.org/records/1432913/files/openmic-2018-v1.0.0.tgz?download=1"
ARCHIVE = "openmic-2018-v1.0.0.tgz"
MD5 = "e4ccf187e2bb5ab2e115416e8aafe7f4"
SIZE_GB = 2.6
CHUNK = 1024 * 1024


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def download(url, dest, retries=8):
    for attempt in range(1, retries + 1):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:
                    have = 0
                if r.status == 206:
                    total = int(r.headers["Content-Range"].split("/")[-1])
                else:
                    total = int(r.headers.get("Content-Length", 0))
                done, t0 = have, time.time()
                with open(dest, "ab" if have else "wb") as out:
                    while block := r.read(CHUNK):
                        out.write(block)
                        done += len(block)
                        if total:
                            speed = (done - have) / max(time.time() - t0, 1e-6) / 1e6
                            sys.stdout.write(f"\r  {done / 1e9:6.2f} / {total / 1e9:.2f} GB "
                                             f"({100 * done / total:5.1f}%)  {speed:5.1f} MB/s")
                            sys.stdout.flush()
                print()
                if total and os.path.getsize(dest) < total:
                    raise ConnectionError("incomplete download")
                return
        except urllib.error.HTTPError as e:
            if e.code == 416:  # range not satisfiable: the file is already complete
                return
            print(f"\n  HTTP error {e.code} (attempt {attempt}/{retries})")
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError) as e:
            print(f"\n  connection interrupted: {e} (attempt {attempt}/{retries})")
        time.sleep(min(5 * attempt, 30))
    raise SystemExit(f"Could not download {url}. Run the script again: it resumes where it stopped.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/openmic-2018", help="destination folder")
    ap.add_argument("--keep_archive", action="store_true", help="keep the .tgz after extraction")
    args = ap.parse_args()

    marker = os.path.join(args.out, ".done")
    if os.path.exists(marker):
        print(f"OpenMIC-2018 is already in '{args.out}'.")
        return
    os.makedirs(args.out, exist_ok=True)
    free_gb = shutil.disk_usage(args.out).free / 1e9
    if free_gb < SIZE_GB * 2.5:
        raise SystemExit(f"Not enough disk space: {free_gb:.1f} GB free, ~{SIZE_GB * 2.5:.1f} GB needed.")

    apath = os.path.join(os.path.dirname(os.path.abspath(args.out)), ARCHIVE)
    print(f"[{ARCHIVE}] downloading (~{SIZE_GB} GB)...")
    download(URL, apath)
    print("  verifying MD5...")
    if md5sum(apath) != MD5:
        os.remove(apath)
        raise SystemExit("Wrong MD5. The file was deleted; run the script again.")
    print("  extracting...")
    with tarfile.open(apath, "r:gz") as t:
        t.extractall(args.out, filter="data")
    open(marker, "w").close()
    if not args.keep_archive:
        os.remove(apath)
    print(f"Done. Train with:\n  py train.py --data_dir {args.out}")


if __name__ == "__main__":
    main()
