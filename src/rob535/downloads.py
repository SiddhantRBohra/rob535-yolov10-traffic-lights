from __future__ import annotations
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse
import requests
from tqdm import tqdm
from .common import digest, read_json, write_json

BOSCH_COMMIT = "8156c10b73c460342c8d8bb5212711d4f419d588"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov10s.pt"
BDD_INDEX = "https://dl.cv.ethz.ch/bdd100k/data/"
BDD_BERKELEY = "http://128.32.162.150/bdd100k/"
BDD_DET20_MD5 = "b86a3e1b7edbcad421b7dad2b3987c94"
BDD_BERKELEY_LABEL_SHA256 = "7f1f9043c70a6ff0788a323cfb914aeced109a37b7150740d670a347c881394a"
BOSCH_ARCHIVES = {
    "dataset_train_rgb.zip": "cf0ac345bcd9793c77ec1b6ce3b6fa32",
    "dataset_test_rgb.zip": "ecea5fae3532c32608def305e66fdf8f",
}


def data_key(dataset, bdd_release="det20"):
    return "bdd_berkeley" if dataset == "bdd" and bdd_release == "berkeley" else dataset


def fetch(url, destination, md5=None, expected_bytes=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    receipt = destination.with_suffix(destination.suffix + ".source.json")
    if destination.exists():
        if expected_bytes and destination.stat().st_size != expected_bytes:
            raise RuntimeError(f"Unexpected file size: {destination}")
        if md5 and digest(destination, "md5") != md5:
            raise RuntimeError(f"Checksum mismatch: {destination}. Keep it for diagnosis; do not use this archive.")
        if receipt.exists() and digest(destination) != read_json(receipt)["sha256"]:
            raise RuntimeError(f"File changed since download: {destination}")
        print(f"Already present: {destination}")
        return destination
    partial = destination.with_suffix(destination.suffix + ".part")
    start = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "ROB535-course-project/0.1", "Accept-Encoding": "identity"}
    if start:
        headers["Range"] = f"bytes={start}-"
    with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        append = start > 0 and response.status_code == 206
        if append and not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
            raise RuntimeError("Server returned an inconsistent resume range")
        if not append:
            start = 0
        total = int(response.headers.get("content-length", 0)) + start
        with partial.open("ab" if append else "wb") as output, tqdm(total=total or None, initial=start, unit="B", unit_scale=True, desc=destination.name) as progress:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    output.write(chunk)
                    progress.update(len(chunk))
    actual_bytes = partial.stat().st_size
    if (total and actual_bytes != total) or (expected_bytes and actual_bytes != expected_bytes):
        raise RuntimeError(f"Incomplete download: {partial} ({actual_bytes} bytes)")
    if md5 and digest(partial, "md5") != md5:
        raise RuntimeError(f"Checksum mismatch: {partial}. Download was not accepted.")
    partial.replace(destination)
    write_json(receipt, {"url": url, "sha256": digest(destination), "md5_expected": md5,
                         "bytes": destination.stat().st_size})
    return destination


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.hrefs.extend(value for key, value in attrs if key == "href" and value)


def select_bdd_archives(html, base=BDD_INDEX):
    parser = Links()
    parser.feed(html)
    urls = sorted({urljoin(base, h) for h in parser.hrefs if urlparse(h).path.lower().endswith(".zip")})
    names = {u: Path(urlparse(u).path).name.lower() for u in urls}
    train = [u for u, n in names.items() if "100k" in n and "image" in n and "train" in n and "val" not in n]
    val = [u for u, n in names.items() if "100k" in n and "image" in n and "val" in n and "train" not in n]
    bundle = [u for u, n in names.items() if "100k" in n and "image" in n and "train" not in n and "val" not in n and "test" not in n and not re.search(r"part|\d{3}\.zip", n)]
    labels = [u for u, n in names.items() if "label" in n and re.search(r"det[_-]?20", n) and "test" not in n]
    if len(train) == len(val) == 1:
        images = train + val
    elif len(bundle) == 1:
        images = bundle
    else:
        raise RuntimeError("Could not uniquely identify the official 100K image archives. Use the manual download procedure in README.")
    if len(labels) != 1:
        raise RuntimeError("Could not uniquely identify Detection 2020 train/validation labels. Use the manual download procedure in README.")
    return images + labels


def download(dataset, bdd_release="det20"):
    archives = Path("data/archives") / data_key(dataset, bdd_release)
    if dataset == "bosch":
        for name, md5 in BOSCH_ARCHIVES.items():
            fetch(f"https://zenodo.org/records/12706046/files/{name}?download=1", archives / name, md5)
    elif bdd_release == "berkeley":
        for name, size in [("bdd100k_images_100k.zip", 5669071832), ("bdd100k_labels.zip", 189638612)]:
            fetch(urljoin(BDD_BERKELEY, name), archives / name, expected_bytes=size)
    else:
        try:
            response = requests.get(BDD_INDEX, timeout=30)
            response.raise_for_status()
            urls = select_bdd_archives(response.text)
        except (requests.RequestException, RuntimeError) as error:
            raise RuntimeError("Official BDD100K catalog is unavailable or changed. See README section 5 for manual acquisition; no substitute dataset was downloaded.") from error
        write_json(archives / "selected_urls.json", urls)
        for url in sorted(urls, key=lambda item: "label" not in Path(urlparse(item).path).name.lower()):
            name = Path(urlparse(url).path).name
            md5 = BDD_DET20_MD5 if "label" in name.lower() else None
            fetch(url, archives / name, md5)
    extract(dataset, bdd_release)


def extract(dataset, bdd_release="det20"):
    key = data_key(dataset, bdd_release)
    root = Path("data/raw") / key
    root.mkdir(parents=True, exist_ok=True)
    archive_dir = Path("data/archives") / key
    if dataset == "bosch":
        archives = [archive_dir / name for name in BOSCH_ARCHIVES]
    elif bdd_release == "berkeley":
        archives = [archive_dir / name for name in ["bdd100k_images_100k.zip", "bdd100k_labels.zip"]]
    else:
        archives = sorted(archive_dir.glob("*.zip"))
    if not archives:
        raise FileNotFoundError(f"No ZIP archives in {archive_dir}")
    missing = [str(archive) for archive in archives if not archive.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required archives: {', '.join(missing)}")
    for archive in archives:
        receipt = root / ".extracted" / f"{archive.name}.json"
        sha = digest(archive)
        if archive.name == "bdd100k_labels.zip" and bdd_release == "berkeley" and sha != BDD_BERKELEY_LABEL_SHA256:
            raise RuntimeError(f"Berkeley labels have changed from the verified archive: {archive}")
        if receipt.exists() and read_json(receipt)["sha256"] == sha:
            print(f"Already extracted: {archive.name}")
            continue
        if dataset == "bosch" and digest(archive, "md5") != BOSCH_ARCHIVES[archive.name]:
            raise RuntimeError(f"Archive does not match Bosch's published MD5: {archive}")
        if dataset == "bdd" and bdd_release == "det20" and re.search(r"det[_-]?20.*label", archive.name, re.I):
            if digest(archive, "md5") != BDD_DET20_MD5:
                raise RuntimeError(f"Archive does not match the published train/validation labels MD5: {archive}")
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                target = (root / member.filename).resolve()
                if not target.is_relative_to(root.resolve()) or ((member.external_attr >> 16) & 0o170000) == 0o120000:
                    raise ValueError(f"Unsafe ZIP entry: {member.filename}")
            for member in tqdm(z.infolist(), desc=f"Extract {archive.name}"):
                z.extract(member, root)
        write_json(receipt, {"archive": archive.name, "sha256": sha})
    if dataset == "bosch":
        for split in ["train", "test"]:
            fetch(f"https://raw.githubusercontent.com/bosch-ros-pkg/bstld/{BOSCH_COMMIT}/label_files/{split}.yaml",
                  root / "labels" / f"{split}.yaml")
