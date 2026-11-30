"""Locate, cache and (optionally) download the trained weight files.

The original notebook loads ``<arch>_CT.h5`` / ``<arch>_MRI.h5`` from a Google
Drive folder created by the training notebook.  For the web app the same files
are resolved once and cached inside ``backend/weights/``:

1. already cached in ``WEIGHTS_DIR``            -> use it (no network access)
2. found in the bundled folder / ``WEIGHTS_SOURCE_DIR``  -> copied into the cache once
3. ``WEIGHTS_BASE_URL`` configured               -> downloaded once, then cached
4. otherwise                                     -> reported as missing (graceful)
"""
from __future__ import annotations

import logging
import shutil
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("stroke.weights")

# Extra files copied next to the weights when available (documentation only).
EXTRA_FILES = ("deploy_config.json", "stroke_inference.py", "README.txt")


@dataclass
class WeightStatus:
    weights_dir: Path
    present: dict[str, str] = field(default_factory=dict)   # modality -> file name
    missing: dict[str, str] = field(default_factory=dict)   # modality -> file name
    sources: dict[str, str] = field(default_factory=dict)   # modality -> where it came from
    errors: list[str] = field(default_factory=list)

    @property
    def all_present(self) -> bool:
        return not self.missing

    def as_dict(self) -> dict:
        return {
            "weights_dir": str(self.weights_dir),
            "present": self.present,
            "missing": self.missing,
            "sources": self.sources,
            "errors": self.errors,
            "complete": self.all_present,
        }


def _candidate_source_dirs(settings) -> list[Path]:
    dirs: list[Path] = []
    if settings.weights_source_dir:
        dirs.append(Path(settings.weights_source_dir).expanduser())
    # Bundled bundle next to the project (e.g. Stroke_Web_Weights-*/Stroke_Web_Weights)
    project_root = Path(__file__).resolve().parents[3]
    for pattern in ("Stroke_Web_Weights*", "*/Stroke_Web_Weights", "backend/Stroke_Web_Weights*"):
        for p in sorted(project_root.glob(pattern)):
            if p.is_dir():
                dirs.append(p)
                inner = p / "Stroke_Web_Weights"
                if inner.is_dir():
                    dirs.append(inner)
    # De-duplicate, keep order
    seen: set[Path] = set()
    out: list[Path] = []
    for d in dirs:
        rp = d.resolve() if d.exists() else d
        if rp not in seen:
            seen.add(rp)
            out.append(d)
    return out


def _download(url: str, dest: Path, timeout: float = 60.0) -> None:
    """Stream ``url`` to ``dest`` atomically (tmp file + rename)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _is_readable_h5(path: Path) -> bool:
    try:
        import h5py

        with h5py.File(path, "r") as f:
            return "arch" in f.attrs and len(f.attrs.get("seeds", [])) > 0
    except Exception:
        return False


def resolve_weights(settings) -> WeightStatus:
    """Ensure every required weight file is available locally; return the status."""
    weight_dir: Path = settings.weights_dir
    weight_dir.mkdir(parents=True, exist_ok=True)
    status = WeightStatus(weights_dir=weight_dir)

    for modality, filename in settings.weight_files().items():
        cached = weight_dir / filename
        if cached.is_file() and cached.stat().st_size > 0:
            status.present[modality] = filename
            status.sources[modality] = "cache"
            continue

        # 1) bundled / local source folder -> copy once
        found: Path | None = None
        for src_dir in _candidate_source_dirs(settings):
            cand = src_dir / filename
            if cand.is_file() and cand.stat().st_size > 0:
                found = cand
                break
        if found is not None:
            try:
                shutil.copy2(found, cached)
                status.present[modality] = filename
                status.sources[modality] = f"copied from {found.parent}"
                logger.info("Cached weight %s from %s", filename, found)
                continue
            except OSError as exc:
                status.errors.append(f"could not copy {found} -> {cached}: {exc}")

        # 2) optional remote download (downloaded once, then cached)
        if settings.weights_base_url:
            url = f"{settings.weights_base_url}/{filename}"
            try:
                logger.info("Downloading weight %s from %s", filename, url)
                _download(url, cached)
                if _is_readable_h5(cached):
                    status.present[modality] = filename
                    status.sources[modality] = url
                    continue
                cached.unlink(missing_ok=True)
                status.errors.append(f"downloaded file is not a valid .h5: {url}")
            except (urllib.error.URLError, OSError, ValueError) as exc:
                cached.unlink(missing_ok=True)
                status.errors.append(f"download failed for {url}: {exc}")

        status.missing[modality] = filename

    # Best-effort: copy companion files next to the weights.
    for extra in EXTRA_FILES:
        if (weight_dir / extra).is_file():
            continue
        for src_dir in _candidate_source_dirs(settings):
            cand = src_dir / extra
            if cand.is_file():
                try:
                    shutil.copy2(cand, weight_dir / extra)
                except OSError:
                    pass
                break

    if status.missing:
        logger.warning("Missing weight files: %s", ", ".join(status.missing.values()))
    return status
