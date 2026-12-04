"""Select and fetch MUSAN noise files with disjoint dev/test sets.

Default source is a pinned Hugging Face mirror of MUSAN that allows per-file download
(the official OpenSLR tarball is 11 GB). Use ``--source musan_local --musan-root <dir>``
with a full local MUSAN copy to also obtain the interfering-speech category.

Writes data/manifests/noise.csv and data/manifests/noise_audit.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio_io import audio_info  # noqa: E402
from src.config import load_config, noise_manifest_path  # noqa: E402
from src.noise import (NoiseFile, audit_noise_separation, inventory_hf, inventory_local,  # noqa: E402
                       split_noise, write_noise_manifest)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/clearspeech.yaml")
    p.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    a = p.parse_args(argv)
    cfg = load_config(a.config, a.set)
    ncfg = cfg["noise"]
    out_dir = Path(cfg["paths"]["data_root"]) / "noise" / "musan"

    if ncfg["source"] == "musan_hf":
        inventory = inventory_hf(ncfg["musan_hf_repo"], ncfg["musan_hf_revision"])
    elif ncfg["source"] == "musan_local":
        inventory = inventory_local(ncfg["musan_local_root"])
    else:
        raise ValueError(f"Unknown noise source {ncfg['source']}")
    print(f"Inventory: {len(inventory)} files; categories:",
          {c: sum(n.category == c for n in inventory) for c in sorted({n.category for n in inventory})})

    selected = split_noise(inventory, ncfg["files_per_category_per_part"], ncfg["categories"],
                           ncfg["min_duration_s"], cfg["seed"])
    final: list[NoiseFile] = []
    for n in selected:
        dst = out_dir / n.rel_path
        if not dst.is_file():
            if ncfg["source"] == "musan_hf":
                from huggingface_hub import hf_hub_download
                src = hf_hub_download(ncfg["musan_hf_repo"], n.rel_path, repo_type="dataset",
                                      revision=ncfg["musan_hf_revision"])
            else:
                src = n.path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        info = audio_info(dst)
        final.append(NoiseFile(**{**asdict(n), "path": dst.as_posix(), "duration_s": info["duration_s"],
                                  "sample_rate": info["sample_rate"]}))

    manifest = write_noise_manifest(final, noise_manifest_path(cfg))
    audit = audit_noise_separation(final)
    audit.update({
        "source": ncfg["source"],
        "hf_repo": ncfg.get("musan_hf_repo") if ncfg["source"] == "musan_hf" else None,
        "hf_revision": ncfg.get("musan_hf_revision") if ncfg["source"] == "musan_hf" else None,
        "seed": cfg["seed"],
        "per_part_counts": {part: {c: sum(1 for n in final if n.part == part and n.category == c)
                                   for c in ncfg["categories"]} for part in ("dev", "test")},
        "corpus": "MUSAN (Snyder, Chen & Povey 2015), OpenSLR 17",
    })
    audit_path = manifest.parent / "noise_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Wrote {manifest} ({len(final)} files); separation passed: {audit['passed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
