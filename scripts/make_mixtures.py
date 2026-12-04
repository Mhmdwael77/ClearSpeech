"""Generate clean + noisy (20/10/0 dB) conditions with full mixture metadata.

Dev utterances are mixed only with dev noise files and test utterances only with test
noise files. Output: data/mixtures/<lang>_<part>/*.wav and data/mixtures/mixtures_<lang>_<part>.csv

Usage:  python scripts/make_mixtures.py --languages en ar --parts dev test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, manifest_path, mixture_manifest_path, noise_manifest_path  # noqa: E402
from src.dataset import read_manifest  # noqa: E402
from src.mixing import generate_mixtures, write_mixture_manifest  # noqa: E402
from src.noise import read_noise_manifest  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/clearspeech.yaml")
    p.add_argument("--languages", nargs="+", default=["en", "ar"])
    p.add_argument("--parts", nargs="+", default=["dev", "test"])
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args(argv)
    cfg = load_config(a.config, a.set)
    mcfg = cfg["mixing"]
    for language in a.languages:
        for part in a.parts:
            utts = read_manifest(manifest_path(cfg, language, part))
            noises = read_noise_manifest(noise_manifest_path(cfg), part=part)
            out_dir = Path(cfg["paths"]["mixtures"]) / f"{language}_{part}"
            recs = generate_mixtures(utts, noises, mcfg["snrs_db"], out_dir, part, cfg["seed"],
                                     mcfg["peak_limit"], mcfg["snr_tolerance_db"])
            path = write_mixture_manifest(recs, mixture_manifest_path(cfg, language, part))
            noisy = [r for r in recs if r.snr_db is not None]
            err = np.array([r.achieved_snr_db - r.snr_db for r in noisy])
            print(f"[{language}/{part}] {len(utts)} utterances -> {len(recs)} conditions; "
                  f"max |SNR error| = {np.abs(err).max():.2e} dB; rescaled to avoid clipping: "
                  f"{sum(r.clip_scale < 1 for r in noisy)}; looped noise: {sum(bool(r.noise_looped) for r in noisy)}; "
                  f"-> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
