#!/usr/bin/env python
"""
Command‑line interface for the ungulate species classifier.

This script loads a pre‑trained colour‑based model and classifies one
or more images into deer, roe deer or musk deer.  The input can be a
single image file or a directory containing multiple images.  Results
are printed to the console and can optionally be saved as a CSV file.

Usage examples
--------------

Classify a single image:

.. code-block:: bash

    python scripts/predict_cli.py --input path/to/image.jpg

Classify all images in a directory and write a CSV report:

.. code-block:: bash

    python scripts/predict_cli.py --input path/to/images --output predictions.csv

The species names correspond to the synthetic mapping used during
training.  You can customise the mapping by editing the training
script or by replacing the model with your own.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import pandas as pd

try:
    # Adjust sys.path to allow imports from the src package when the
    # script is executed directly.  Without this adjustment the
    # relative import would fail unless the package is installed.
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.predictor import UngulateClassifier  # type: ignore
except Exception as exc:  # pragma: no cover
    raise RuntimeError("Failed to import UngulateClassifier. Ensure PYTHONPATH is set correctly.") from exc


def _collect_images(input_path: str) -> List[Path]:
    """Resolve an input path to a list of image files.

    If the path points to a directory, all files with common image
    extensions are returned.  Otherwise the single file is used.

    Parameters
    ----------
    input_path: str
        Path to an image file or a directory containing images.

    Returns
    -------
    list of pathlib.Path
        List of image file paths.
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input path '{input_path}' does not exist")
    if path.is_file():
        return [path]
    # Collect supported image formats from the directory.
    supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff"}
    return [p for p in sorted(path.iterdir()) if p.suffix.lower() in supported_exts and p.is_file()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify images of ungulates (deer, roe deer, musk deer)")
    parser.add_argument("--input", required=True, help="Path to an image file or directory of images to classify")
    parser.add_argument("--model", default=Path(__file__).resolve().parents[1] / "models" / "ungulate_model.joblib", help="Path to the trained model file")
    parser.add_argument("--output", help="Optional CSV output file path")
    args = parser.parse_args()

    image_paths = _collect_images(args.input)
    classifier = UngulateClassifier(args.model)
    species = classifier.predict(image_paths)
    df = pd.DataFrame({"image": [str(p) for p in image_paths], "prediction": species})
    if args.output:
        df.to_csv(args.output, index=False)
        print(f"Predictions saved to {args.output}")
    else:
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()