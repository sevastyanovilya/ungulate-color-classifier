"""
Predictor utilities for ungulate species classification.

This module provides the :class:`UngulateClassifier` which loads a
pre‑trained GaussianNB model and exposes a convenient interface for
classifying images into one of three ungulate species.  The
implementation relies on simple colour statistics (mean RGB values) to
perform the classification, reflecting the synthetic training setup.

In a realistic project you could replace the feature extractor with
more sophisticated computer vision techniques (e.g. deep neural
networks or classical descriptors) and train the classifier on
annotated photographs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np
from joblib import load
from PIL import Image


class UngulateClassifier:
    """Classifier for distinguishing between deer, roe deer and musk deer.

    Parameters
    ----------
    model_path: str or pathlib.Path
        Path to the serialized joblib file produced by
        :func:`~UrFO_pet_project.src.model_training.train_classifier`.  The
        joblib archive is expected to contain a dictionary with the
        keys ``"model"`` (a scikit‑learn classifier) and
        ``"class_mapping"`` (mapping integer labels to species names).
    """

    def __init__(self, model_path: str | Path) -> None:
        model_bundle = load(model_path)
        self.model = model_bundle["model"]
        self.class_mapping: dict[int, str] = model_bundle["class_mapping"]

    @staticmethod
    def _extract_features(image_path: str | Path) -> np.ndarray:
        """Compute mean RGB values for an image.

        The image is opened using Pillow and converted to RGB mode if
        necessary.  The return value is a 1×3 numpy array suitable for
        input to scikit‑learn models.

        Parameters
        ----------
        image_path: str or pathlib.Path
            Path to the image file to process.

        Returns
        -------
        numpy.ndarray
            Array of shape (1, 3) containing mean red, green and blue
            channel intensities.
        """
        img = Image.open(image_path).convert("RGB")
        arr = np.array(img)
        mean_vals = arr.reshape(-1, 3).mean(axis=0)
        return mean_vals.reshape(1, -1)

    def predict(self, image_paths: Iterable[str | Path]) -> List[str]:
        """Predict species names for a sequence of image files.

        Parameters
        ----------
        image_paths: iterable of str or pathlib.Path
            File paths to the images to classify.

        Returns
        -------
        list of str
            Predicted species names corresponding to each input image.
        """
        preds: List[str] = []
        for path in image_paths:
            x = self._extract_features(path)
            label = int(self.model.predict(x)[0])
            preds.append(self.class_mapping.get(label, "unknown"))
        return preds