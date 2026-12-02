"""CPU inference for fixed and variable lead-field NeuroDynEEG ONNX models."""

import hashlib
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort


CHANNELS = (
    "FP1", "FP2", "FZ", "F3", "F4", "F7", "F8", "CZ", "C3", "C4",
    "PZ", "P3", "P4", "T3", "T4", "T5", "T6", "O1", "O2",
)


def _matrix_input(value, batch_size):
    if isinstance(value, (str, os.PathLike)):
        path = Path(value)
        if path.suffix.lower() != ".npz":
            raise ValueError("Supply a .npz with key L_pinv or pass a NumPy array")
        with np.load(str(path), allow_pickle=False) as archive:
            if "L_pinv" not in archive.files:
                raise ValueError("Missing L_pinv in {}".format(path))
            value = archive["L_pinv"]
    matrix = np.asarray(value)
    if matrix.ndim == 2:
        matrix = matrix[None, :, :]
    if (matrix.ndim != 3 or matrix.shape[1:] != (90, 19)
            or matrix.shape[0] not in (1, batch_size)):
        raise ValueError("L_pinv must have shape (90, 19), (1, 90, 19), or (batch, 90, 19)")
    if matrix.dtype.kind not in "fiu":
        raise ValueError("L_pinv must contain real numbers")
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("L_pinv contains NaN or infinity")
    return matrix


class NeuroDynEEG:
    """Load the ONNX session once and reuse it across recordings."""

    def __init__(self, model_path):
        path = Path(model_path)
        self.session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        self.output_names = [output.name for output in self.session.get_outputs()]
        self.variable_l_pinv = "L_pinv" in [item.name for item in self.session.get_inputs()]
        self.default_matrix_path = path.resolve().with_name(path.stem + "_L_pinv.npz")
        self._default_matrix = None

    def _load_default_matrix(self):
        if self._default_matrix is None:
            matrix = _matrix_input(self.default_matrix_path, 1)
            metadata = self.session.get_modelmeta().custom_metadata_map
            expected = metadata["neurodyn.default_l_pinv_sha256"]
            digest = hashlib.sha256(matrix.astype("<f4", copy=False).tobytes()).hexdigest()
            if digest != expected:
                raise ValueError("Default L_pinv differs from the checkpoint. "
                                 "Use the matching sidecar or pass l_pinv explicitly.")
            self._default_matrix = matrix
        return self._default_matrix

    def predict(self, eeg, *, preprocessed=False, l_pinv=None):
        """Predict 14 named arrays, retaining the batch axis for a single window.

        Pass one (19, 1280) window or a (batch, 19, 1280) array in CHANNELS order
        at 256 Hz. By default, supply EEG in microvolts. Set preprocessed=True
        for model-ready EEG that already has the training centering and z-score.
        For a variable-L model, omit l_pinv to use its checkpoint matrix. Pass a
        .npz path (key L_pinv) or an array to override it for this call only.
        A shared (90, 19) matrix broadcasts. A (batch, 90, 19) array selects a
        different projection for each window in the same order as eeg.
        """
        x = np.asarray(eeg, dtype=np.float32)
        if x.ndim == 2:
            x = x[None, :, :]
        if x.ndim != 3 or x.shape[1:] != (19, 1280) or len(x) == 0:
            raise ValueError("Expected nonempty EEG of shape (19, 1280) or (batch, 19, 1280)")
        if not np.isfinite(x).all():
            raise ValueError("EEG contains NaN or infinity")
        if not preprocessed:
            x = x - x.mean(axis=-1, keepdims=True)
            x = x - x.mean(axis=-2, keepdims=True)
            mean = x.mean(axis=(1, 2), keepdims=True)
            std = x.std(axis=(1, 2), keepdims=True)
            x = (x - mean) / np.maximum(std, 1e-6)
        feeds = {"eeg": np.ascontiguousarray(x)}
        if self.variable_l_pinv:
            feeds["L_pinv"] = (self._load_default_matrix() if l_pinv is None
                               else _matrix_input(l_pinv, len(x)))
        elif l_pinv is not None:
            raise ValueError("This ONNX has a fixed L_pinv. Load the variable-L ONNX to override it.")
        values = self.session.run(self.output_names, feeds)
        return dict(zip(self.output_names, values))
