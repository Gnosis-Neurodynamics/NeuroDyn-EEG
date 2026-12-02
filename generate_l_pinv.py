"""Generate a NeuroDynEEG_202609 source projection from an aligned forward lead field."""

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np


def compute_l_pinv(lead_field, *, input_scale):
    """Return a float32 (90, 19) projection for an aligned (19, 90) forward matrix.

    Rows follow training electrode order and columns follow training AAL90 order.
    Use 'raw' for the scale of read_matched_source(), or 'training' for the
    already-scaled result of get_lead_field(). The ridge is fixed to the
    checkpoint's value of 1e-3.
    """
    lead_field = np.asarray(lead_field)
    if lead_field.shape != (19, 90):
        raise ValueError("Expected lead_field of shape (19, 90), got {}".format(lead_field.shape))
    if lead_field.dtype.kind not in "fiu" or not np.isfinite(lead_field).all():
        raise ValueError("lead_field must contain finite real numbers")
    if input_scale == "raw":
        lead_field = lead_field * 1e-3
    elif input_scale != "training":
        raise ValueError("input_scale must be 'raw' or 'training'")
    # Match RetrainWorkers.src.model_v4.compute_lead_field_pinv, as used by v6.
    lead_field = np.asarray(lead_field, dtype=np.float64)
    gram = lead_field.T @ lead_field
    pinv = np.linalg.solve(gram + 1e-3 * np.eye(90), lead_field.T).astype(np.float32)
    if not np.isfinite(pinv).all():
        raise ValueError("Nonfinite L_pinv; check the scale of the forward matrix")
    return pinv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lead-field", required=True, type=Path,
                        help="aligned (19, 90) .npy file, or .npz with key 'lead_field'")
    parser.add_argument("--input-scale", required=True, choices=("raw", "training"),
                        help="raw: multiply by 1e-3; training: use the supplied scale")
    parser.add_argument("--out", required=True, type=Path,
                        help="destination .npz file containing the 'L_pinv' array")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".npz":
        parser.error("--out must end in .npz")
    if args.lead_field.resolve() == args.out.resolve():
        parser.error("--out must differ from --lead-field")
    suffix = args.lead_field.suffix.lower()
    if suffix == ".npy":
        lead_field = np.load(str(args.lead_field), allow_pickle=False)
    elif suffix == ".npz":
        with np.load(str(args.lead_field), allow_pickle=False) as data:
            if "lead_field" not in data:
                parser.error("the input .npz must contain a 'lead_field' array")
            lead_field = data["lead_field"]
    else:
        parser.error("--lead-field must end in .npy or .npz")
    pinv = compute_l_pinv(lead_field, input_scale=args.input_scale)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(args.out.parent), delete=False) as temp:
        path = temp.name
    try:
        with open(path, "wb") as stream:
            np.savez(stream, L_pinv=pinv)
        os.replace(path, str(args.out))
    finally:
        if os.path.exists(path):
            os.remove(path)
    print("Saved {}: L_pinv {} {}".format(args.out, pinv.shape, pinv.dtype))


if __name__ == "__main__":
    main()
