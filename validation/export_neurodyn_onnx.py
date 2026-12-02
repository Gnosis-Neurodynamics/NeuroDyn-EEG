"""Export a trained RetrainWorkers v6 model to a verified opset-12 ONNX file.

Pass the directory containing RetrainWorkers as --root. Use --variable-l-pinv
to produce a two-input ONNX and <model_stem>_L_pinv.npz with the checkpoint
matrix. Use a trusted training checkpoint. Older PyTorch versions load it
through Python pickle; versions with a weights-only loader use that loader.
"""
import argparse
import copy
import hashlib
import inspect
import math
import os
from pathlib import Path
import sys
import tempfile

# The training source and checkpoint can both live on a read-only share.
sys.dont_write_bytecode = True

import numpy as np
import onnx
import onnxruntime as ort
import torch
from filelock import SoftFileLock
from onnx import numpy_helper
from torch import nn
from torch.nn import functional as F


class SpectralDFT(nn.Module):
    def __init__(self, branch, samples):
        super().__init__()
        bins = min(branch.n_freq_bins, samples // 2 + 1)
        t = torch.arange(samples, dtype=torch.float64)[:, None]
        k = torch.arange(bins, dtype=torch.float64)[None, :]
        phase = (2.0 * math.pi / samples) * t * k
        self.register_buffer("cos_basis", phase.cos().float())
        self.register_buffer("sin_basis", phase.sin().float())
        self.net = branch.net
        self.proj = branch.proj

    def forward(self, eeg):
        real = eeg @ self.cos_basis
        imag = eeg @ self.sin_basis
        magnitude = torch.sqrt(real * real + imag * imag)
        return self.proj(self.net(torch.log1p(magnitude)).flatten(1))


class UnmaskedAttention(nn.Module):
    """Equivalent to the v6 sequence-first self/cross attention in eval mode."""

    def __init__(self, attn):
        super().__init__()
        self.proj_weight = attn.in_proj_weight
        self.proj_bias = attn.in_proj_bias
        self.output = attn.out_proj
        self.heads = attn.num_heads
        self.width = attn.embed_dim // self.heads

    def split_heads(self, x):
        seq, batch, _ = x.shape
        return x.reshape(seq, batch, self.heads, self.width).permute(1, 2, 0, 3)

    def forward(self, query, key, value, need_weights=False):
        wq, wk, wv = self.proj_weight.chunk(3, dim=0)
        bq, bk, bv = self.proj_bias.chunk(3, dim=0)
        q = self.split_heads(F.linear(query, wq, bq))
        k = self.split_heads(F.linear(key, wk, bk))
        v = self.split_heads(F.linear(value, wv, bv))
        scores = (q * (self.width ** -0.5)) @ k.transpose(-2, -1)
        context = torch.softmax(scores, dim=-1) @ v
        context = context.permute(2, 0, 1, 3).reshape_as(query)
        return self.output(context), None


class OrderedOutputs(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, eeg):
        outputs = self.model(eeg)
        return tuple(outputs[k] for k in self.model.pick_params)


def load_model(root, checkpoint):
    sys.path.insert(0, str(root.resolve(strict=True)))
    from RetrainWorkers.src.config_params import param_config
    from RetrainWorkers.src.model_v6 import NeuroDynNetV6

    load_options = {}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_options["weights_only"] = True
    else:
        print("Loading a trusted checkpoint with the legacy PyTorch pickle loader.", file=sys.stderr)
    state = torch.load(str(checkpoint), map_location="cpu", **load_options)
    cfg = dict(state["config"]["model"])
    if cfg.pop("kind") != "v6":
        raise ValueError("This exporter requires a RetrainWorkers v6 checkpoint.")
    weights = state["state_dict"]
    model = NeuroDynNetV6(pick_params=list(param_config),
                          lead_field_pinv=weights["L_pinv"].numpy(), **cfg)
    model.load_state_dict(weights, strict=True)
    return model.eval(), cfg["in_nodes"], cfg["T"]


def prepare_for_export(reference, dummy):
    model = copy.deepcopy(reference)
    # The input time axis is fixed. For this checkpoint 640 -> 8 equals
    # non-overlapping average pooling with kernel and stride 80.
    with torch.no_grad():
        feature_len = model.scalp_backbone(dummy).size(-1)
    kernel, remainder = divmod(feature_len, model.time_pool)
    if remainder:
        raise ValueError("Scalp feature length must divide evenly into time_pool bins.")
    model.kv_pool = nn.AvgPool1d(kernel, stride=kernel)
    model.spec_branch = SpectralDFT(model.spec_branch, dummy.size(-1))
    for block in list(model.sc_blocks) + list(model.cross_blocks):
        block.attn = UnmaskedAttention(block.attn)
    return OrderedOutputs(model).eval()


def expose_l_pinv(path, default):
    """Replace the one constant source projection with a batched ONNX MatMul."""
    proto = onnx.load(str(path))
    graph = proto.graph
    initializer, = [value for value in graph.initializer if value.name == "model.L_pinv"]
    np.testing.assert_array_equal(numpy_helper.to_array(initializer), default)
    projection, = [node for node in graph.node if initializer.name in node.input]
    if (projection.op_type != "Einsum" or list(projection.input) != [initializer.name, "eeg"]
            or {a.name: a.s for a in projection.attribute} != {"equation": b"ij,bjt->bit"}):
        raise ValueError("Unexpected v6 source projection; cannot expose its matrix safely.")
    graph.initializer.remove(initializer)
    graph.input.append(onnx.helper.make_tensor_value_info(
        "L_pinv", onnx.TensorProto.FLOAT, ["matrix_batch", *default.shape]))
    projection.op_type = "MatMul"
    projection.name = "ProjectEEGWithL_pinv"
    projection.input[0] = "L_pinv"
    del projection.attribute[:]
    digest = hashlib.sha256(np.ascontiguousarray(default, dtype="<f4").tobytes()).hexdigest()
    prop = proto.metadata_props.add()
    prop.key = "neurodyn.default_l_pinv_sha256"
    prop.value = digest
    onnx.save(proto, str(path))


@torch.no_grad()
def reference_with_matrices(reference, eeg, matrices):
    # The unmodified training model supports one matrix at a time.
    saved = reference.L_pinv.clone()
    try:
        if len(matrices) == 1:
            reference.L_pinv.copy_(matrices[0])
            return reference(eeg)
        outputs = []
        for sample, matrix in zip(eeg, matrices):
            reference.L_pinv.copy_(matrix)
            outputs.append(reference(sample.unsqueeze(0)))
        return {name: torch.cat([row[name] for row in outputs]) for name in reference.pick_params}
    finally:
        reference.L_pinv.copy_(saved)


def compare_outputs(session, feeds, expected, label):
    names = [out.name for out in session.get_outputs()]
    actual = session.run(names, feeds)
    errors = {}
    for name, value in zip(names, actual):
        target = expected[name].numpy()
        if target.shape != value.shape or not (np.isfinite(target).all() and np.isfinite(value).all()):
            raise ValueError(f"Invalid output shape or nonfinite values for {name} in {label}")
        np.testing.assert_allclose(value, target, atol=1e-5, rtol=1e-4, err_msg=f"{label}: {name}")
        errors[name] = float(np.abs(value - target).max())
    worst = max(errors, key=errors.get)
    print(f"{label} outputs={len(names)} max_abs_err={errors[worst]:.8g} ({worst})")


def verify(path, reference, channels, samples, default_npz=None):
    proto = onnx.load(str(path))
    onnx.checker.check_model(proto, full_check=True)
    assert {op.domain: op.version for op in proto.opset_import} == {"": 12}
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = torch.get_num_threads()
    session = ort.InferenceSession(str(path), sess_options=opts,
                                   providers=["CPUExecutionProvider"])
    names = reference.pick_params
    assert [out.name for out in session.get_outputs()] == names
    inputs = [(v.name, v.type, v.shape) for v in session.get_inputs()]
    required = [("eeg", "tensor(float)", ["batch_size", channels, samples])]
    if default_npz is not None:
        with np.load(default_npz, allow_pickle=False) as data:
            default = data["L_pinv"]
        if default.dtype != np.float32 or not np.isfinite(default).all():
            raise ValueError("Default L_pinv must be a finite float32 matrix.")
        np.testing.assert_array_equal(default, reference.L_pinv.numpy())
        required.append(("L_pinv", "tensor(float)", ["matrix_batch", *default.shape]))
    if inputs != required:
        raise ValueError(f"Unexpected input contract: {inputs}")
    rng = torch.Generator().manual_seed(2609)
    for batch in (1, 2):
        eeg = torch.randn(batch, channels, samples, generator=rng)
        eeg -= eeg.mean(dim=-1, keepdim=True)
        eeg -= eeg.mean(dim=-2, keepdim=True)
        eeg /= eeg.std(dim=(1, 2), keepdim=True, unbiased=False)
        with torch.no_grad():
            expected = reference(eeg)
        feeds = {"eeg": eeg.numpy()}
        if default_npz is not None:
            feeds["L_pinv"] = default[None, :, :]
        compare_outputs(session, feeds, expected, f"default, batch={batch}")
    if default_npz is not None:
        alternate = torch.flip(reference.L_pinv, dims=(0,))
        for label, matrices in [
            ("custom shared", alternate.unsqueeze(0)),
            ("per sample", torch.stack([alternate, reference.L_pinv])),
        ]:
            expected = reference_with_matrices(reference, eeg, matrices)
            compare_outputs(session, {"eeg": eeg.numpy(), "L_pinv": matrices.numpy()},
                            expected, f"{label}, batch={len(eeg)}")


def publish_pair(model, matrix, destination):
    """Serialize publication of this pair and roll back the sidecar on failure."""
    sidecar = destination.with_name(destination.stem + "_L_pinv.npz")
    with SoftFileLock(str(destination) + ".lock", timeout=30):
        previous = sidecar.read_bytes() if sidecar.exists() else None
        if previous == matrix.read_bytes():
            os.replace(model, destination)
            return
        os.replace(matrix, sidecar)
        try:
            os.replace(model, destination)
        except OSError:
            if previous is None:
                sidecar.unlink()
            else:
                matrix.write_bytes(previous)
                os.replace(matrix, sidecar)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--opset", type=int, choices=[12], default=12)
    parser.add_argument("--variable-l-pinv", action="store_true",
                        help="accept a shared or per-window matrix and save the checkpoint default as NPZ")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".onnx":
        parser.error("--out must be an .onnx file")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    reference, channels, samples = load_model(args.root, args.ckpt)
    dummy = torch.zeros(1, channels, samples)
    export_model = prepare_for_export(reference, dummy)
    names = reference.pick_params
    axes = {name: {0: "batch_size"} for name in ["eeg", *names]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as stage:
        tmp = Path(stage) / args.out.name
        export_options = {}
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_options["dynamo"] = False
        torch.onnx.export(export_model, (dummy,), str(tmp), **export_options,
                          opset_version=args.opset, input_names=["eeg"],
                          output_names=names, dynamic_axes=axes, keep_initializers_as_inputs=False)
        if args.variable_l_pinv:
            matrix = tmp.with_name(tmp.stem + "_L_pinv.npz")
            default = reference.L_pinv.detach().numpy()
            np.savez(matrix, L_pinv=default)
            expose_l_pinv(tmp, default)
            verify(tmp, reference, channels, samples, default_npz=matrix)
            publish_pair(tmp, matrix, args.out)
            print(f"Default matrix: {args.out.parent / matrix.name}")
        else:
            verify(tmp, reference, channels, samples)
            os.replace(tmp, args.out)
    print(f"Verified opset-{args.opset} model: {args.out}")


if __name__ == "__main__":
    main()
