import importlib
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from dirotq_plugin.runtime import DiRotQLinear, replace_module


REFERENCE_COMMIT = "0480cc4a498f6664ce7ddaf5a3154f3ac7ff2321"


def load_reference(directory):
    directory = Path(directory).resolve()
    commit = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
    if commit != REFERENCE_COMMIT:
        raise ValueError(f"Expected author commit {REFERENCE_COMMIT}, got {commit}")
    if subprocess.check_output(["git", "-C", str(directory), "diff", "HEAD", "--"], text=True):
        raise ValueError("Author checkout has tracked modifications")
    if "utils.quant_utils" in sys.modules and not Path(sys.modules["utils.quant_utils"].__file__).is_relative_to(
        directory
    ):
        raise RuntimeError("Author tools must run in a separate process: utils module collision")
    sys.path.insert(0, str(directory))
    quant = importlib.import_module("utils.quant_utils")
    gptq = importlib.import_module("utils.gptq_utils")
    fast = importlib.import_module("dirotq_fused_unrotation_fast")
    rotations = importlib.import_module("gen_rotation")
    spec = importlib.util.spec_from_file_location(
        "dirotq_reference_pixart", directory / "models/pixart-sigma/model_utils.py"
    )
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    basis_spec = importlib.util.spec_from_file_location(
        "dirotq_reference_basis", directory / "models/pixart-sigma/basis_utils.py"
    )
    basis = importlib.util.module_from_spec(basis_spec)
    basis_spec.loader.exec_module(basis)
    return SimpleNamespace(
        quant=quant,
        gptq=gptq,
        fast=fast,
        rotations=rotations,
        adapter=adapter,
        basis=basis,
        directory=directory,
        commit=commit,
    )


def convert_reference(model, reference):
    modules = list(model.named_modules())
    converted = []
    for name, layer in modules:
        if not isinstance(layer, reference.quant.ActQuantWrapper):
            continue
        if layer.quantizer.quant_dtype != "int" or layer.quantizer.clip_ratio != 1.0:
            raise ValueError("First plugin version supports unclipped INT quantization only")
        if layer.use_hadamard or layer.perm_idx is not None:
            raise ValueError("First plugin version supports dense and per-head PCA rotations only")
        rotation = layer.rotation if layer.rotation is not None else layer.rotation_per_head
        if layer.quantizer.bits < 16 and rotation is not None and not getattr(layer, "_unrot_fused", False):
            raise ValueError(f"Weights have not been converted to the rotated basis: {name}")
        if layer.quantizer.bits == 16:
            rotation = None
        replacement = DiRotQLinear(
            layer.module,
            rotation,
            bits=layer.quantizer.bits,
            group_size=layer.quantizer.groupsize,
            high_channels=layer.quantizer.high_bits_length,
            symmetric=layer.quantizer.sym,
        )
        replace_module(model, name, replacement)
        converted.append(name)
    if not converted:
        raise ValueError("No reference layers found")
    return converted
