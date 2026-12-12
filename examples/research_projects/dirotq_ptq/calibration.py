import contextlib
import io
import sys
import types

import torch
from gptq_codes import CaptureGPTQCodes


class CalibrationLog:
    def __init__(self, stream):
        self.stream = stream
        self.buffer = io.StringIO()

    def write(self, text):
        self.buffer.write(text)
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()

    def isatty(self):
        return self.stream.isatty()


def tree_to(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device).clone()
    if isinstance(value, dict):
        return {key: tree_to(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(tree_to(item, device) for item in value)
    return value


@torch.no_grad()
def replay(model, cache):
    device = next(model.parameters()).device
    for index, (args, kwargs) in enumerate(cache, start=1):
        model(*tree_to(args, device), **tree_to(kwargs, device))
        if len(cache) > 128 and index % 128 == 0:
            print(f"Replayed teacher states: {index}/{len(cache)}", flush=True)


class Moments:
    def __init__(self):
        self.sums = {}
        self.counts = {}
        self.hooks = []

    def attach(self, module, name, *, output=False, heads=None):
        def hook(layer, args, result):
            value = (result if output else args[0]).detach().float()
            if heads is None:
                value = value.reshape(-1, value.shape[-1])
                product = value.T @ value
            else:
                value = value.reshape(-1, heads, value.shape[-1] // heads)
                product = torch.einsum("nhd,nhe->hde", value, value)
            if name not in self.sums:
                self.sums[name] = torch.zeros_like(product)
                self.counts[name] = 0
            self.sums[name].add_(product)
            self.counts[name] += value.shape[0]

        self.hooks.append(module.register_forward_hook(hook))

    def close(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def normalized(self):
        if not self.counts or any(count == 0 for count in self.counts.values()):
            raise RuntimeError("Calibration did not observe all expected activations")
        return {name: (value / self.counts[name]).cpu() for name, value in self.sums.items()}


@torch.no_grad()
def collect_basis(model, cache, cfg, reference):
    print(f"Collecting PCA moments from {len(cache)} teacher states", flush=True)
    moments = Moments()
    for index, block in enumerate(model.transformer_blocks):
        prefix = f"layer.{index}."
        moments.attach(block.attn1.to_q, prefix + "self_attn")
        moments.attach(block.attn1.to_v, prefix + "self_attn.value", output=True, heads=cfg["dims"]["num_heads"])
        moments.attach(block.attn2.to_q, prefix + "cross_attn_q")
        moments.attach(block.attn2.to_v, prefix + "cross_attn_q.value", output=True, heads=cfg["dims"]["num_heads"])
        moments.attach(block.ff.net[0].proj, prefix + "ffn")
    try:
        replay(model, cache)
    finally:
        moments.close()
    values = moments.normalized()
    if len(values) != len(model.transformer_blocks) * 5:
        raise RuntimeError("Missing PCA calibration layers")
    del moments
    basis = {}
    for index, (name, covariance) in enumerate(values.items(), start=1):
        if covariance.ndim == 3:
            vectors, eigenvalues = reference.basis._eigh_per_head(covariance.double(), cfg["dims"]["num_heads"])
        else:
            vectors, eigenvalues = reference.basis._eigh(covariance.double())
        basis[name], basis[name + ".eigenvalues"] = vectors, eigenvalues
        if index % 10 == 0 or index == len(values):
            print(f"PCA eigendecompositions: {index}/{len(values)}", flush=True)
    # This basis is unused because the selected author preset keeps down-projection activations at 16 bits.
    for index in range(len(model.transformer_blocks)):
        basis[f"layer.{index}.ffn.down_proj"] = torch.eye(cfg["dims"]["intermediate"])
    return basis


@torch.no_grad()
def calibrate(model, cache, cfg, reference, method="gptq", packed_output=None):
    device = next(model.parameters()).device
    basis = collect_basis(model, cache, cfg, reference)
    rotations = reference.rotations.generate_rotation_matrices(cfg, device=device, seed=42)
    skip = cfg["quantization"]["skip_layers"]
    reference.quant.add_actquant(model, skip_names=skip)
    reference.adapter.assign_online_rotations(model, basis, rotations, cfg)
    reference.adapter.configure_quantizers_by_name(
        model,
        rotations["high_len_hidden"],
        rotations["high_len_head"],
        cfg,
        high_len_down=rotations["high_len_down"],
        skip_quant_layers=["ff.net.2"],
    )
    del basis, rotations
    if method == "gptq":
        print("Collecting GPTQ Hessians", flush=True)
        moments = Moments()
        names = []
        for name, module in model.named_modules():
            if isinstance(module, reference.quant.ActQuantWrapper):
                names.append(name)
                moments.attach(module, name)
        try:
            replay(model, cache)
        finally:
            moments.close()
        hessians = {name: value * 2 for name, value in moments.normalized().items()}
        if set(hessians) != set(names):
            raise RuntimeError("Missing GPTQ Hessians")
        del moments
        output = CalibrationLog(sys.stdout)
        capture = CaptureGPTQCodes(reference, model) if packed_output is not None else contextlib.nullcontext()
        with contextlib.redirect_stdout(output), capture:
            reference.gptq.gptq_quantize_weights(
                model,
                hessians,
                bits=4,
                groupsize=cfg["quantization"]["w_groupsize"],
                sym=True,
                skip_names=skip,
                damp_pct=0.01,
                block_size=128,
                num_inv_tries=3,
                device=device,
            )
        if packed_output is not None:
            capture.save(packed_output)
        log = output.buffer.getvalue()
        if "falling back" in log or "0 RTN fallback" not in log:
            raise RuntimeError("GPTQ did not complete without RTN fallback; inspect the calibration log")
    elif method == "rtn":
        reference.quant.rtn_quantize_weights(
            model, bits=4, groupsize=cfg["quantization"]["w_groupsize"], skip_names=skip
        )
    else:
        raise ValueError(f"Unsupported weight method: {method}")
    reference.fast.preconvert_rotations_to_device(model, device, next(model.parameters()).dtype)
    for module in model.modules():
        if isinstance(module, reference.quant.ActQuantWrapper):
            module.forward = types.MethodType(reference.fast._fused_forward_fast, module)
    return model
