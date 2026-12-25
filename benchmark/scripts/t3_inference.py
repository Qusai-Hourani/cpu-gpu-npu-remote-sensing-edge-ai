"""Prediction-capable runners with the checkpoint and provider settings used by T1."""

import os
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable
from unittest.mock import patch

sys.dont_write_bytecode = True

from t0_idle_gap import ROOT, SEED, setup_openvino_dlls_windows
from t3_common import CLASS_COUNTS, INT8_PATHS, model_stem, onnx_path


@dataclass
class Runner:
    infer: Callable
    to_host: Callable
    context: object
    to_device: Callable | None = None

    def logits(self, batch):
        if self.to_device is not None:
            batch = self.to_device(batch)
        return self.to_host(self.infer(batch))


def setup_backend(path):
    if path.startswith("ort_ov_"):
        with patch.dict(os.environ, {"CI": "true", "OPENVINO_TELEMETRY_OPTOUT": "1"}):
            import openvino  # Load OpenVINO before ONNX Runtime, as in T1.

            setup_openvino_dlls_windows()


def open_ort_session(path, dataset, model):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.enable_profiling = False
    if path.startswith("ort_ov_"):
        provider = "OpenVINOExecutionProvider"
        device = "NPU" if path.startswith("ort_ov_npu") else "CPU"
        providers = [(provider, {"device_type": device})]
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    else:
        provider = "CUDAExecutionProvider"
        ort.preload_dlls(directory="")
        providers = [provider]

    available = ort.get_available_providers()
    if provider not in available:
        raise RuntimeError(f"{provider} is not available. Available providers: {available}")
    filename = onnx_path(dataset, model, path in INT8_PATHS)
    session = ort.InferenceSession(str(filename), sess_options=options, providers=providers)
    session.disable_fallback()
    active = session.get_providers()
    if not active or active[0] != provider:
        raise RuntimeError(f"{provider} is not the first active provider: {active}")
    return session


def make_torch_model(dataset, model_name):
    import torch

    sys.path.insert(0, str(ROOT / "main_scripts"))
    import benchmark_train_gpu_v4_convergence_resisc45 as training

    training.set_seed(SEED)
    training.configure_torch()
    class_count = CLASS_COUNTS[dataset]
    with patch.object(training, "weights_or_none", return_value=None):
        if training.HAS_TIMM:
            create_model = training.timm.create_model

            def create_without_pretrained(*args, **kwargs):
                kwargs["pretrained"] = False
                return create_model(*args, **kwargs)

            with patch.object(training.timm, "create_model", create_without_pretrained):
                model = training.create_model(model_name, class_count)
        else:
            model = training.create_model(model_name, class_count)
    checkpoint = ROOT / "models_converged" / f"{model_stem(dataset, model_name)}.pth"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def make_runner(path, dataset, model_name):
    if not path.startswith("torch_"):
        session = open_ort_session(path, dataset, model_name)
        input_name = session.get_inputs()[0].name

        def infer(batch):
            return session.run(None, {input_name: batch})[0]

        return Runner(infer, lambda output: output, nullcontext())

    import torch

    model = make_torch_model(dataset, model_name)
    if path == "torch_cpu":
        return Runner(lambda batch: model(torch.from_numpy(batch)),
                      lambda output: output.numpy(), torch.no_grad())

    model.cuda()
    sync = torch.cuda.synchronize

    def to_device(batch):
        device_batch = torch.from_numpy(batch).to("cuda", non_blocking=True)
        sync()
        return device_batch

    def infer(batch):
        output = model(batch)
        sync()
        return output

    def to_host(output):
        host = output.to("cpu", non_blocking=True)
        sync()
        return host.numpy()

    return Runner(infer, to_host, torch.no_grad(), to_device)
