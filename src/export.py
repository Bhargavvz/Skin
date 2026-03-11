"""
Skin Cancer Detection — ONNX & TensorRT Export
===============================================
Export the trained ensemble model to ONNX format for production
deployment, with optional TensorRT optimization for NVIDIA GPUs.

Usage:
    # Export to ONNX
    python src/export.py --config configs/config.yaml --checkpoint outputs/checkpoints/best.pt
    
    # Export to ONNX + TensorRT
    python src/export.py --config configs/config.yaml --checkpoint outputs/checkpoints/best.pt --tensorrt
    
    # Benchmark
    python src/export.py --config configs/config.yaml --checkpoint outputs/checkpoints/best.pt --benchmark
"""

import os
import sys
import time
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models import SkinCancerEnsemble


def export_to_onnx(
    model: torch.nn.Module,
    save_path: str,
    image_size: int = 384,
    opset_version: int = 17,
    dynamic_batch: bool = True,
    simplify: bool = True,
) -> str:
    """
    Export PyTorch model to ONNX format.
    
    Args:
        model: Trained PyTorch model
        save_path: Path to save the ONNX model
        image_size: Input image size
        opset_version: ONNX opset version
        dynamic_batch: Allow dynamic batch size
        simplify: Simplify the ONNX graph
        
    Returns:
        Path to the exported ONNX model
    """
    print("\n" + "=" * 60)
    print("  📦 Exporting to ONNX")
    print("=" * 60)

    model.eval()
    model_cpu = model.cpu()

    # Dummy input
    dummy_input = torch.randn(1, 3, image_size, image_size)

    # Dynamic axes for batch size
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        }

    # Export
    save_path = str(save_path)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    print(f"  Image size:   {image_size}×{image_size}")
    print(f"  Opset:        {opset_version}")
    print(f"  Dynamic batch: {dynamic_batch}")

    torch.onnx.export(
        model_cpu,
        dummy_input,
        save_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
    )

    # Verify
    try:
        import onnx
        onnx_model = onnx.load(save_path)
        onnx.checker.check_model(onnx_model)
        print(f"  ✅ ONNX model verified successfully!")
    except ImportError:
        print(f"  ⚠️  Install 'onnx' package to verify: pip install onnx")
    except Exception as e:
        print(f"  ⚠️  ONNX verification warning: {e}")

    # Simplify
    if simplify:
        try:
            import onnxsim
            print("  Simplifying ONNX graph...")
            onnx_model = onnx.load(save_path)
            simplified, check = onnxsim.simplify(onnx_model)
            if check:
                onnx.save(simplified, save_path)
                print("  ✅ ONNX model simplified!")
            else:
                print("  ⚠️  Simplification check failed, keeping original")
        except ImportError:
            print("  ℹ️  Install 'onnxsim' for graph simplification: pip install onnxsim")

    # File size
    file_size = os.path.getsize(save_path) / (1024 * 1024)
    print(f"\n  Saved to: {save_path}")
    print(f"  Size:     {file_size:.1f} MB")
    print("=" * 60)

    return save_path


def export_to_tensorrt(
    onnx_path: str,
    save_path: str,
    image_size: int = 384,
    fp16: bool = True,
    max_batch_size: int = 32,
) -> Optional[str]:
    """
    Convert ONNX model to TensorRT engine for maximum inference speed.
    
    Requires: tensorrt, torch-tensorrt, or trtexec
    
    Args:
        onnx_path: Path to ONNX model
        save_path: Path to save TensorRT engine
        image_size: Input image size
        fp16: Use FP16 precision (recommended for H100)
        max_batch_size: Maximum batch size for the engine
        
    Returns:
        Path to TensorRT engine or None if failed
    """
    print("\n" + "=" * 60)
    print("  🚀 Converting to TensorRT")
    print("=" * 60)

    # Try using trtexec (NVIDIA's command-line tool)
    trtexec_path = None
    for candidate in [
        "/usr/src/tensorrt/bin/trtexec",
        "/usr/local/bin/trtexec",
        "trtexec",
    ]:
        if os.path.exists(candidate) or os.system(f"which {candidate} > /dev/null 2>&1") == 0:
            trtexec_path = candidate
            break

    if trtexec_path:
        print(f"  Using trtexec: {trtexec_path}")
        cmd = (
            f"{trtexec_path} "
            f"--onnx={onnx_path} "
            f"--saveEngine={save_path} "
            f"--minShapes=input:1x3x{image_size}x{image_size} "
            f"--optShapes=input:8x3x{image_size}x{image_size} "
            f"--maxShapes=input:{max_batch_size}x3x{image_size}x{image_size} "
        )
        if fp16:
            cmd += "--fp16 "

        print(f"  Command: {cmd}")
        ret = os.system(cmd)

        if ret == 0 and os.path.exists(save_path):
            file_size = os.path.getsize(save_path) / (1024 * 1024)
            print(f"\n  ✅ TensorRT engine saved!")
            print(f"  Path: {save_path}")
            print(f"  Size: {file_size:.1f} MB")
            print(f"  FP16: {fp16}")
            print("=" * 60)
            return save_path

    # Try using tensorrt Python API
    try:
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, logger)

        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                for i in range(parser.num_errors):
                    print(f"  [ERROR] {parser.get_error(i)}")
                return None

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * (1 << 30))  # 4GB

        if fp16:
            config.set_flag(trt.BuilderFlag.FP16)

        # Set optimization profile for dynamic shapes
        profile = builder.create_optimization_profile()
        profile.set_shape(
            "input",
            min=(1, 3, image_size, image_size),
            opt=(8, 3, image_size, image_size),
            max=(max_batch_size, 3, image_size, image_size),
        )
        config.add_optimization_profile(profile)

        print("  Building TensorRT engine (this may take several minutes)...")
        serialized = builder.build_serialized_network(network, config)

        if serialized is None:
            print("  [ERROR] Failed to build TensorRT engine")
            return None

        with open(save_path, "wb") as f:
            f.write(serialized)

        file_size = os.path.getsize(save_path) / (1024 * 1024)
        print(f"\n  ✅ TensorRT engine saved!")
        print(f"  Path: {save_path}")
        print(f"  Size: {file_size:.1f} MB")
        print("=" * 60)
        return save_path

    except ImportError:
        print("  ⚠️  TensorRT not available.")
        print("  Install: pip install tensorrt")
        print("  Or use NVIDIA's TensorRT container.")
        print("=" * 60)
        return None


class ONNXPredictor:
    """
    ONNX Runtime inference for production deployment.
    Works without PyTorch — only needs onnxruntime.
    """

    def __init__(self, onnx_path: str, device: str = "cuda"):
        """
        Args:
            onnx_path: Path to ONNX model
            device: 'cuda' or 'cpu'
        """
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        input_shape = self.session.get_inputs()[0].shape
        print(f"[ONNX] Loaded model: {onnx_path}")
        print(f"[ONNX] Input: {self.input_name} {input_shape}")
        print(f"[ONNX] Providers: {self.session.get_providers()}")

    def predict(self, image: np.ndarray) -> np.ndarray:
        """
        Run inference on preprocessed image.
        
        Args:
            image: Preprocessed image [1, 3, H, W] as numpy float32
            
        Returns:
            Softmax probabilities [1, num_classes]
        """
        if isinstance(image, torch.Tensor):
            image = image.numpy()

        image = image.astype(np.float32)
        outputs = self.session.run([self.output_name], {self.input_name: image})
        logits = outputs[0]

        # Softmax
        exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

        return probs


def benchmark_inference(
    pytorch_model: torch.nn.Module,
    onnx_path: Optional[str],
    image_size: int = 384,
    num_iterations: int = 100,
    batch_size: int = 1,
) -> dict:
    """
    Benchmark inference speed for PyTorch vs ONNX.
    """
    print("\n" + "=" * 60)
    print("  ⏱️  Inference Benchmark")
    print("=" * 60)
    print(f"  Iterations: {num_iterations}")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {image_size}×{image_size}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy = torch.randn(batch_size, 3, image_size, image_size).to(device)
    results = {}

    # PyTorch benchmark
    pytorch_model.eval().to(device)
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = pytorch_model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.time()
    with torch.no_grad():
        for _ in range(num_iterations):
            _ = pytorch_model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    pytorch_time = (time.time() - start) / num_iterations * 1000

    results["pytorch_ms"] = pytorch_time
    print(f"\n  PyTorch:  {pytorch_time:.2f} ms/batch")

    # ONNX benchmark
    if onnx_path and os.path.exists(onnx_path):
        try:
            onnx_pred = ONNXPredictor(onnx_path, "cuda" if device.type == "cuda" else "cpu")
            dummy_np = dummy.cpu().numpy().astype(np.float32)

            # Warmup
            for _ in range(10):
                _ = onnx_pred.predict(dummy_np)

            start = time.time()
            for _ in range(num_iterations):
                _ = onnx_pred.predict(dummy_np)
            onnx_time = (time.time() - start) / num_iterations * 1000

            results["onnx_ms"] = onnx_time
            speedup = pytorch_time / onnx_time
            print(f"  ONNX:     {onnx_time:.2f} ms/batch ({speedup:.2f}× vs PyTorch)")
        except Exception as e:
            print(f"  ONNX benchmark failed: {e}")

    print("=" * 60)
    return results


def main():
    parser = argparse.ArgumentParser(description="Export Skin Cancer Model")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best.pt")
    parser.add_argument("--output-dir", type=str, default="outputs/exported")
    parser.add_argument("--tensorrt", action="store_true", help="Also convert to TensorRT")
    parser.add_argument("--benchmark", action="store_true", help="Run inference benchmark")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_size = config["data"]["image_size"]

    # Load model
    print("[Export] Loading model...")
    model = SkinCancerEnsemble(
        num_classes=config["model"]["num_classes"],
        config=config,
        pretrained=False,
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"[Export] Loaded checkpoint: {args.checkpoint}")
    print(f"[Export] From epoch: {checkpoint.get('epoch', '?')}")

    # Export to ONNX
    onnx_path = str(output_dir / "skin_cancer_model.onnx")
    export_to_onnx(
        model=model,
        save_path=onnx_path,
        image_size=image_size,
        opset_version=args.opset,
    )

    # Export to TensorRT
    trt_path = None
    if args.tensorrt:
        trt_path = str(output_dir / "skin_cancer_model.engine")
        export_to_tensorrt(
            onnx_path=onnx_path,
            save_path=trt_path,
            image_size=image_size,
            fp16=True,
        )

    # Benchmark
    if args.benchmark:
        benchmark_inference(
            pytorch_model=model,
            onnx_path=onnx_path,
            image_size=image_size,
        )

    print("\n" + "=" * 60)
    print("  ✅ Export Complete!")
    print("=" * 60)
    print(f"  ONNX:      {onnx_path}")
    if trt_path:
        print(f"  TensorRT:  {trt_path}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
