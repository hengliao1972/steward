"""SAM3 interactive inference for a single-device point service."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image


class InteractiveSAM:
    """Own a predictor and one RGB feature cache. Serialize all calls in the service."""

    def __init__(self, checkpoint: Path, memory_fraction: float):
        import torch
        import torch_npu  # noqa: F401 - register the Ascend backend
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        if torch.npu.device_count() != 1:
            raise RuntimeError("Expose exactly one designated device")
        self.torch = torch
        self.device = "npu:0"
        torch.npu.set_device(0)
        torch.npu.set_per_process_memory_fraction(memory_fraction, 0)
        model = build_sam3_image_model(
            checkpoint_path=str(checkpoint),
            load_from_HF=False,
            device=self.device,
            enable_inst_interactivity=True,
        )
        self.model = model.to(self.device).eval()
        predictor = self.model.inst_interactive_predictor
        if predictor is None:
            raise RuntimeError("SAM3 interactive decoder missing")
        # Optional component cleanup uses skimage on CPU on this host.
        predictor._transforms.max_hole_area = 0.0
        predictor._transforms.max_sprinkle_area = 0.0
        self.processor = Sam3Processor(self.model, device=self.device)
        self._digest = None
        self._state = None

    def predict(self, rgb, point, box, negative=None):
        """Return all candidates on the source grid using one positive and an optional negative."""
        torch = self.torch
        with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16):
            torch.npu.set_device(0)
            digest = (rgb.shape, hashlib.sha256(rgb.tobytes()).digest())
            if digest != self._digest:
                self._state = self.processor.set_image(Image.fromarray(rgb))
                self._digest = digest
            points = [point] if negative is None else [point, negative]
            polarities = [1] if negative is None else [1, 0]
            try:
                masks, scores, _ = self.model.predict_inst(
                    self._state,
                    point_coords=np.asarray(points, dtype=np.float32),
                    point_labels=np.asarray(polarities, dtype=np.int32),
                    box=np.asarray(box, dtype=np.float32),
                    normalize_coords=True,
                    multimask_output=True,
                )
                torch.npu.synchronize()
                return np.asarray(masks), np.asarray(scores, dtype=np.float32)
            finally:
                self.model.inst_interactive_predictor.reset_predictor()
