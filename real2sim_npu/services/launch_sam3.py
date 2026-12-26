"""Run the unmodified Steward SAM 3 handler on a single visible Ascend device."""
import os

from preflight import inspect_service
from service_paths import sam_checkpoint

if __name__ == "__main__":
    inspect_service("sam3")
    from steward_npu.perception.sam3_api_srv import main
    main(["--ckpt", str(sam_checkpoint), "--device-type", "npu", "--devices", "0",
          "--host", "127.0.0.1", "--port", os.getenv("SAM3_PORT", "18461"),
          "--memory-fraction", os.getenv("SAM3_MEMORY_FRACTION", "0.45")])
