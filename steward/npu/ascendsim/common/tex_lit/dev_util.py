# dev_util.py - device-portability helpers for the original (unfused) torch renderer.
#
# Contract: on cuda and on cpu every helper returns exactly what the unpatched code
# did, so numerics on those devices are bitwise unchanged. Only device.type == "npu"
# takes a different path. If a GPU verify moves after this patch, a branch is missing.
import torch


def _dev_kind(x):
    """device type of a tensor, a device, or a device string."""
    d = getattr(x, "device", x)
    return torch.device(d).type


def default_device():
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            return "npu"
    except Exception:
        pass
    return "cuda" if torch.cuda.is_available() else "cpu"


def sync_device(x):
    k = _dev_kind(x)
    if k == "cuda":
        torch.cuda.synchronize()
    elif k == "npu":
        torch.npu.synchronize()


def geom_dtype(dev):
    """dtype for geometry (vertices, poses, extrinsics, camera-frame maths).

    Ascend has no float64 compute: aclnnBatchMatMul, aclnnMatmul, aclnnSort and
    aclnnLinalgVectorNorm all raise AclNN_Parameter_Error(EZ1001) on DT_DOUBLE, and
    .to(torch.float64) silently downcasts with a warning instead of failing. So the
    geometry pass runs in float32 there. cuda and cpu keep float64.
    """
    return torch.float32 if _dev_kind(dev) == "npu" else torch.float64


def round_u8_scale(t):
    """round(clip(t, 0, 1) * 255), which must be done in float64.

    In float32, 0.9 * 255 lands exactly on 229.5 and rounds to 230, shifting a whole
    wall's shade by one level against the float64 reference. On npu that one tiny
    reduction is done on the cpu in float64 and the result is sent back to the device
    -- the precision is kept, it is not lowered.
    """
    if _dev_kind(t) == "npu":
        return torch.round(t.detach().to("cpu", torch.float64).clamp(0, 1) * 255).to(t.device)
    return torch.round(t.clamp(0, 1).to(torch.float64) * 255)
