"""Kit-free X5 control and RGB-D on a single visible Ascend 910B."""
from functools import partial

from isaac_cpu import KitFree
from npu_dynamics import NpuWorld
from physx_stack import StackScene


class NpuStack(StackScene):
    def __init__(self, profile, assets, task, layout, *, device):
        from npu_view import NpuView

        def make_view(meshes, assets, saved):
            return NpuView(meshes, assets, saved, self.world.device)

        super().__init__(profile, assets, task, layout, partial(NpuWorld, device), make_view)

    def body_frames(self):
        return self.world.frames()

    def close(self):
        try:
            if hasattr(self, "view"):
                self.view.close()
        finally:
            self.world.close()


class IsaacNpu(KitFree):
    renderer = "ascend-t2-isaac-npu"

    def __init__(self, profile, assets, task, path, device=0):
        super().__init__(profile, assets, task, path, "StewardNPU", partial(NpuStack, device=device))

    def contacts(self):
        """Block contact pairs with a positive normal impulse in the final substep."""
        return self.engine.world.contacts()

    def evidence(self):
        world = self.engine.world
        view = self.engine.view.evidence()
        return dict(physics_device=str(world.device), render_device=view["device"],
                    physics_steps=int(world.host[0]), render_frames=view["frames"],
                    solver="ascendc-x5-impulses", kernel_sha256=world.digest, view=view)
