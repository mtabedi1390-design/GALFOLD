"""GeoLift-HVAE-PR configs."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GeoLiftConfig:
    image_size: int = 32
    grid: int = 16
    target_grid: int = 32
    width: int = 48
    latent_channels: int = 16
    coarse: int = 4
    fine: int = 8
    pair_layers: int = 2
    recycling_iterations: int = 2
    n_bands: int = 4
    half_extent: float = 16.13
    extra_per_node: int = 8
    n_galaxies: int = 600

    # training
    lr: float = 3e-4
    weight_decay: float = 1e-5
    batch_size: int = 4
    epochs: int = 3
    seed: int = 20261228
    max_files: int = 0  # 0 = all
    use_teacher: bool = True
    use_sample: bool = False
    teacher_epochs: int = 1        # curriculum stage A (teacher-assisted)
    distill_epochs: int = 1        # curriculum stage B (student distillation)
    amp: bool = True               # fp16 autocast on CUDA (fp32 for all mass arithmetic)
    grad_clip: float = 5.0
    one_cycle: bool = False
    surrogate_teacher: bool = True # voxel-surrogate Teacher when no particles exist (labelled)
    checkpoint_every_s: float = 300.0  # wall-clock cadence of recovery checkpoints
    max_supervised_split_level: int = 6  # particles resolve <= 64^3 cells (TNG50 sampling)
    prefetch_teacher: bool = True   # overlap CPU Teacher states of the next batch with the GPU step
    # recompute reasoner/decoder intermediates in backward instead of keeping them:
    # the production profile's activations do not fit a 16 GB device otherwise
    activation_checkpointing: bool = False
    grad_accum: int = 1               # micro-batches per optimiser step (set by the GPU batch fit)

    # loss weights
    w_nll: float = 1.0
    w_logmass: float = 1.0
    w_kl: float = 0.01
    kl_anneal_epochs: float = 2.0
    w_view: float = 0.5
    w_teacher: float = 0.3
    w_hier: float = 0.5
    w_distill: float = 0.5
    w_refiner: float = 0.5
    w_resid_stab: float = 0.05

    # misc
    device: str = "cpu"
    log_every: int = 20

    def model_kwargs(self) -> dict:
        return dict(image_size=self.image_size, grid=self.grid,
                    width=self.width, latent_channels=self.latent_channels,
                    coarse=self.coarse, fine=self.fine,
                    target_grid=self.target_grid, half_extent=self.half_extent,
                    recycling_iterations=self.recycling_iterations,
                    pair_layers=self.pair_layers, n_bands=self.n_bands,
                    extra_per_node=self.extra_per_node)


def smoke_config() -> GeoLiftConfig:
    """Tiny config for CI (seconds on CPU)."""
    return GeoLiftConfig(grid=8, image_size=16, target_grid=16, width=16, latent_channels=8,
                          pair_layers=1, recycling_iterations=1, batch_size=2,
                          epochs=2, max_files=8, use_sample=False, teacher_epochs=1, distill_epochs=0,
                          amp=False)


def cpu_small() -> GeoLiftConfig:
    """CPU training config (hours-bounded)."""
    return GeoLiftConfig(grid=16, image_size=32, target_grid=32, width=32, latent_channels=12,
                          pair_layers=2, recycling_iterations=1, batch_size=4,
                          epochs=6, teacher_epochs=2, distill_epochs=2, amp=False)


def kaggle_gpu(n_galaxies: int = 2000, epochs: int = 30) -> GeoLiftConfig:
    """Kaggle T4 config (measured on the remote kernel; see the evidence report)."""
    return GeoLiftConfig(grid=32, image_size=64, target_grid=64, width=96, latent_channels=32,
                         pair_layers=4, recycling_iterations=2, batch_size=16, epochs=epochs,
                         teacher_epochs=3, distill_epochs=3, amp=True, n_galaxies=n_galaxies,
                         lr=4e-4, one_cycle=True, use_sample=True, max_supervised_split_level=32,
                         activation_checkpointing=True)
