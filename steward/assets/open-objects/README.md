# Open kitchen objects

English | [中文](README.zh.md)

High-detail objects from LIBERO, RoboCasa, DISCOVERSE, and EmbodiedGen in importable MJCF layout: textured visual meshes, source collision decompositions, and (for DISCOVERSE / EmbodiedGen) optional aligned `gaussians.ply`. [import.sh](import.sh) imports the LIBERO / RoboCasa ten, every importable DISCOVERSE free-body object, and every EmbodiedGen MJCF+GS object into a data root with `steward import-mjcf`; from `steward/`, run `sh assets/open-objects/import.sh var/steward` after `build-kitchen`. Set `IMPORT_DISCOVERSE=0` / `IMPORT_EMBODIEDGEN=0` to skip those blocks. Import copies the files, so the library does not depend on this directory afterwards.

## Steward workflow (import → scene → Ego task)

Tracked code under this directory:

| Path | Role |
|---|---|
| [import.sh](import.sh) | Batch `import-mjcf` for free props |
| [tools/import_fixed_mjcf.py](tools/import_fixed_mjcf.py) | Publish furniture with `root=fixed` |
| [tools/setup_libero_furniture.py](tools/setup_libero_furniture.py) | Scale + import LIBERO fridge/cabinets/stove |
| [tools/compose_scenario.py](tools/compose_scenario.py) | `compose-scene` wrapper for JSON specs |
| [tools/run_ego_task_video.py](tools/run_ego_task_video.py) | Phase-0 Ego pick/place + overview MP4 |
| [tools/gs_compose.py](tools/gs_compose.py) | Resolve `gaussians.ply` and compose at scene poses |
| [tools/dump_camera_pose.py](tools/dump_camera_pose.py) | Dump robot / free-camera pose for offline GS |
| [tools/dump_mesh_layer.py](tools/dump_mesh_layer.py) | Mesh RGB-D with GS props hidden |
| [tools/npu_hybrid_render.py](tools/npu_hybrid_render.py) | NPU 3DGS props + depth-calibrated hybrid |
| [tools/npu_scene_render.py](tools/npu_scene_render.py) | GS-only NPU scene views (debug) |
| [tools/run_hybrid.sh](tools/run_hybrid.sh) | One-shot pose → mesh dump → hybrid still |
| [tools/npu_hybrid_video.py](tools/npu_hybrid_video.py) | Batch-composite `hybrid_dump/` frames → MP4 |
| [tools/run_hybrid_task_video.sh](tools/run_hybrid_task_video.sh) | Ego mission + hybrid operation MP4 |
| [scenarios/](scenarios/) | Example scene/scenario JSON for tasks |
| [workflow.sh](workflow.sh) | One-shot: build-kitchen → import → furniture → compose |

From `steward/`:

```sh
sh assets/open-objects/workflow.sh var/steward-oo
PYTHONPATH=src MUJOCO_GL=egl .venv/bin/python \
  assets/open-objects/tools/run_ego_task_video.py \
  --root var/steward-oo --scenario oo-libero-ego --speed 8
```

`oo-libero-ego` places LIBERO furniture (fixed) behind a steward counter/table, open-objects props on surfaces, and a `steward-bot` for Ego skills. Runs and imported library copies stay under `var/` (gitignored).

Kitchen furniture meshes used by the setup tool live in [libero/furniture/](libero/furniture/) (arena-scale components). Full LIBERO arena XMLs under `libero/scenes/` stay local for vignette renders and are gitignored.

### Hybrid 3DGS appearance (task props)

DISCOVERSE / EmbodiedGen objects ship aligned `gaussians.ply`. For a composed task scene, hybrid rendering keeps MuJoCo mesh for room / furniture / robot and composites NPU-rasterised 3DGS for props that resolve a PLY under `discoverse/objects` or `embodiedgen/objects` (hyphen asset ids such as `ds-plate` map to `ds_plate/`). Camera depth is the mesh depth of the full scene, including those bound props.

Requires local object trees (gitignored; restore before use), Ascend NPU + veld `gauss_splat`, and a steward root that already imported the matching MJCF assets:

```sh
# denser GS prop layout (optional; oo-libero-ego also works)
PYTHONPATH=src .venv/bin/python assets/open-objects/tools/compose_scenario.py \
  --root var/steward-oo assets/open-objects/scenarios/oo-gs-kitchen.json

# mesh dump uses steward Python; NPU step uses VELD_PY
sh assets/open-objects/tools/run_hybrid.sh var/steward-oo oo-gs-kitchen
# outputs: var/steward-oo/runs/hybrid-oo-gs-kitchen/{hybrid.png,hybrid_compare.png,gs_layer.png}
```

Set `VELD_ROOT`, `VELD_PY`, and optionally `DOCKER=<container>` when MuJoCo EGL must run inside a container. `--skip-mismatched` drops catalogue entries whose mesh↔GS fit was marked unaligned.

**Hybrid operation video** (same sparse overview cadence as `*_operation.mp4`, with 3DGS props):

```sh
# Ego pick/place while dumping mesh+pose per frame, then NPU composite
sh assets/open-objects/tools/run_hybrid_task_video.sh var/steward-oo oo-libero-ego
# → var/steward-oo/runs/oo-libero-ego-latest/oo-libero-ego_operation.mp4       (mesh)
# → var/steward-oo/runs/oo-libero-ego-latest/oo-libero-ego_hybrid_operation.mp4 (hybrid)

# Or only the NPU pass on an existing dump:
HYBRID_DUMP=var/steward-oo/runs/oo-libero-ego-latest/hybrid_dump \
  sh assets/open-objects/tools/run_hybrid_task_video.sh var/steward-oo oo-libero-ego
```

`run_ego_task_video.py --hybrid-dump` writes `hybrid_dump/frame_*/{pose,entity_poses,mesh_*.npy}` next to the mesh frames; `npu_hybrid_video.py` composites them offline so Ascend/veld stays out of the Ego process.

## LIBERO and RoboCasa (curated ten)

| Asset name | Source | Category | Collision |
|---|---|---|---|
| `libero-white-bowl` | `libero/stable_scanned_objects/white_bowl` | bowl | 36 boxes |
| `libero-akita-black-bowl` | `libero/stable_scanned_objects/akita_black_bowl` | bowl | 40 boxes |
| `libero-plate` | `libero/stable_scanned_objects/plate` | plate | 10 boxes |
| `libero-porcelain-mug` | `libero/turbosquid_objects/porcelain_mug` | mug | 22 boxes |
| `libero-wooden-tray` | `libero/turbosquid_objects/wooden_tray` | tray | 15 boxes |
| `robocasa-kettle` | `robocasa/lightwheel/kettle/Kettle003` | kettle | 18 meshes |
| `robocasa-pot` | `robocasa/lightwheel/pot/Pot064` | pot | 40 meshes |
| `robocasa-tray` | `robocasa/lightwheel/tray/Tray002` | tray | 28 meshes |
| `robocasa-tupperware` | `robocasa/lightwheel/tupperware/Tupperware027` | box | 26 meshes |
| `robocasa-basket` | `robocasa/lightwheel/basket/Basket026` | basket | 29 meshes |

Masses and affordances are set in [import.sh](import.sh); they are estimates, not source data.

`robocasa/archives/` holds the complete RoboCasa object archives (`lightwheel.zip`, `sketchfab.zip`, `objaverse.zip`, about 2.3 GB, over 1,200 objects). They are ignored by git; `python scripts/download_open_assets.py --skip-libero` downloads them again through `HF_ENDPOINT` (default `https://hf-mirror.com`), and `--extract-robocasa` unzips them into `robocasa/<archive>/`. Import each further object's `model.xml` with `import-mjcf`. Some archive objects use features the importer rejects, such as Euler orientations or joints.

## DISCOVERSE (full normalised library)

[`discoverse/`](discoverse/) holds the normalised DISCOVERSE object set (see [`discoverse/SOURCES.txt`](discoverse/SOURCES.txt) and [`discoverse/catalog.json`](discoverse/catalog.json)):

| Kind | Count | Layout |
|---|---:|---|
| Free-body mesh MJCF (± GS) | 33 | `discoverse/objects/ds_*/object.xml` + `assets/` + optional `gaussians.ply` |
| Mesh-synthesised | 2 | `ds_banana`, `ds_table_cloth` |
| Articulated | 2 | `ds_cabinet` (drawer hinge GS), `ds_toy_cabinet` |
| Orphan GS only | 36 | `ds_gs_*`; appearance-only, `stewardImport: false` |

`import.sh` imports the free-body objects marked importable (skips banana tip-over, articulated cabinets, and all `ds_gs_*`). Each object is already a self-contained MuJoCo model with a free joint; do not feed raw DISCOVERSE `<mujocoinclude>` fragments to `import-mjcf`. The `objects/` tree is gitignored; restore it locally before import.

## EmbodiedGen (MJCF + 3DGS)

[`embodiedgen/`](embodiedgen/) holds EmbodiedGen assets that ship both `mjcf/*.xml` and `mesh/*_gs.ply` (see [`embodiedgen/SOURCES.txt`](embodiedgen/SOURCES.txt) and [`embodiedgen/catalog.json`](embodiedgen/catalog.json)). Each entry is `embodiedgen/objects/<id>/{object.xml,assets/,gaussians.ply,metadata.json}` with GS rotated Rx(+90°) from glTF Y-up into MuJoCo Z-up and bbox-fitted to the visual mesh. Stable aliases: `eg_pot`, `eg_pawn`; others are `eg_<uuid>`.

The bulk `embodiedgen/objects/` tree is about 11 GB and is gitignored (same pattern as `robocasa/archives/`). `catalog.json` and `SOURCES.txt` stay tracked. Restore objects with `build_library.py --embodiedgen-only`, then place `objects/eg_*` under `embodiedgen/objects/`.

## License

LIBERO and RoboCasa files are CC BY 4.0. Keep this attribution with any redistributed or derived asset:

- LIBERO assets: [lerobot/libero-assets](https://huggingface.co/datasets/lerobot/libero-assets), from LIBERO (Liu et al., 2023), including Google Scanned Objects and TurboSquid models.
- RoboCasa assets: [RoboCasa](https://robocasa.ai) (Nasiriany et al., 2024), downloaded from the [jianzhang96/robocasa-assets](https://huggingface.co/datasets/jianzhang96/robocasa-assets) mirror.

DISCOVERSE files are MIT. Keep this attribution with any redistributed or derived asset:

- DISCOVERSE: [discoverse-dev/DISCOVERSE](https://github.com/discoverse-dev/DISCOVERSE) (TATP-233), MIT; 3DGS snapshot [tatp/DISCOVERSE-models](https://huggingface.co/tatp/DISCOVERSE-models).
- EmbodiedGen: [HorizonRobotics/EmbodiedGenData](https://huggingface.co/datasets/HorizonRobotics/EmbodiedGenData), Apache-2.0.
