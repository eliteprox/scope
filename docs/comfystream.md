# ComfyStream Integration Guide

Scope now supports a ComfyUI-based pipeline via the ComfyStream library. The integration keeps ComfyUI assets in a separate workspace (`~/ComfyUI`), uses Scope’s artifact system to fetch model bundles, and bridges Scope’s synchronous pipeline interface to ComfyStream’s async workflow runner.

## Components

- **Optional dependency**: `comfystream` (pyproject optional-dependencies).
- **Artifacts**: `DirectDownloadArtifact` list in `scope.core.pipelines.comfystream.artifacts` downloads directly to `~/ComfyUI/models/` (converted from `docs/configs/models.yaml` and `models-ipadapter.yaml`).
- **Config**: `ComfyStreamConfig` (`pipeline_id="comfystream"`) declares `requires_models=True`, artifacts list, `comfyui_workspace` (default `~/ComfyUI`), and optional `workflow` (path or JSON string).
- **Pipeline**: `ComfyStreamPipeline` runs a dedicated asyncio loop, initializes `comfystream.pipeline.Pipeline` with the ComfyUI workspace, applies prompts, and converts between Scope tensors (`B,C,T,H,W`, RGB) and ComfyUI frames.
- **Registry**: `registry.py` conditionally registers `comfystream` when the dependency is installed.
- **PipelineManager**: loads ComfyStream when `pipeline_id="comfystream"`, passing `comfyui_workspace`, `workflow`, `height`, `width`.
- **Setup helper**: `src/scope/scripts/setup_comfystream.py` clones ComfyUI to `~/ComfyUI` and installs custom nodes via `setup_nodes.py` with `nodes-streamdiffusion.yaml`.

## Prerequisites

- GPU-capable environment (ComfyUI/ComfyStream expectation).
- Sibling repo layout assumed: `scope/` and `comfystream/` side by side.
- ComfyUI workspace lives at `~/ComfyUI` (overridable via `comfyui_workspace`).

## Installation & Setup

1. **Install deps**
   ```bash
    uv sync --group comfystream
    #UV_PYTHON=3.11 uv sync --python 3.11 --group comfystream --reinstall \
  --extra-index-url https://download.pytorch.org/whl/cu128
   ```

2. **Prepare ComfyUI workspace + nodes (first time)**
   ```bash
   UV_NO_SYNC=1 uv run python src/scope/scripts/setup_comfystream.py
   ```
   - Clones ComfyUI to `~/ComfyUI` if missing.
   - Runs `setup_nodes.py` with `nodes-streamdiffusion.yaml` to install required custom nodes.

3. **Download models (artifact-driven)**
   ```bash
   uv run download_models --pipeline comfystream
   ```
   - Uses registered artifacts (Python-defined) to place models in `~/ComfyUI/models/`.
   - To change the set, edit `src/scope/core/pipelines/comfystream/artifacts.py`.

## Runtime Usage

- **Load pipeline**: API call to `/load` with `pipeline_id: "comfystream"`, optional `load_params`:
  - `comfyui_workspace`: override workspace path
  - `workflow`: path to workflow JSON or inline JSON string
  - `height`, `width`: resolution hints
- **Set workflow/prompts**: Pass ComfyUI workflow JSON via parameters; the adapter applies prompts and warms up.
- **Input/Output**: Expects video tensors `B,C,T,H,W` (RGB). Returns `B,C,T,H,W` with `B=1`, `T=1` after processing through ComfyUI.

## Notes & Constraints

- Models and custom nodes stay isolated in `~/ComfyUI`; Scope’s `models/` directory is untouched.
- The pipeline currently processes a single batch element and time step (uses the first batch; outputs `T=1`).
- Ensure `comfystream` dependency is installed; otherwise, registration is skipped.
- Workspace/config paths assume the `comfystream` repo is adjacent to `scope`. Adjust paths if your layout differs.
