from pathlib import Path
from typing import ClassVar

from pydantic import Field

from scope.core.pipelines.base_schema import BasePipelineConfig, ModeDefaults

from .artifacts import COMFYSTREAM_ARTIFACTS


class ComfyStreamConfig(BasePipelineConfig):
    pipeline_id: ClassVar[str] = "comfystream"
    pipeline_name: ClassVar[str] = "ComfyStream"
    pipeline_description: ClassVar[str] = "ComfyUI workflow-based video processing"
    requires_models: ClassVar[bool] = True

    # ComfyStream uses ComfyUI workflows, not text prompts
    supports_prompts: ClassVar[bool] = False

    # Model artifacts
    artifacts: ClassVar[list] = COMFYSTREAM_ARTIFACTS

    # Config fields
    comfyui_workspace: str = Field(
        default=str(Path.home() / "ComfyUI"),
        description="Path to ComfyUI workspace (models and custom_nodes).",
    )
    workflow: str | None = Field(
        default=None,
        description="Optional workflow JSON path or inline JSON string.",
    )

    # Video-only for now
    modes: ClassVar[dict[str, ModeDefaults]] = {"video": ModeDefaults(default=True)}
