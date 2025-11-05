"""Pydantic schemas for FastAPI application."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str = Field(default="healthy")
    timestamp: str


class PromptItem(BaseModel):
    """Individual prompt with weight for blending."""

    text: str = Field(..., description="Prompt text")
    weight: float = Field(
        default=1.0, ge=0.0, description="Weight for blending (must be non-negative)"
    )


class PromptTransition(BaseModel):
    """Configuration for transitioning between prompt blends over time.

    This controls temporal interpolation - how smoothly prompts transition
    across multiple generation frames, distinct from spatial blending of
    multiple prompts within a single frame.
    """

    target_prompts: list[PromptItem] = Field(
        ..., description="Target prompt blend to interpolate to"
    )
    num_steps: int = Field(
        default=4,
        ge=0,
        description="Number of generation calls to transition over (0 = instant, 4 is default)",
    )
    temporal_interpolation_method: Literal["linear", "slerp"] = Field(
        default="linear",
        description="Method for temporal interpolation between blends across frames",
    )


class Parameters(BaseModel):
    """Parameters for WebRTC session."""

    prompts: list[PromptItem] | None = Field(
        default=None,
        description="List of prompts with weights for spatial blending within a single frame",
    )
    prompt_interpolation_method: Literal["linear", "slerp"] = Field(
        default="linear",
        description="Spatial interpolation method for blending multiple prompts: linear (weighted average) or slerp (spherical)",
    )
    transition: PromptTransition | None = Field(
        default=None,
        description="Optional transition to smoothly interpolate from current prompts to target prompts over multiple frames. "
        "When provided, the transition.target_prompts will become the new prompts after the transition completes, "
        "and this field takes precedence over the 'prompts' field for initiating the transition.",
    )
    noise_scale: float | None = Field(
        default=None, description="Noise scale (0.0-1.0)", ge=0.0, le=1.0
    )
    noise_controller: bool | None = Field(
        default=None,
        description="Enable automatic noise scale adjustment based on motion detection",
    )
    denoising_step_list: list[int] | None = Field(
        default=None, description="Denoising step list"
    )
    manage_cache: bool | None = Field(
        default=None,
        description="Enable automatic cache management for parameter updates",
    )
    reset_cache: bool | None = Field(default=None, description="Trigger a cache reset")


class WebRTCOfferRequest(BaseModel):
    """WebRTC offer request schema."""

    sdp: str = Field(..., description="Session Description Protocol offer")
    type: str = Field(..., description="SDP type (should be 'offer')")
    initialParameters: Parameters | None = Field(
        default=None, description="Initial parameters for the session"
    )


class WebRTCOfferResponse(BaseModel):
    """WebRTC offer response schema."""

    sdp: str = Field(..., description="Session Description Protocol answer")
    type: str = Field(..., description="SDP type (should be 'answer')")


class ErrorResponse(BaseModel):
    """Error response schema."""

    error: str = Field(..., description="Error message")
    detail: str = Field(None, description="Additional error details")


class HardwareInfoResponse(BaseModel):
    """Hardware information response schema."""

    vram_gb: float | None = Field(
        default=None, description="Total VRAM in GB (None if CUDA not available)"
    )


class PipelineStatusEnum(str, Enum):
    """Pipeline status enumeration."""

    NOT_LOADED = "not_loaded"
    LOADING = "loading"
    LOADED = "loaded"
    ERROR = "error"


class Quantization(str, Enum):
    """Quantization method enumeration."""

    FP8_E4M3FN = "fp8_e4m3fn"


class PipelineLoadParams(BaseModel):
    """Base class for pipeline load parameters."""

    pass


class StreamDiffusionV2LoadParams(PipelineLoadParams):
    """Load parameters for StreamDiffusion V2 pipeline."""

    height: int = Field(default=512, description="Target video height", ge=64, le=2048)
    width: int = Field(default=512, description="Target video width", ge=64, le=2048)
    seed: int = Field(default=42, description="Random seed for generation", ge=0)


class PassthroughLoadParams(PipelineLoadParams):
    """Load parameters for Passthrough pipeline."""

    pass


class VodLoadParams(PipelineLoadParams):
    """Load parameters for VOD pipeline."""

    pass


class LongLiveLoadParams(PipelineLoadParams):
    """Load parameters for LongLive pipeline."""

    height: int = Field(default=320, description="Target video height", ge=16, le=2048)
    width: int = Field(default=576, description="Target video width", ge=16, le=2048)
    seed: int = Field(default=42, description="Random seed for generation", ge=0)


class KreaRealtimeVideoLoadParams(PipelineLoadParams):
    """Load parameters for KreaRealtimeVideo pipeline."""

    height: int = Field(default=512, description="Target video height", ge=64, le=2048)
    width: int = Field(default=512, description="Target video width", ge=64, le=2048)
    seed: int = Field(default=42, description="Random seed for generation", ge=0)
    quantization: Quantization | None = Field(
        default=Quantization.FP8_E4M3FN,
        description="Quantization method to use for diffusion model. If None, no quantization is applied.",
    )


class ComfyStreamLoadParams(PipelineLoadParams):
    """Load parameters for ComfyStream pipeline."""

    cwd: str | None = Field(
        default=None,
        description="ComfyUI workspace directory path (optional - will auto-detect if not provided)",
    )
    workflow: dict | str = Field(
        ..., description="Workflow dict or path to workflow JSON file"
    )
    height: int = Field(default=512, description="Target video height", ge=64, le=2048)
    width: int = Field(default=512, description="Target video width", ge=64, le=2048)
    comfyui_log_level: int | None = Field(
        default=None, description="Optional log level for ComfyUI inference"
    )


class PipelineLoadRequest(BaseModel):
    """Pipeline load request schema."""

    pipeline_id: str = Field(
        default="streamdiffusionv2", description="ID of pipeline to load"
    )
    load_params: (
        StreamDiffusionV2LoadParams
        | PassthroughLoadParams
        | VodLoadParams
        | LongLiveLoadParams
        | KreaRealtimeVideoLoadParams
        | ComfyStreamLoadParams
        | None
    ) = Field(default=None, description="Pipeline-specific load parameters")


class PipelineStatusResponse(BaseModel):
    """Pipeline status response schema."""

    status: PipelineStatusEnum = Field(..., description="Current pipeline status")
    pipeline_id: str | None = Field(default=None, description="ID of loaded pipeline")
    load_params: dict | None = Field(
        default=None, description="Load parameters used when loading the pipeline"
    )
    error: str | None = Field(
        default=None, description="Error message if status is error"
    )


class WorkflowMetadata(BaseModel):
    """Metadata for a workflow from the API."""

    id: str = Field(..., description="Workflow ID")
    name: str = Field(..., description="Workflow name")
    description: str | None = Field(default=None, description="Workflow description")
    author: str | None = Field(default=None, description="Workflow author")
    tags: list[str] | None = Field(default=None, description="Workflow tags")


class WorkflowListResponse(BaseModel):
    """Response for listing workflows."""

    workflows: list[WorkflowMetadata] = Field(
        ..., description="List of available workflows"
    )


class WorkflowResponse(BaseModel):
    """Response for getting a specific workflow."""

    id: str = Field(..., description="Workflow ID")
    workflow: dict = Field(..., description="Workflow definition")
    metadata: WorkflowMetadata | None = Field(
        default=None, description="Workflow metadata"
    )


class NodeInputMetadata(BaseModel):
    """Metadata for a node input parameter."""

    value: str | int | float | list | None = Field(
        default=None, description="Current or default value"
    )
    type: str = Field(..., description="Input type (INT, FLOAT, STRING, combo, etc.)")
    min: int | float | None = Field(default=None, description="Minimum value")
    max: int | float | None = Field(default=None, description="Maximum value")
    widget: str | None = Field(default=None, description="Widget type")
    required: bool | None = Field(default=None, description="Whether input is required")


class NodeMetadata(BaseModel):
    """Metadata for a workflow node."""

    class_type: str = Field(..., description="Node class type")
    inputs: dict[str, NodeInputMetadata] = Field(
        default={}, description="Node input parameters"
    )


class NodesInfoResponse(BaseModel):
    """Response for getting workflow nodes information."""

    nodes: dict[str, dict[str, NodeMetadata]] = Field(
        ...,
        description="Nodes info by prompt index, then by node ID. Each node contains class_type and inputs metadata.",
    )


class NodeUpdatesRequest(BaseModel):
    """Request for updating node parameters."""

    node_updates: dict[str, dict[str, str | int | float]] = Field(
        ..., description="Node updates: {node_id: {param_name: param_value}}"
    )


class NodeUpdatesResponse(BaseModel):
    """Response for node updates."""

    success: bool = Field(..., description="Whether the update was successful")
    message: str | None = Field(default=None, description="Optional message")


class WorkflowCapabilities(BaseModel):
    """I/O capabilities for each modality."""

    input: bool = Field(..., description="Whether this modality accepts input")
    output: bool = Field(..., description="Whether this modality produces output")


class ComfyStreamStateResponse(BaseModel):
    """Response for ComfyStream pipeline state."""

    cwd: str = Field(..., description="ComfyUI workspace directory path")
    current_workflow: dict = Field(..., description="Currently loaded workflow")
    workflow_capabilities: dict[str, WorkflowCapabilities] | None = Field(
        default=None, description="Workflow I/O capabilities by modality"
    )
