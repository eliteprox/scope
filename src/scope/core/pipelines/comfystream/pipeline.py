import asyncio
import fractions
import json
import logging
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import av
import numpy as np
import torch

from comfystream import tensor_cache

from scope.core.pipelines.interface import Pipeline, Requirements

from .schema import ComfyStreamConfig

if TYPE_CHECKING:
    from scope.core.pipelines.schema import BasePipelineConfig

logger = logging.getLogger(__name__)


def _start_event_loop() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    return loop


class ComfyStreamPipeline(Pipeline):
    """Adapter that wraps comfystream's async Pipeline for scope."""

    @classmethod
    def get_config_class(cls) -> type["BasePipelineConfig"]:
        return ComfyStreamConfig

    def __init__(
        self,
        comfyui_workspace: str | None = None,
        workflow: str | None = None,
        height: int = 512,
        width: int = 512,
        **kwargs,
    ):
        self.height = height
        self.width = width
        self.comfyui_workspace = (
            comfyui_workspace if comfyui_workspace else str(Path.home() / "ComfyUI")
        )
        self.workflow = workflow

        self._loop = _start_event_loop()
        self._pipeline = None
        self._init_lock = threading.Lock()
        self._last_workflow_prompt = None

    def _run_async(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def _ensure_pipeline(self):
        if self._pipeline is not None:
            return

        with self._init_lock:
            if self._pipeline is not None:
                return

            # Set COMFYUI_CWD and COMFYUI_WORKSPACE env vars before initializing
            # Some custom nodes check these environment variables directly
            os.environ["COMFYUI_CWD"] = self.comfyui_workspace
            os.environ["COMFYUI_WORKSPACE"] = self.comfyui_workspace

            async def _create():
                from comfystream.pipeline import Pipeline as CS_Pipeline

                pipeline = CS_Pipeline(
                    width=self.width,
                    height=self.height,
                    auto_warmup=False,
                    bootstrap_default_prompt=True,
                    cwd=self.comfyui_workspace,
                )
                await pipeline.initialize()
                return pipeline

            # Use a local variable so self._pipeline stays None until fully ready.
            # This prevents the pipeline from getting stuck in INITIALIZING if
            # apply_prompts fails - the next call will retry from scratch.
            pipeline = self._run_async(_create())

            # Load workflow - use provided workflow or default inverted-color workflow
            if self.workflow:
                try:
                    prompts = json.loads(self.workflow)
                except json.JSONDecodeError:
                    with open(self.workflow, encoding="utf-8") as f:
                        prompts = json.load(f)
            else:
                # Use default inverted-color workflow for easy visual verification
                # LoadTensor -> ImageInvert -> SaveTensor
                prompts = {
                    "1": {
                        "inputs": {"images": ["3", 0]},
                        "class_type": "SaveTensor",
                        "_meta": {"title": "SaveTensor"},
                    },
                    "2": {
                        "inputs": {},
                        "class_type": "LoadTensor",
                        "_meta": {"title": "LoadTensor"},
                    },
                    "3": {
                        "inputs": {"image": ["2", 0]},
                        "class_type": "ImageInvert",
                        "_meta": {"title": "Invert Image"},
                    },
                }
                logger.info("Using default inverted-color workflow")

            self._run_async(pipeline.apply_prompts(prompts, skip_warmup=False))

            # Verify workflow capabilities are detected correctly
            io_caps = pipeline.get_workflow_io_capabilities()
            if not io_caps["video"]["input"]:
                raise RuntimeError(
                    f"Workflow does not have video input capability. "
                    f"Ensure workflow has a LoadTensor node. Capabilities: {io_caps}"
                )
            # Note: Don't start streaming here - it will be started in __call__()
            # when frames are ready. Starting early causes LoadTensor timeouts.

            # Only assign after everything succeeds
            self._pipeline = pipeline

    def prepare(self, **kwargs) -> Requirements:
        """Apply workflow if provided.

        Note: The 'prompts' parameter from scope is text prompts (list[PromptItem])
        for diffusion conditioning. ComfyStream workflows are different - they are
        ComfyUI node graphs. Use 'workflow_prompt' for runtime workflow updates.
        Text prompts from scope are NOT applicable to comfystream.
        """
        self._ensure_pipeline()

        # Handle ComfyUI workflow updates (different from scope's text prompts)
        # workflow_prompt should be a ComfyUI workflow dict, not text prompts
        workflow_prompt = kwargs.get("workflow_prompt")
        if workflow_prompt is not None and workflow_prompt != self._last_workflow_prompt:
            logger.info("Applying workflow_prompt update")
            self._run_async(
                self._pipeline.apply_prompts(workflow_prompt, skip_warmup=False)
            )
            self._last_workflow_prompt = workflow_prompt

            # Verify workflow capabilities are detected correctly
            io_caps = self._pipeline.get_workflow_io_capabilities()
            if not io_caps["video"]["input"]:
                raise RuntimeError(
                    f"Workflow does not have video input capability. "
                    f"Ensure workflow has a LoadTensor node. Capabilities: {io_caps}"
                )
            # Note: Don't start streaming here - it will be started in __call__()
            # when frames are ready. Starting early causes LoadTensor timeouts.

        return Requirements(input_size=1)

    def __call__(
        self,
        video: torch.Tensor | list[torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if video is None:
            raise ValueError("Input 'video' is required for ComfyStreamPipeline")

        self._ensure_pipeline()

        # Handle input format from frame_processor:
        # - list[torch.Tensor] where each tensor is (1, H, W, C) uint8 [0-255]
        # ComfyStream expects av.VideoFrame which needs HWC uint8 format
        frame_list = []

        if isinstance(video, list):
            # Input is list of tensors, each (T=1, H, W, C) uint8
            for idx, frame_tensor in enumerate(video):
                # Remove the T=1 dimension to get (H, W, C)
                if frame_tensor.dim() == 4:
                    frame_tensor = frame_tensor.squeeze(0)  # (H, W, C)

                # Convert to uint8 numpy for av.VideoFrame
                np_frame = frame_tensor.cpu().numpy().astype(np.uint8)
                av_frame = av.VideoFrame.from_ndarray(np_frame, format="rgb24")
                # Set timing info required by comfystream
                av_frame.pts = idx
                av_frame.time_base = fractions.Fraction(1, 30)  # Assume 30fps
                frame_list.append(av_frame)
        else:
            # Handle pre-stacked tensor (B, C, T, H, W) format
            video_tensor = video
            if video_tensor.dim() != 5:
                raise ValueError(
                    "Expected video tensor with shape (B, C, T, H, W) for ComfyStreamPipeline"
                )

            batch, channels, timesteps, height, width = video_tensor.shape
            if channels != 3:
                raise ValueError("ComfyStreamPipeline only supports RGB input (C=3)")

            # Take first batch and reshape to T H W C
            video_tensor = video_tensor[0].permute(1, 2, 3, 0)  # T H W C

            for idx, frame in enumerate(video_tensor):
                np_frame = (frame.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
                av_frame = av.VideoFrame.from_ndarray(np_frame, format="rgb24")
                # Set timing info required by comfystream
                av_frame.pts = idx
                av_frame.time_base = fractions.Fraction(1, 30)  # Assume 30fps
                frame_list.append(av_frame)

        async def _process():
            # Check if the pipeline has been initialized with a workflow
            # start_streaming() requires the pipeline to be in READY state (after apply_prompts)
            if not self._pipeline.state_manager.can_stream():
                raise RuntimeError(
                    f"ComfyStream pipeline cannot process frames: no workflow loaded. "
                    f"Current state: {self._pipeline.state.name}. "
                    f"Please load a ComfyUI workflow first."
                )

            # Debug: Check if video input is accepted
            accepts_video = self._pipeline.accepts_video_input()
            if not accepts_video:
                io_caps = self._pipeline.get_workflow_io_capabilities()
                raise RuntimeError(
                    f"Workflow does not accept video input. "
                    f"accepts_video_input()={accepts_video}, capabilities={io_caps}"
                )

            logger.debug(f"ComfyStreamPipeline: putting {len(frame_list)} frame(s)")

            # Put the first frame before starting streaming to avoid LoadTensor timeout
            if frame_list:
                logger.info(
                    "ComfyStreamPipeline enqueue first frame (in_q=%s, out_q=%s)",
                    tensor_cache.image_inputs.qsize(),
                    tensor_cache.image_outputs.qsize(),
                )
                await self._pipeline.put_video_frame(frame_list[0])

            # Start streaming now that a frame is available for the runner to process
            # This transitions the pipeline to STREAMING state if not already
            if not self._pipeline.are_prompts_running():
                logger.info("ComfyStreamPipeline starting streaming")
                await self._pipeline.start_streaming()

            # Put any remaining frames
            for frame in frame_list[1:]:
                await self._pipeline.put_video_frame(frame)

            logger.debug("ComfyStreamPipeline: waiting for processed frame")
            processed = await self._pipeline.get_processed_video_frame()
            logger.info(
                "ComfyStreamPipeline processed frame %sx%s (in_q=%s, out_q=%s)",
                processed.width,
                processed.height,
                tensor_cache.image_inputs.qsize(),
                tensor_cache.image_outputs.qsize(),
            )
            return processed

        processed_frame = self._run_async(_process())

        output_tensor = torch.from_numpy(processed_frame.to_ndarray(format="rgb24")).to(
            dtype=torch.float32
        )
        output_tensor = output_tensor / 255.0
        # Output shape: T H W C where T = number of output frames (typically 1)
        # Return in scope's expected format: (T, H, W, C) float [0, 1]
        return output_tensor.unsqueeze(
            0
        )  # (1, H, W, C) -> matches postprocess_chunk expectation
