"""ComfyStream pipeline wrapper for scope."""

import asyncio
import json
import logging
import os
import threading
from fractions import Fraction
from typing import Any

import av
import numpy as np
import torch
from comfystream import Pipeline as ComfyStreamPipeline
from einops import rearrange

from ..interface import Pipeline, Requirements

logger = logging.getLogger(__name__)


class AsyncioEventLoopThread:
    """Helper class to run asyncio event loop in a background thread."""

    def __init__(self):
        self.loop = None
        self.thread = None
        self._started = threading.Event()

    def start(self):
        """Start the event loop thread."""
        if self.thread is not None and self.thread.is_alive():
            return

        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        self._started.wait()  # Wait for loop to be ready

    def _run_loop(self):
        """Run the event loop in the background thread."""
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self._started.set()
        self.loop.run_forever()

    def run_async(self, coro):
        """Run a coroutine in the event loop thread and wait for result."""
        if self.loop is None:
            raise RuntimeError("Event loop not started")
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return future.result()

    def stop(self):
        """Stop the event loop thread."""
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self.loop.stop)
            if self.thread is not None:
                self.thread.join(timeout=5.0)


class ComfyStreamScopePipeline(Pipeline):
    """ComfyStream integration pipeline for scope."""

    def __init__(
        self,
        cwd: str,
        workflow: dict | str,
        height: int = 512,
        width: int = 512,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        comfyui_log_level: int | None = None,
    ):
        """Initialize the ComfyStream pipeline.

        Args:
            cwd: ComfyUI workspace directory path
            workflow: Either a workflow dict or path to workflow JSON file
            height: Video frame height
            width: Video frame width
            device: Device to use (default: cuda)
            dtype: Data type for processing
            comfyui_log_level: Optional log level for ComfyUI inference
        """
        self.height = height
        self.width = width
        self.device = device if device is not None else torch.device("cuda")
        self.dtype = dtype
        self.cwd = cwd

        # Load workflow
        if isinstance(workflow, str):
            with open(workflow) as f:
                self.workflow = json.load(f)
        else:
            self.workflow = workflow

        # Start async event loop thread
        self.async_loop = AsyncioEventLoopThread()
        self.async_loop.start()

        # Change to ComfyUI workspace and keep it there
        # This is critical for ComfyUI to discover custom_nodes properly
        # Following the same approach as server_manager.py in comfystream
        original_cwd = os.getcwd()
        logger.info(f"Original working directory: {original_cwd}")
        logger.info(f"Changing to ComfyUI workspace: {cwd}")

        os.chdir(cwd)
        logger.info(f"Working directory changed to: {os.getcwd()}")
        logger.info("Keeping CWD in ComfyUI workspace for custom_nodes discovery")

        # Initialize comfystream pipeline (ComfyUI will now find custom_nodes)
        self.comfy_pipeline = ComfyStreamPipeline(
            width=width,
            height=height,
            cwd=cwd,
            comfyui_inference_log_level=comfyui_log_level,
        )

        logger.info(
            f"ComfyStream pipeline initialized with workflow from {cwd}, "
            f"resolution: {width}x{height}"
        )

        # Set initial workflow
        self.async_loop.run_async(self.comfy_pipeline.set_prompts(self.workflow))

        # State tracking
        self.is_warmed_up = False
        self._warmup_in_progress = False
        self._runner_active = False
        self.current_workflow = self.workflow.copy()

    def prepare(self, should_prepare: bool = False, **kwargs) -> Requirements | None:
        """Prepare the pipeline and handle parameter updates.

        Args:
            should_prepare: Whether to trigger preparation logic
            **kwargs: Additional parameters including:
                - prompts: Workflow updates (either full workflow or node updates)
                - workflow: New workflow to load
                - reset_cache: Whether to reset internal caches
                - node_updates: Specific node parameter updates

        Returns:
            Requirements if input frames are needed, None otherwise
        """
        try:
            # Handle cache reset
            if kwargs.get("reset_cache"):
                logger.info("Resetting ComfyStream cache")
                self.async_loop.run_async(self.comfy_pipeline.cleanup())
                # Reload workflow after cleanup
                self.async_loop.run_async(
                    self.comfy_pipeline.set_prompts(self.current_workflow)
                )
                self.is_warmed_up = False

            # Handle workflow switching
            if "workflow" in kwargs:
                new_workflow = kwargs["workflow"]
                if isinstance(new_workflow, str):
                    with open(new_workflow) as f:
                        new_workflow = json.load(f)

                logger.info("Switching to new workflow")
                self.current_workflow = new_workflow
                self.async_loop.run_async(
                    self.comfy_pipeline.set_prompts(self.current_workflow)
                )
                self.is_warmed_up = False

            # Handle node parameter updates
            elif "node_updates" in kwargs:
                node_updates = kwargs["node_updates"]
                logger.info(f"Updating workflow nodes: {node_updates}")

                # Update the workflow with new node parameters
                updated_workflow = self.current_workflow.copy()
                for node_id, params in node_updates.items():
                    if node_id in updated_workflow:
                        if "inputs" not in updated_workflow[node_id]:
                            updated_workflow[node_id]["inputs"] = {}
                        updated_workflow[node_id]["inputs"].update(params)

                self.current_workflow = updated_workflow
                self.async_loop.run_async(
                    self.comfy_pipeline.update_prompts(self.current_workflow)
                )

            # Handle prompts parameter (legacy support)
            elif "prompts" in kwargs:
                prompts = kwargs["prompts"]
                # If prompts is a full workflow dict, treat it as workflow update
                if isinstance(prompts, dict) and any(
                    isinstance(v, dict) and "class_type" in v for v in prompts.values()
                ):
                    logger.info("Updating workflow via prompts parameter")
                    self.current_workflow = prompts
                    self.async_loop.run_async(
                        self.comfy_pipeline.update_prompts(self.current_workflow)
                    )

            # Warmup if needed
            if should_prepare and not self.is_warmed_up:
                logger.info("Warming up ComfyStream pipeline")
                self._warmup_in_progress = True

                try:
                    # 1. Ensure prompt tasks exist
                    self.async_loop.run_async(
                        self.comfy_pipeline.client.ensure_prompt_tasks_running()
                    )

                    # 2. Resume execution
                    self.comfy_pipeline.client.resume()
                    self._runner_active = True

                    # 3. Get I/O capabilities
                    capabilities = self.comfy_pipeline.get_workflow_io_capabilities()
                    logger.info(f"Detected I/O capabilities: {capabilities}")

                    # 4. Warm based on capabilities
                    if capabilities.get("video", {}).get("input") or capabilities.get(
                        "video", {}
                    ).get("output"):
                        self.async_loop.run_async(self.comfy_pipeline.warm_video())

                    if capabilities.get("audio", {}).get("input") or capabilities.get(
                        "audio", {}
                    ).get("output"):
                        self.async_loop.run_async(self.comfy_pipeline.warm_audio())

                    # 5. Pause after warmup (will resume on first real frame)
                    self.comfy_pipeline.client.pause()
                    self._runner_active = False

                    self.is_warmed_up = True
                    logger.info("ComfyStream pipeline warmup complete")
                finally:
                    self._warmup_in_progress = False

            # Return input requirements if workflow needs input
            if self.comfy_pipeline.accepts_video_input():
                # ComfyStream processes frame by frame
                return Requirements(input_size=1)

            return None

        except Exception as e:
            logger.error(f"Error in ComfyStream prepare: {e}")
            raise

    def __call__(
        self, input: torch.Tensor | list[torch.Tensor] | None = None, **kwargs
    ) -> torch.Tensor:
        """Process frames through the ComfyStream workflow.

        Args:
            input: Input frames in BCTHW format (tensor) or list of THWC frames, or None
            **kwargs: Additional parameters

        Returns:
            Processed frames in THWC format, [0, 1] range
        """
        try:
            # Ensure runner is active when processing frames
            if not self._runner_active and not self._warmup_in_progress:
                self.comfy_pipeline.client.resume()
                self._runner_active = True
                logger.debug("Resumed ComfyStream client for frame processing")

            # Handle input preprocessing
            if input is not None:
                if isinstance(input, list):
                    # Input is a list of THWC frames in [0, 255] range
                    # ComfyStream expects individual frames
                    for frame_tensor in input:
                        # frame_tensor is THWC in [0, 255]
                        # Convert to HWC and normalize to [0, 1]
                        if frame_tensor.dim() == 4:  # THWC
                            frame_tensor = frame_tensor.squeeze(0)  # HWC
                        frame_np = frame_tensor.cpu().numpy().astype(np.float32) / 255.0

                        # Create av.VideoFrame
                        av_frame = av.VideoFrame.from_ndarray(
                            (frame_np * 255).astype(np.uint8), format="rgb24"
                        )
                        # Set time_base to avoid AttributeError in comfystream (1/30 = 30fps)
                        av_frame.time_base = Fraction(1, 30)

                        # Put frame into comfystream pipeline
                        self.async_loop.run_async(
                            self.comfy_pipeline.put_video_frame(av_frame)
                        )
                else:
                    # Input is BCTHW tensor in [-1, 1] range
                    # Rearrange to THWC and denormalize
                    input = rearrange(input, "B C T H W -> T H W C").squeeze(0)
                    # Convert from [-1, 1] to [0, 255]
                    input = ((input + 1.0) / 2.0 * 255.0).clamp(0, 255)

                    for i in range(input.shape[0]):
                        frame_np = input[i].cpu().numpy().astype(np.uint8)
                        av_frame = av.VideoFrame.from_ndarray(frame_np, format="rgb24")
                        # Set time_base to avoid AttributeError in comfystream
                        av_frame.time_base = Fraction(1, 30)
                        self.async_loop.run_async(
                            self.comfy_pipeline.put_video_frame(av_frame)
                        )

            # Get output from comfystream
            if self.comfy_pipeline.produces_video_output():
                av_output = self.async_loop.run_async(
                    self.comfy_pipeline.get_processed_video_frame()
                )

                # Convert av.VideoFrame to tensor
                output_np = av_output.to_ndarray(format="rgb24").astype(np.float32)
                output_tensor = torch.from_numpy(output_np).to(
                    device=self.device, dtype=self.dtype
                )

                # Normalize to [0, 1] and add time dimension
                output_tensor = (output_tensor / 255.0).unsqueeze(0)  # Add T dimension

                return output_tensor
            else:
                # If workflow doesn't produce video output, return passthrough or generated content
                # For now, return a dummy frame
                logger.warning(
                    "ComfyStream workflow doesn't produce video output, returning dummy frame"
                )
                dummy = torch.zeros(
                    (1, self.height, self.width, 3),
                    device=self.device,
                    dtype=self.dtype,
                )
                return dummy

        except Exception as e:
            logger.error(f"Error in ComfyStream __call__: {e}")
            raise

    def get_nodes_info(self) -> dict[str, Any]:
        """Get information about workflow nodes for UI generation.

        Returns:
            Dictionary with node metadata including types, inputs, constraints
        """
        try:
            nodes_info = self.async_loop.run_async(self.comfy_pipeline.get_nodes_info())
            return nodes_info
        except Exception as e:
            logger.error(f"Error getting nodes info: {e}")
            return {}

    def cleanup(self):
        """Cleanup the ComfyStream pipeline."""
        logger.info("Cleaning up ComfyStream pipeline")
        try:
            # Stop prompt execution immediately to avoid no-input logs
            if self.comfy_pipeline and self.comfy_pipeline.client:
                logger.info("Stopping ComfyStream client prompt execution")
                self.async_loop.run_async(
                    self.comfy_pipeline.client.stop_prompts_immediately()
                )
                self._runner_active = False

            # Then normal cleanup
            self.async_loop.run_async(self.comfy_pipeline.cleanup())
        except Exception as e:
            logger.error(f"Error during ComfyStream cleanup: {e}")
        finally:
            self.async_loop.stop()

    def __del__(self):
        """Destructor to ensure cleanup."""
        try:
            self.cleanup()
        except Exception:
            pass
