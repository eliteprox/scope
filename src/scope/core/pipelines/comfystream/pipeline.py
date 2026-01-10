import asyncio
import json
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import av
import numpy as np
import torch

from scope.core.pipelines.interface import Pipeline, Requirements

from .schema import ComfyStreamConfig

if TYPE_CHECKING:
    from scope.core.pipelines.schema import BasePipelineConfig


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

    def _run_async(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def _ensure_pipeline(self):
        if self._pipeline is not None:
            return

        with self._init_lock:
            if self._pipeline is not None:
                return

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

            self._pipeline = self._run_async(_create())

            if self.workflow:
                try:
                    prompts = json.loads(self.workflow)
                except json.JSONDecodeError:
                    with open(self.workflow, encoding="utf-8") as f:
                        prompts = json.load(f)
                self._run_async(
                    self._pipeline.apply_prompts(prompts, skip_warmup=False)
                )

    def prepare(self, **kwargs) -> Requirements:
        """Apply workflow/prompts if provided."""
        self._ensure_pipeline()

        prompts = kwargs.get("prompts")
        if prompts is not None:
            self._run_async(self._pipeline.apply_prompts(prompts, skip_warmup=False))

        return Requirements(input_size=1)

    def __call__(
        self,
        video: torch.Tensor | list[torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if video is None:
            raise ValueError("Input 'video' is required for ComfyStreamPipeline")

        self._ensure_pipeline()

        if isinstance(video, list):
            video_tensor = torch.stack(video, dim=0)
        else:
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

        frame_list = []
        for frame in video_tensor:
            np_frame = (frame.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
            av_frame = av.VideoFrame.from_ndarray(np_frame, format="rgb24")
            frame_list.append(av_frame)

        async def _process():
            for frame in frame_list:
                await self._pipeline.put_video_frame(frame)
            processed = await self._pipeline.get_processed_video_frame()
            return processed

        processed_frame = self._run_async(_process())

        output_tensor = torch.from_numpy(processed_frame.to_ndarray(format="rgb24")).to(
            dtype=torch.float32
        )
        output_tensor = output_tensor / 255.0
        # Output shape: B C T H W with B=1, T=1
        output_tensor = output_tensor.permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
        return output_tensor
