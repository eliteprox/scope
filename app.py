import argparse
import asyncio
import logging
import os
import subprocess
import sys
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import torch
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from download_models import download_models
from lib.models_config import get_models_dir, models_are_downloaded
from lib.pipeline_manager import PipelineManager
from lib.schema import (
    ComfyStreamStateResponse,
    HardwareInfoResponse,
    HealthResponse,
    NodeUpdatesRequest,
    NodeUpdatesResponse,
    PipelineLoadRequest,
    PipelineStatusResponse,
    WebRTCOfferRequest,
    WebRTCOfferResponse,
    WorkflowCapabilities,
)
from lib.webrtc import WebRTCManager


class STUNErrorFilter(logging.Filter):
    """Filter to suppress STUN/TURN connection errors that are not critical."""

    def filter(self, record):
        # Suppress STUN  exeception that occurrs always during the stream restart
        if "Task exception was never retrieved" in record.getMessage():
            return False
        return True


logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

# Add the filter to suppress STUN/TURN errors
stun_filter = STUNErrorFilter()
logging.getLogger("asyncio").addFilter(stun_filter)

# Set INFO level for your app modules
logging.getLogger("app").setLevel(logging.INFO)
logging.getLogger("lib").setLevel(logging.INFO)
logging.getLogger("pipelines").setLevel(logging.INFO)

# Add ComfyStream timeout filter if comfystream is available
try:
    from comfystream.exceptions import ComfyStreamTimeoutFilter
    logging.getLogger("comfy.cmd.execution").addFilter(ComfyStreamTimeoutFilter())
except ImportError:
    pass  # ComfyStream not installed

# Enable verbose logging for specific libraries when needed
if os.getenv("VERBOSE_LOGGING"):
    logging.getLogger("uvicorn").setLevel(logging.INFO)
    logging.getLogger("fastapi").setLevel(logging.INFO)
    logging.getLogger("aiortc").setLevel(logging.INFO)

# Select pipeline depending on the "PIPELINE" environment variable
PIPELINE = os.getenv("PIPELINE", None)

logger = logging.getLogger(__name__)


def get_git_commit_hash() -> str:
    """
    Get the current git commit hash.

    Returns:
        Git commit hash if available, otherwise a fallback message.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,  # 5 second timeout
            cwd=Path(__file__).parent,  # Run in the project directory
        )
        if result.returncode == 0:
            return result.stdout.strip()
        else:
            return "unknown (not a git repository)"
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return "unknown (git error)"
    except FileNotFoundError:
        return "unknown (git not installed)"
    except Exception:
        return "unknown"


def print_version_info():
    """Print version information and exit."""
    try:
        pkg_version = version("daydream-scope")
    except Exception:
        pkg_version = "unknown"

    git_hash = get_git_commit_hash()

    print(f"daydream-scope: {pkg_version}")
    print(f"git commit: {git_hash}")


def configure_static_files():
    """Configure static file serving for production."""
    frontend_dist = Path(__file__).parent / "frontend" / "dist"
    if frontend_dist.exists():
        app.mount(
            "/assets", StaticFiles(directory=frontend_dist / "assets"), name="assets"
        )
        logger.info(f"Serving static assets from {frontend_dist / 'assets'}")
    else:
        logger.info("Frontend dist directory not found - running in development mode")


# Global WebRTC manager instance
webrtc_manager = None
# Global pipeline manager instance
pipeline_manager = None


async def prewarm_pipeline(pipeline_id: str):
    """Background task to pre-warm the pipeline without blocking startup."""
    try:
        await asyncio.wait_for(
            pipeline_manager.load_pipeline(pipeline_id),
            timeout=300,  # 5 minute timeout for pipeline loading
        )
    except Exception as e:
        logger.error(f"Error pre-warming pipeline {pipeline_id} in background: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan handler for startup and shutdown events."""
    # Startup
    global webrtc_manager, pipeline_manager

    # Check CUDA availability before proceeding
    if not torch.cuda.is_available():
        error_msg = (
            "CUDA is not available on this system. "
            "This application currently requires a CUDA-compatible GPU and "
            "other hardware will be supported in the future."
        )
        logger.error(error_msg)
        sys.exit(1)

    # Log models directory
    models_dir = get_models_dir()
    logger.info(f"Models directory: {models_dir}")

    # Initialize pipeline manager (but don't load pipeline yet)
    pipeline_manager = PipelineManager()
    logger.info("Pipeline manager initialized")

    # Pre-warm the default pipeline
    if PIPELINE is not None:
        asyncio.create_task(prewarm_pipeline(PIPELINE))

    webrtc_manager = WebRTCManager()
    logger.info("WebRTC manager initialized")

    yield

    # Shutdown
    if webrtc_manager:
        logger.info("Shutting down WebRTC manager...")
        await webrtc_manager.stop()
        logger.info("WebRTC manager shutdown complete")

    if pipeline_manager:
        logger.info("Shutting down pipeline manager...")
        pipeline_manager.unload_pipeline()
        logger.info("Pipeline manager shutdown complete")


def get_webrtc_manager() -> WebRTCManager:
    """Dependency to get WebRTC manager instance."""
    return webrtc_manager


def get_pipeline_manager() -> PipelineManager:
    """Dependency to get pipeline manager instance."""
    return pipeline_manager


app = FastAPI(
    lifespan=lifespan,
    title="Scope",
    description="A tool for running and customizing real-time, interactive generative AI pipelines and models",
    version=version("daydream-scope"),
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(status="healthy", timestamp=datetime.now().isoformat())


@app.get("/")
async def root():
    """Serve the frontend at the root URL."""
    frontend_dist = Path(__file__).parent / "frontend" / "dist"

    # Only serve SPA if frontend dist exists (production mode)
    if not frontend_dist.exists():
        return {"message": "Scope API - Frontend not built"}

    # Serve the frontend index.html
    index_file = frontend_dist / "index.html"
    if index_file.exists():
        return FileResponse(index_file)

    return {"message": "Scope API - Frontend index.html not found"}


@app.post("/api/v1/pipeline/load")
async def load_pipeline(
    request: PipelineLoadRequest,
    pipeline_manager: PipelineManager = Depends(get_pipeline_manager),
):
    """Load a pipeline."""
    try:
        # Convert pydantic model to dict for pipeline manager
        load_params_dict = None
        if request.load_params:
            load_params_dict = request.load_params.model_dump()

        success = await pipeline_manager.load_pipeline(
            request.pipeline_id, load_params_dict
        )
        if success:
            return {"message": "Pipeline loading initiated successfully"}
        else:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to load pipeline: {pipeline_manager.error_message}",
            )
    except Exception as e:
        logger.error(f"Error loading pipeline: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/v1/pipeline/status", response_model=PipelineStatusResponse)
async def get_pipeline_status(
    pipeline_manager: PipelineManager = Depends(get_pipeline_manager),
):
    """Get current pipeline status."""
    try:
        status_info = pipeline_manager.get_status_info()
        return PipelineStatusResponse(**status_info)
    except Exception as e:
        logger.error(f"Error getting pipeline status: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/v1/pipelines/available")
async def get_available_pipelines_endpoint():
    """Get list of available pipeline IDs."""
    try:
        from lib.pipeline_availability import get_available_pipelines

        pipelines = get_available_pipelines()
        return {"pipelines": pipelines}
    except Exception as e:
        logger.error(f"Error getting available pipelines: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/v1/webrtc/offer", response_model=WebRTCOfferResponse)
async def handle_webrtc_offer(
    request: WebRTCOfferRequest,
    webrtc_manager: WebRTCManager = Depends(get_webrtc_manager),
    pipeline_manager: PipelineManager = Depends(get_pipeline_manager),
):
    """Handle WebRTC offer and return answer."""
    try:
        # Ensure pipeline is loaded before proceeding
        if not pipeline_manager.is_loaded():
            raise HTTPException(
                status_code=400,
                detail="Pipeline not loaded. Please load pipeline first.",
            )

        return await webrtc_manager.handle_offer(request, pipeline_manager)

    except Exception as e:
        logger.error(f"Error handling WebRTC offer: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


class ModelStatusResponse(BaseModel):
    downloaded: bool


class DownloadModelsRequest(BaseModel):
    pipeline_id: str


@app.get("/api/v1/models/status")
async def get_model_status(pipeline_id: str):
    """Check if models for a pipeline are downloaded."""
    try:
        downloaded = models_are_downloaded(pipeline_id)
        return ModelStatusResponse(downloaded=downloaded)
    except Exception as e:
        logger.error(f"Error checking model status: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/v1/models/download")
async def download_pipeline_models(request: DownloadModelsRequest):
    """Download models for a specific pipeline."""
    try:
        if not request.pipeline_id:
            raise HTTPException(status_code=400, detail="pipeline_id is required")

        # Download in a background thread to avoid blocking
        import threading

        def download_in_background():
            download_models(pipeline_id=request.pipeline_id)

        thread = threading.Thread(target=download_in_background)
        thread.daemon = True
        thread.start()

        return {"message": f"Model download started for {request.pipeline_id}"}
    except Exception as e:
        logger.error(f"Error starting model download: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/v1/hardware/info", response_model=HardwareInfoResponse)
async def get_hardware_info():
    """Get hardware information including available VRAM."""
    try:
        vram_gb = None

        if torch.cuda.is_available():
            # Get total VRAM from the first GPU (in bytes), convert to GB
            _, total_mem = torch.cuda.mem_get_info(0)
            vram_gb = total_mem / (1024**3)

        return HardwareInfoResponse(vram_gb=vram_gb)
    except Exception as e:
        logger.error(f"Error getting hardware info: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/v1/comfystream/workflows")
async def get_comfystream_workflows():
    """Get list of available workflows from comfy-workflows-api."""
    import httpx

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get("https://eliteencoder.net:8088/workflows")
            response.raise_for_status()
            workflows_data = response.json()

            # Transform API response to our schema format
            from lib.schema import WorkflowListResponse, WorkflowMetadata

            workflows = []
            for workflow in workflows_data:
                workflows.append(
                    WorkflowMetadata(
                        id=workflow.get("id", workflow.get("name", "unknown")),
                        name=workflow.get("name", "Unnamed Workflow"),
                        description=workflow.get("description"),
                        author=workflow.get("author"),
                        tags=workflow.get("tags", []),
                    )
                )

            return WorkflowListResponse(workflows=workflows)
    except Exception as e:
        logger.error(f"Error fetching workflows: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/v1/comfystream/workflows/{workflow_id}")
async def get_comfystream_workflow(workflow_id: str):
    """Get a specific workflow from comfy-workflows-api."""
    import httpx
    import json

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"https://eliteencoder.net:8088/workflows/{workflow_id}"
            )
            response.raise_for_status()
            workflow_data = response.json()

            from lib.schema import WorkflowMetadata, WorkflowResponse

            # Parse the 'prompts' field which contains the workflow JSON as a string
            workflow_json = workflow_data.get("prompts")
            if isinstance(workflow_json, str):
                workflow_json = json.loads(workflow_json)

            metadata = None
            if "metadata" in workflow_data:
                metadata = WorkflowMetadata(
                    id=workflow_data["metadata"].get("id", workflow_id),
                    name=workflow_data["metadata"].get("name", "Unnamed Workflow"),
                    description=workflow_data["metadata"].get("description"),
                    author=workflow_data["metadata"].get("author"),
                    tags=workflow_data["metadata"].get("tags", []),
                )
            else:
                # Create metadata from top-level fields
                metadata = WorkflowMetadata(
                    id=workflow_id,
                    name=workflow_data.get("name", "Unnamed Workflow"),
                    description=None,
                    author=workflow_data.get("author"),
                    tags=workflow_data.get("tags", []),
                )

            return WorkflowResponse(
                id=workflow_id,
                workflow=workflow_json,
                metadata=metadata,
            )
    except Exception as e:
        logger.error(f"Error fetching workflow {workflow_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/v1/comfystream/nodes")
async def get_comfystream_nodes(
    pipeline_manager: PipelineManager = Depends(get_pipeline_manager),
):
    """Get nodes information from the currently loaded ComfyStream pipeline."""
    try:
        if not pipeline_manager.is_loaded():
            raise HTTPException(
                status_code=400, detail="No pipeline loaded. Load a pipeline first."
            )

        if pipeline_manager.pipeline_id != "comfystream":
            raise HTTPException(
                status_code=400,
                detail=f"Current pipeline is {pipeline_manager.pipeline_id}, not comfystream",
            )

        pipeline = pipeline_manager.get_pipeline()

        # Get nodes info from the pipeline
        nodes_info = pipeline.get_nodes_info()

        from lib.schema import NodeInputMetadata, NodeMetadata, NodesInfoResponse

        # Transform to response format
        formatted_nodes = {}
        for prompt_idx, nodes in nodes_info.items():
            formatted_nodes[str(prompt_idx)] = {}
            for node_id, node_data in nodes.items():
                inputs_metadata = {}
                for input_name, input_data in node_data.get("inputs", {}).items():
                    inputs_metadata[input_name] = NodeInputMetadata(
                        value=input_data.get("value"),
                        type=input_data.get("type", "unknown"),
                        min=input_data.get("min"),
                        max=input_data.get("max"),
                        widget=input_data.get("widget"),
                        required=input_data.get("required"),
                    )

                formatted_nodes[str(prompt_idx)][node_id] = NodeMetadata(
                    class_type=node_data.get("class_type", "unknown"),
                    inputs=inputs_metadata,
                )

        return NodesInfoResponse(nodes=formatted_nodes)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting nodes info: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/v1/comfystream/update-nodes")
async def update_comfystream_nodes(
    request: NodeUpdatesRequest,
    pipeline_manager: PipelineManager = Depends(get_pipeline_manager),
):
    """Update node parameters in the currently loaded ComfyStream pipeline."""

    try:
        if not pipeline_manager.is_loaded():
            raise HTTPException(
                status_code=400, detail="No pipeline loaded. Load a pipeline first."
            )

        if pipeline_manager.pipeline_id != "comfystream":
            raise HTTPException(
                status_code=400,
                detail=f"Current pipeline is {pipeline_manager.pipeline_id}, not comfystream",
            )

        pipeline = pipeline_manager.get_pipeline()

        # Update nodes via prepare method
        pipeline.prepare(should_prepare=False, node_updates=request.node_updates)

        return NodeUpdatesResponse(
            success=True, message="Node parameters updated successfully"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating nodes: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/v1/comfystream/state", response_model=ComfyStreamStateResponse)
async def get_comfystream_state(
    pipeline_manager: PipelineManager = Depends(get_pipeline_manager),
):
    """Get current ComfyStream pipeline state including cwd and workflow."""
    try:
        if not pipeline_manager.is_loaded():
            raise HTTPException(
                status_code=400, detail="No pipeline loaded. Load a pipeline first."
            )

        if pipeline_manager.pipeline_id != "comfystream":
            raise HTTPException(
                status_code=400,
                detail=f"Current pipeline is {pipeline_manager.pipeline_id}, not comfystream",
            )

        pipeline = pipeline_manager.get_pipeline()

        # Get workflow capabilities
        capabilities = None
        try:
            caps = pipeline.comfy_pipeline.get_workflow_io_capabilities()
            # Convert to Pydantic models
            capabilities = {
                modality: WorkflowCapabilities(
                    input=cap.get("input", False), output=cap.get("output", False)
                )
                for modality, cap in caps.items()
            }
        except Exception as e:
            logger.warning(f"Could not get workflow capabilities: {e}")

        return ComfyStreamStateResponse(
            cwd=pipeline.cwd,
            current_workflow=pipeline.current_workflow,
            workflow_capabilities=capabilities,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting ComfyStream state: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/{path:path}")
async def serve_frontend(request: Request, path: str):
    """Serve the frontend for all non-API routes (fallback for client-side routing)."""
    frontend_dist = Path(__file__).parent / "frontend" / "dist"

    # Only serve SPA if frontend dist exists (production mode)
    if not frontend_dist.exists():
        raise HTTPException(status_code=404, detail="Frontend not built")

    # Check if requesting a specific file that exists
    file_path = frontend_dist / path
    if file_path.exists() and file_path.is_file():
        return FileResponse(file_path)

    # Fallback to index.html for SPA routing
    index_file = frontend_dist / "index.html"
    if index_file.exists():
        return FileResponse(index_file)

    raise HTTPException(status_code=404, detail="Frontend index.html not found")


def open_browser_when_ready(host: str, port: int, server):
    """Open browser when server is ready, with fallback to URL logging."""
    # Wait for server to be ready
    while not getattr(server, "started", False):
        time.sleep(0.1)

    # Determine the URL to open
    url = (
        f"http://localhost:{port}"
        if host in ["0.0.0.0", "127.0.0.1"]
        else f"http://{host}:{port}"
    )

    try:
        success = webbrowser.open(url)
        if success:
            logger.info(f"🌐 Opened browser at {url}")
    except Exception:
        success = False

    if not success:
        logger.info(f"🌐 UI is available at: {url}")


def main():
    """Main entry point for the daydream-scope command."""
    parser = argparse.ArgumentParser(
        description="Daydream Scope - Real-time AI video generation and streaming"
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Show version information and exit",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development (default: False)",
    )
    parser.add_argument(
        "--host", default="0.0.0.0", help="Host to bind to (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="Port to bind to (default: 8000)"
    )
    parser.add_argument(
        "-N",
        "--no-browser",
        action="store_true",
        help="Do not automatically open a browser window after the server starts",
    )

    args = parser.parse_args()

    # Handle version flag
    if args.version:
        print_version_info()
        sys.exit(0)

    # Configure static file serving
    configure_static_files()

    # Check if we're in production mode (frontend dist exists)
    frontend_dist = Path(__file__).parent / "frontend" / "dist"
    is_production = frontend_dist.exists()

    if is_production:
        # Create server instance for production mode
        config = uvicorn.Config(
            "app:app", host=args.host, port=args.port, reload=args.reload
        )
        server = uvicorn.Server(config)

        # Start browser opening thread (unless disabled)
        if not args.no_browser:
            browser_thread = threading.Thread(
                target=open_browser_when_ready,
                args=(args.host, args.port, server),
                daemon=True,
            )
            browser_thread.start()
        else:
            logger.info("main: Skipping browser auto-launch due to --no-browser")

        # Run the server
        try:
            server.run()
        except KeyboardInterrupt:
            pass  # Clean shutdown on Ctrl+C
    else:
        # Development mode - just run normally
        uvicorn.run("app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
