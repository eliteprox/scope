"""Example usage of ComfyStream pipeline in Scope."""

import asyncio
import json
from pathlib import Path

import torch


async def test_comfystream_pipeline():
    """Test loading and using the ComfyStream pipeline."""

    # Import the pipeline
    from pipelines.comfystream.pipeline import ComfyStreamScopePipeline

    # Path to your ComfyUI workspace (update this to your actual path)
    cwd = "/path/to/ComfyUI"

    # Load the example workflow
    workflow_path = Path(__file__).parent / "example_workflow.json"

    # Initialize the pipeline
    print("Initializing ComfyStream pipeline...")
    pipeline = ComfyStreamScopePipeline(
        cwd=cwd,
        workflow=str(workflow_path),
        height=512,
        width=512,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        dtype=torch.bfloat16,
    )

    # Prepare the pipeline (warmup)
    print("Preparing and warming up pipeline...")
    requirements = pipeline.prepare(should_prepare=True)
    print(f"Pipeline requirements: {requirements}")

    # Get nodes info for UI generation
    print("\nGetting nodes information...")
    nodes_info = pipeline.get_nodes_info()
    print(f"Nodes info: {json.dumps(nodes_info, indent=2)}")

    # Process a frame
    print("\nProcessing a test frame...")
    # Create a dummy input frame (THWC format in [0, 255] range)
    dummy_frame = torch.randint(0, 256, (1, 512, 512, 3), dtype=torch.float32)

    # Process through pipeline
    output = pipeline([dummy_frame])
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")

    # Update node parameters (if workflow has configurable nodes)
    print("\nTesting parameter updates...")
    try:
        pipeline.prepare(
            should_prepare=False,
            node_updates={
                "1": {"some_param": "new_value"},
            },
        )
        print("Parameter update successful")
    except Exception as e:
        print(f"Parameter update test skipped: {e}")

    # Cleanup
    print("\nCleaning up...")
    pipeline.cleanup()
    print("Test complete!")


async def test_workflow_loading():
    """Test loading a workflow from the API."""
    import httpx

    print("Testing workflow API...")

    try:
        async with httpx.AsyncClient() as client:
            # List workflows
            print("\nFetching workflows from API...")
            response = await client.get("https://eliteencoder.net:8088/workflows")
            response.raise_for_status()
            workflows = response.json()
            print(f"Found {len(workflows)} workflows")

            if workflows:
                # Get first workflow details
                workflow_id = workflows[0].get("id", workflows[0].get("name"))
                print(f"\nFetching workflow: {workflow_id}")
                response = await client.get(
                    f"https://eliteencoder.net:8088/workflows/{workflow_id}"
                )
                response.raise_for_status()
                workflow_data = response.json()
                print(f"Workflow loaded: {workflow_data.get('name', 'unnamed')}")
                print(f"Workflow has {len(workflow_data.get('workflow', {}))} nodes")
    except Exception as e:
        print(f"Workflow API test failed: {e}")


async def test_via_pipeline_manager():
    """Test loading ComfyStream via the pipeline manager."""
    from lib.pipeline_manager import PipelineManager

    print("\nTesting via Pipeline Manager...")

    manager = PipelineManager()

    # Load ComfyStream pipeline
    load_params = {
        "cwd": "/path/to/ComfyUI",
        "workflow": str(Path(__file__).parent / "example_workflow.json"),
        "height": 512,
        "width": 512,
    }

    print("Loading pipeline...")
    success = await manager.load_pipeline("comfystream", load_params)

    if success:
        print("Pipeline loaded successfully")

        # Get pipeline instance
        pipeline = manager.get_pipeline()
        print(f"Pipeline type: {type(pipeline).__name__}")

        # Get status
        status = manager.get_status_info()
        print(f"Status: {status}")

        # Unload
        manager.unload_pipeline()
        print("Pipeline unloaded")
    else:
        print("Failed to load pipeline")


if __name__ == "__main__":
    print("ComfyStream Pipeline Integration Test")
    print("=" * 50)

    # Test 1: Workflow API
    print("\n[TEST 1: Workflow API]")
    asyncio.run(test_workflow_loading())

    # Test 2: Direct pipeline usage
    # Uncomment when you have a valid ComfyUI workspace path
    # print("\n[TEST 2: Direct Pipeline Usage]")
    # asyncio.run(test_comfystream_pipeline())

    # Test 3: Via Pipeline Manager
    # Uncomment when you have a valid ComfyUI workspace path
    # print("\n[TEST 3: Via Pipeline Manager]")
    # asyncio.run(test_via_pipeline_manager())

    print("\n" + "=" * 50)
    print("Tests complete!")
