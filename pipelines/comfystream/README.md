# ComfyStream Pipeline for Scope

This pipeline integrates [ComfyStream](https://github.com/livepeer/comfystream) into Scope, allowing you to run ComfyUI workflows as real-time video processing pipelines.

## Features

- Dynamic workflow loading from [comfy-workflows-api](https://eliteencoder.net:8088/workflows)
- Automatic node parameter detection for UI form generation
- Support for both video-to-video and text-to-video workflows
- Real-time parameter updates via WebRTC data channel
- Async/sync bridging for seamless integration

## Installation

The ComfyStream dependency is automatically installed when you install Scope. It uses the specific commit referenced in `pyproject.toml`.

## Loading the Pipeline

### Via API

Send a POST request to `/api/v1/pipeline/load`:

```json
{
  "pipeline_id": "comfystream",
  "load_params": {
    "cwd": "/path/to/ComfyUI/workspace",
    "workflow": "/path/to/workflow.json",
    "height": 512,
    "width": 512
  }
}
```

Or load a workflow dict directly:

```json
{
  "pipeline_id": "comfystream",
  "load_params": {
    "cwd": "/path/to/ComfyUI/workspace",
    "workflow": {
      "1": {
        "inputs": {},
        "class_type": "LoadImage"
      },
      "2": {
        "inputs": {
          "image": ["1", 0]
        },
        "class_type": "SaveImage"
      }
    },
    "height": 512,
    "width": 512
  }
}
```

### Load Parameters

- `cwd` (required): Path to your ComfyUI workspace directory containing custom nodes
- `workflow` (required): Either a path to a workflow JSON file or a workflow dict
- `height` (optional, default: 512): Output video height
- `width` (optional, default: 512): Output video width
- `comfyui_log_level` (optional): Python logging level for ComfyUI inference (e.g., 20 for INFO)

## Workflow Management API

### List Available Workflows

```bash
GET /api/v1/comfystream/workflows
```

Returns a list of workflows from the public registry.

### Get Specific Workflow

```bash
GET /api/v1/comfystream/workflows/{workflow_id}
```

Returns the workflow definition and metadata.

### Get Nodes Information

```bash
POST /api/v1/comfystream/nodes
```

Returns detailed information about all nodes in the currently loaded workflow, including:
- Node types and IDs
- Input parameters with types (INT, FLOAT, STRING, combo)
- Min/max values and constraints
- Widget types for UI generation

Response format:
```json
{
  "nodes": {
    "0": {
      "node_1": {
        "class_type": "KSampler",
        "inputs": {
          "steps": {
            "value": 20,
            "type": "INT",
            "min": 1,
            "max": 10000,
            "required": true
          },
          "cfg": {
            "value": 7.5,
            "type": "FLOAT",
            "min": 0.0,
            "max": 100.0,
            "required": true
          },
          "sampler_name": {
            "value": ["euler", "euler_ancestral", "dpm_2", "..."],
            "type": "combo",
            "required": true
          }
        }
      }
    }
  }
}
```

### Update Node Parameters

```bash
POST /api/v1/comfystream/update-nodes
```

Request body:
```json
{
  "node_updates": {
    "node_1": {
      "steps": 30,
      "cfg": 8.0
    },
    "node_2": {
      "denoise": 0.75
    }
  }
}
```

### Get Current Pipeline State

```bash
GET /api/v1/comfystream/state
```

Returns the current state of the loaded ComfyStream pipeline:

Response:
```json
{
  "cwd": "/path/to/ComfyUI",
  "current_workflow": {
    "1": {
      "inputs": {},
      "class_type": "PrimaryInputLoadImage"
    },
    "2": {
      "inputs": {
        "images": ["1", 0]
      },
      "class_type": "PreviewImage"
    }
  },
  "workflow_capabilities": {
    "video": {
      "input": true,
      "output": true
    },
    "audio": {
      "input": false,
      "output": false
    },
    "text": {
      "input": false,
      "output": false
    }
  }
}
```

This endpoint is useful for:
- Restoring UI state after page reload
- Verifying the current workflow configuration
- Checking workflow I/O capabilities
- Debugging workflow issues

## Parameter Updates via WebRTC Data Channel

Once the pipeline is loaded and streaming, you can update parameters via the WebRTC data channel:

### Update Workflow Nodes

```json
{
  "node_updates": {
    "node_id": {
      "param_name": "param_value"
    }
  }
}
```

### Switch Workflows

```json
{
  "workflow": {
    "1": { "inputs": {}, "class_type": "LoadImage" },
    "2": { "inputs": { "image": ["1", 0] }, "class_type": "SaveImage" }
  }
}
```

### Reset Cache

```json
{
  "reset_cache": true
}
```

## Workflow Requirements

ComfyStream workflows must follow these requirements:

1. **Primary Input Node**: Either:
   - A single `PrimaryInputLoadImage` node (from comfystream custom nodes)
   - A single `LoadImage` node (if it's the only LoadImage in the workflow)

2. **Output Node**:
   - A single `PreviewImage` or `SaveImage` node

These nodes are automatically replaced at runtime with `LoadTensor` and `SaveTensor` nodes.

## Example Usage

### 1. Setup ComfyUI Workspace

```bash
# Clone ComfyUI
git clone https://github.com/hiddenswitch/ComfyUI.git /path/to/ComfyUI
cd /path/to/ComfyUI

# Install custom nodes
git clone https://github.com/livepeer/comfystream.git custom_nodes/comfystream
cp -r custom_nodes/comfystream/nodes/* custom_nodes/
```

### 2. Create or Download a Workflow

Save your workflow from ComfyUI or download one from the registry:

```bash
curl https://eliteencoder.net:8088/workflows/sd15-tensorrt-api > my_workflow.json
```

### 3. Load in Scope

Use the Scope UI to:
1. Select "ComfyStream" as the pipeline
2. Configure the load parameters:
   - Set `cwd` to your ComfyUI workspace path
   - Choose a workflow from the registry or upload your own
3. Adjust node parameters using the dynamically generated form
4. Start streaming

## Dynamic UI Generation

The frontend can use the `/api/v1/comfystream/nodes` endpoint to generate appropriate UI controls:

- **INT/FLOAT with min/max**: Slider or number input
- **combo**: Dropdown select
- **STRING**: Text input
- **BOOLEAN**: Checkbox/toggle

The response includes all necessary metadata to build these controls with proper validation.

## Troubleshooting

### Pipeline fails to load

- Ensure `cwd` points to a valid ComfyUI workspace
- Check that all custom nodes required by the workflow are installed
- Verify the workflow JSON is valid

### Frames not processing

- Check if the workflow accepts video input via the workflow requirements
- Ensure the workflow has proper input/output nodes
- Check ComfyUI logs for errors (set `comfyui_log_level: 20` for debugging)

### Node updates not applying

- Verify the node IDs match those in the workflow
- Check that parameter types match what the node expects
- Ensure the pipeline is loaded and running

## Architecture

The ComfyStream pipeline wrapper:

1. **AsyncioEventLoopThread**: Runs an asyncio event loop in a background thread to handle ComfyStream's async API
2. **ComfyStreamScopePipeline**: Bridges ComfyStream's async Pipeline to Scope's synchronous Pipeline interface
3. **prepare()**: Handles workflow loading, node updates, warmup, and cache management
4. **__call__()**: Processes frames through the ComfyUI workflow
5. **get_nodes_info()**: Exposes node metadata for dynamic UI generation

## Contributing

To add new features or fix issues:

1. Modify `pipelines/comfystream/pipeline.py` for core functionality
2. Update `lib/schema.py` for new API request/response models
3. Add new endpoints in `app.py` for additional API features
4. Update this README with usage examples
