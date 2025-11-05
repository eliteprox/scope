export interface PromptItem {
  text: string;
  weight: number;
}

export interface PromptTransition {
  target_prompts: PromptItem[];
  num_steps?: number; // Default: 4
  temporal_interpolation_method?: "linear" | "slerp"; // Default: linear
}

export interface WebRTCOfferRequest {
  sdp?: string;
  type?: string;
  initialParameters?: {
    prompts?: string[] | PromptItem[];
    prompt_interpolation_method?: "linear" | "slerp";
    transition?: PromptTransition;
    denoising_step_list?: number[];
    noise_scale?: number;
    noise_controller?: boolean;
    manage_cache?: boolean;
  };
}

export interface PipelineLoadParams {
  // Base interface for pipeline load parameters
  [key: string]: unknown;
}

export interface PassthroughLoadParams extends PipelineLoadParams {
  height?: number;
  width?: number;
}

export interface LongLiveLoadParams extends PipelineLoadParams {
  height?: number;
  width?: number;
  seed?: number;
}

export interface KreaRealtimeVideoLoadParams extends PipelineLoadParams {
  height?: number;
  width?: number;
  seed?: number;
  quantization?: "fp8_e4m3fn" | null;
}

export interface ComfyStreamLoadParams extends PipelineLoadParams {
  cwd?: string; // Optional - auto-detected on backend
  workflow: Record<string, unknown> | string;
  height?: number;
  width?: number;
  comfyui_log_level?: number;
}

export interface PipelineLoadRequest {
  pipeline_id?: string;
  load_params?:
    | PassthroughLoadParams
    | LongLiveLoadParams
    | KreaRealtimeVideoLoadParams
    | ComfyStreamLoadParams
    | null;
}

export interface PipelineStatusResponse {
  status: "not_loaded" | "loading" | "loaded" | "error";
  pipeline_id?: string;
  load_params?: Record<string, unknown>;
  error?: string;
}

export const sendWebRTCOffer = async (
  data: WebRTCOfferRequest
): Promise<RTCSessionDescriptionInit> => {
  const response = await fetch("/api/v1/webrtc/offer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(
      `WebRTC offer failed: ${response.status} ${response.statusText}: ${errorText}`
    );
  }

  const result = await response.json();
  return result;
};

export const loadPipeline = async (
  data: PipelineLoadRequest = {}
): Promise<{ message: string }> => {
  const response = await fetch("/api/v1/pipeline/load", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(
      `Pipeline load failed: ${response.status} ${response.statusText}: ${errorText}`
    );
  }

  const result = await response.json();
  return result;
};

export const getPipelineStatus = async (): Promise<PipelineStatusResponse> => {
  const response = await fetch("/api/v1/pipeline/status", {
    method: "GET",
    headers: { "Content-Type": "application/json" },
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(
      `Pipeline status failed: ${response.status} ${response.statusText}: ${errorText}`
    );
  }

  const result = await response.json();
  return result;
};

export const checkModelStatus = async (
  pipelineId: string
): Promise<{ downloaded: boolean }> => {
  const response = await fetch(
    `/api/v1/models/status?pipeline_id=${pipelineId}`,
    {
      method: "GET",
      headers: { "Content-Type": "application/json" },
    }
  );

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(
      `Model status check failed: ${response.status} ${response.statusText}: ${errorText}`
    );
  }

  const result = await response.json();
  return result;
};

export const downloadPipelineModels = async (
  pipelineId: string
): Promise<{ message: string }> => {
  const response = await fetch("/api/v1/models/download", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pipeline_id: pipelineId }),
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(
      `Model download failed: ${response.status} ${response.statusText}: ${errorText}`
    );
  }

  const result = await response.json();
  return result;
};

export interface HardwareInfoResponse {
  vram_gb: number | null;
}

export const getHardwareInfo = async (): Promise<HardwareInfoResponse> => {
  const response = await fetch("/api/v1/hardware/info", {
    method: "GET",
    headers: { "Content-Type": "application/json" },
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(
      `Hardware info failed: ${response.status} ${response.statusText}: ${errorText}`
    );
  }

  const result = await response.json();
  return result;
};

// Pipeline availability API

export const getAvailablePipelines = async (): Promise<string[]> => {
  const response = await fetch("/api/v1/pipelines/available", {
    method: "GET",
    headers: { "Content-Type": "application/json" },
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(
      `Get available pipelines failed: ${response.status} ${response.statusText}: ${errorText}`
    );
  }

  const result = await response.json();
  return result.pipelines;
};

// ComfyStream-specific API

export interface WorkflowMetadata {
  id: string;
  name: string;
  description?: string;
  author?: string;
  tags?: string[];
}

export interface WorkflowListResponse {
  workflows: WorkflowMetadata[];
}

export interface WorkflowResponse {
  id: string;
  workflow: Record<string, unknown>;
  metadata?: WorkflowMetadata;
}

export interface NodeInputMetadata {
  value?: string | number | number[] | string[];
  type: string;
  min?: number;
  max?: number;
  widget?: string;
  required?: boolean;
}

export interface NodeMetadata {
  class_type: string;
  inputs: Record<string, NodeInputMetadata>;
}

export interface NodesInfoResponse {
  nodes: Record<string, Record<string, NodeMetadata>>;
}

export interface NodeUpdatesRequest {
  node_updates: Record<string, Record<string, string | number | boolean>>;
}

export interface NodeUpdatesResponse {
  success: boolean;
  message?: string;
}

export const getComfyStreamWorkflows =
  async (): Promise<WorkflowListResponse> => {
    const response = await fetch("/api/v1/comfystream/workflows", {
      method: "GET",
      headers: { "Content-Type": "application/json" },
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(
        `Failed to fetch workflows: ${response.status} ${response.statusText}: ${errorText}`
      );
    }

    const result = await response.json();
    return result;
  };

export const getComfyStreamWorkflow = async (
  workflowId: string
): Promise<WorkflowResponse> => {
  const response = await fetch(`/api/v1/comfystream/workflows/${workflowId}`, {
    method: "GET",
    headers: { "Content-Type": "application/json" },
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(
      `Failed to fetch workflow: ${response.status} ${response.statusText}: ${errorText}`
    );
  }

  const result = await response.json();
  return result;
};

export const getComfyStreamNodes = async (): Promise<NodesInfoResponse> => {
  const response = await fetch("/api/v1/comfystream/nodes", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(
      `Failed to fetch nodes: ${response.status} ${response.statusText}: ${errorText}`
    );
  }

  const result = await response.json();
  return result;
};

export const updateComfyStreamNodes = async (
  nodeUpdates: Record<string, Record<string, string | number | boolean>>
): Promise<NodeUpdatesResponse> => {
  const response = await fetch("/api/v1/comfystream/update-nodes", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ node_updates: nodeUpdates }),
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(
      `Failed to update nodes: ${response.status} ${response.statusText}: ${errorText}`
    );
  }

  const result = await response.json();
  return result;
};

export interface WorkflowCapabilitiesInfo {
  input: boolean;
  output: boolean;
}

export interface ComfyStreamStateResponse {
  cwd: string;
  current_workflow: Record<string, unknown>;
  workflow_capabilities?: Record<string, WorkflowCapabilitiesInfo>;
}

export const getComfyStreamState =
  async (): Promise<ComfyStreamStateResponse> => {
    const response = await fetch("/api/v1/comfystream/state", {
      method: "GET",
      headers: { "Content-Type": "application/json" },
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(
        `Failed to fetch ComfyStream state: ${response.status} ${response.statusText}: ${errorText}`
      );
    }

    const result = await response.json();
    return result;
  };
