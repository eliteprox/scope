// Pipeline IDs are dynamic - any string returned from backend is valid
export type PipelineId = string;

// Input mode for pipeline operation
export type InputMode = "text" | "video";

// VAE type for model selection (dynamic from backend registry)
export type VaeType = string;

// WebRTC ICE server configuration
export interface IceServerConfig {
  urls: string | string[];
  username?: string;
  credential?: string;
}

export interface IceServersResponse {
  iceServers: IceServerConfig[];
}

export interface SystemMetrics {
  cpu: number;
  gpu: number;
  systemRAM: number;
  vram: number;
  fps: number;
  latency: number;
}

export interface StreamStatus {
  status: string;
}

export interface PromptData {
  prompt: string;
  isProcessing: boolean;
}

export type LoraMergeStrategy = "permanent_merge" | "runtime_peft";

export interface LoRAConfig {
  id: string;
  path: string;
  scale: number;
  mergeMode?: LoraMergeStrategy;
}

export interface SettingsState {
  pipelineId: PipelineId;
  resolution?: {
    height: number;
    width: number;
  };
  seed?: number;
  denoisingSteps?: number[];
  noiseScale?: number;
  noiseController?: boolean;
  manageCache?: boolean;
  quantization?: "fp8_e4m3fn" | null;
  kvCacheAttentionBias?: number;
  paused?: boolean;
  loras?: LoRAConfig[];
  loraMergeStrategy?: LoraMergeStrategy;
  // Track current input mode (text vs video)
  inputMode?: InputMode;
  // Spout settings
  spoutReceiver?: {
    enabled: boolean;
    name: string;
  };
  spoutSender?: {
    enabled: boolean;
    name: string;
  };
  // VACE-specific settings
  vaceEnabled?: boolean;
  vaceUseInputVideo?: boolean;
  refImages?: string[];
  vaceContextScale?: number;
  // VAE type selection
  vaeType?: VaeType;
  // Comfy workflow selection (comfystream)
  comfyWorkflowId?: string;
  comfyWorkflowName?: string;
  comfyWorkflow?: ComfyWorkflowGraph;
  comfyWorkflowOverrides?: Record<string, unknown>;
}

export interface PipelineInfo {
  name: string;
  about: string;
  projectUrl?: string;
  docsUrl?: string;
  modified?: boolean;
  defaultPrompt?: string;
  estimatedVram?: number;
  requiresModels?: boolean;
  supportsPrompts?: boolean;
  defaultTemporalInterpolationMethod?: "linear" | "slerp";
  defaultTemporalInterpolationSteps?: number;
  supportsLoRA?: boolean;
  supportsVACE?: boolean;

  // Multi-mode support
  supportedModes: InputMode[];
  defaultMode: InputMode;

  // UI capabilities - tells frontend what controls to show
  supportsCacheManagement?: boolean;
  supportsKvCacheBias?: boolean;
  supportsQuantization?: boolean;
  minDimension?: number;
  recommendedQuantizationVramThreshold?: number | null;
  // Available VAE types from config schema enum (derived from vae_type field presence)
  vaeTypes?: string[];
}

export interface DownloadProgress {
  is_downloading: boolean;
  percentage: number;
  current_artifact: string | null;
}

export interface ModelStatusResponse {
  downloaded: boolean;
  progress: DownloadProgress | null;
}

// Comfy workflows (fetched from comfy-workflows-api)
export interface ComfyWorkflowApiItem {
  id: string;
  name: string;
  prompts: string | Record<string, ComfyWorkflowNode>;
  tags?: string[];
  createdAt?: number;
  updatedAt?: number;
  source?: string;
}

export interface ComfyWorkflowNode {
  inputs: Record<string, unknown>;
  class_type: string;
  _meta?: {
    title?: string;
    description?: string;
  };
}

export type ComfyWorkflowGraph = Record<string, ComfyWorkflowNode>;
