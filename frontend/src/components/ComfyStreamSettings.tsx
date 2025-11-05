import { useState, useEffect } from "react";
import { Label } from "./ui/label";
import { Input } from "./ui/input";
import { Button } from "./ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "./ui/select";
import { Slider } from "./ui/slider";
import { Switch } from "./ui/switch";
import { toast } from "sonner";
import {
  getComfyStreamWorkflows,
  getComfyStreamWorkflow,
  getComfyStreamNodes,
  updateComfyStreamNodes,
  getComfyStreamState,
  type WorkflowMetadata,
  type NodeMetadata,
  type NodeInputMetadata,
} from "../lib/api";

interface ComfyStreamSettingsProps {
  workflow: Record<string, unknown> | null;
  onWorkflowChange: (workflow: Record<string, unknown>) => void;
  isStreaming: boolean;
}

export function ComfyStreamSettings({
  workflow,
  onWorkflowChange,
  isStreaming,
}: ComfyStreamSettingsProps) {
  const [workflows, setWorkflows] = useState<WorkflowMetadata[]>([]);
  const [selectedWorkflowId, setSelectedWorkflowId] = useState<string>("");
  const [loadingWorkflows, setLoadingWorkflows] = useState(false);
  const [loadingWorkflow, setLoadingWorkflow] = useState(false);

  // Auto-detected ComfyUI workspace path from backend
  const [detectedCwd, setDetectedCwd] = useState<string | null>(null);

  // Node editor state
  const [nodes, setNodes] = useState<
    Record<string, Record<string, NodeMetadata>>
  >({});
  const [loadingNodes, setLoadingNodes] = useState(false);
  const [nodeUpdates, setNodeUpdates] = useState<
    Record<string, Record<string, string | number | boolean>>
  >({});

  // Load available workflows on mount
  useEffect(() => {
    const loadWorkflows = async () => {
      try {
        setLoadingWorkflows(true);
        const response = await getComfyStreamWorkflows();
        setWorkflows(response.workflows);
      } catch (error) {
        console.error("Failed to load workflows:", error);
        toast.error("Failed to load workflows", {
          description: error instanceof Error ? error.message : "Unknown error",
        });
      } finally {
        setLoadingWorkflows(false);
      }
    };

    loadWorkflows();
  }, []);

  // Load nodes info and state when streaming starts
  useEffect(() => {
    if (isStreaming && workflow) {
      loadNodesInfo();
      loadComfyStreamState();
    }
  }, [isStreaming, workflow]);

  const loadComfyStreamState = async () => {
    try {
      const state = await getComfyStreamState();
      setDetectedCwd(state.cwd);
    } catch (error) {
      console.error("Failed to load ComfyStream state:", error);
    }
  };

  const loadNodesInfo = async () => {
    try {
      setLoadingNodes(true);
      const response = await getComfyStreamNodes();
      setNodes(response.nodes);
    } catch (error) {
      console.error("Failed to load nodes:", error);
      toast.error("Failed to load node information", {
        description: error instanceof Error ? error.message : "Unknown error",
      });
    } finally {
      setLoadingNodes(false);
    }
  };

  const handleWorkflowSelect = async (workflowId: string) => {
    try {
      setLoadingWorkflow(true);
      setSelectedWorkflowId(workflowId);
      const response = await getComfyStreamWorkflow(workflowId);
      onWorkflowChange(response.workflow);
      toast.success("Workflow loaded", {
        description: `Loaded ${response.metadata?.name || workflowId}`,
      });
    } catch (error) {
      console.error("Failed to load workflow:", error);
      toast.error("Failed to load workflow", {
        description: error instanceof Error ? error.message : "Unknown error",
      });
    } finally {
      setLoadingWorkflow(false);
    }
  };

  const handleNodeUpdate = (
    nodeId: string,
    paramName: string,
    value: string | number | boolean
  ) => {
    setNodeUpdates(prev => ({
      ...prev,
      [nodeId]: {
        ...(prev[nodeId] || {}),
        [paramName]: value,
      },
    }));
  };

  const applyNodeUpdates = async () => {
    if (Object.keys(nodeUpdates).length === 0) {
      toast.info("No changes to apply");
      return;
    }

    try {
      await updateComfyStreamNodes(nodeUpdates);
      toast.success("Node parameters updated");
      setNodeUpdates({});
    } catch (error) {
      console.error("Failed to update nodes:", error);
      toast.error("Failed to update nodes", {
        description: error instanceof Error ? error.message : "Unknown error",
      });
    }
  };

  const renderNodeInput = (
    nodeId: string,
    inputName: string,
    inputMeta: NodeInputMetadata
  ) => {
    const currentValue = nodeUpdates[nodeId]?.[inputName];
    const displayValue =
      currentValue !== undefined ? currentValue : inputMeta.value;

    // Handle combo/select inputs
    if (inputMeta.type === "combo" && Array.isArray(inputMeta.value)) {
      return (
        <div key={`${nodeId}-${inputName}`} className="space-y-2">
          <Label className="text-xs">{inputName}</Label>
          <Select
            value={String(displayValue)}
            onValueChange={value => handleNodeUpdate(nodeId, inputName, value)}
            disabled={!isStreaming}
          >
            <SelectTrigger className="h-8">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {inputMeta.value.map(option => (
                <SelectItem key={String(option)} value={String(option)}>
                  {String(option)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      );
    }

    // Handle numeric inputs with slider
    if (
      (inputMeta.type === "INT" || inputMeta.type === "FLOAT") &&
      inputMeta.min !== undefined &&
      inputMeta.max !== undefined
    ) {
      const numValue = Number(displayValue) || 0;
      return (
        <div key={`${nodeId}-${inputName}`} className="space-y-2">
          <div className="flex justify-between items-center">
            <Label className="text-xs">{inputName}</Label>
            <span className="text-xs text-muted-foreground">
              {numValue.toFixed(inputMeta.type === "FLOAT" ? 2 : 0)}
            </span>
          </div>
          <Slider
            value={[numValue]}
            onValueChange={values =>
              handleNodeUpdate(nodeId, inputName, values[0])
            }
            min={inputMeta.min}
            max={inputMeta.max}
            step={inputMeta.type === "FLOAT" ? 0.01 : 1}
            disabled={!isStreaming}
            className="py-1"
          />
        </div>
      );
    }

    // Handle boolean inputs
    if (inputMeta.type === "BOOLEAN") {
      return (
        <div
          key={`${nodeId}-${inputName}`}
          className="flex items-center justify-between space-y-2"
        >
          <Label className="text-xs">{inputName}</Label>
          <Switch
            checked={Boolean(displayValue)}
            onCheckedChange={(checked: boolean) =>
              handleNodeUpdate(nodeId, inputName, checked)
            }
            disabled={!isStreaming}
          />
        </div>
      );
    }

    // Handle string/other inputs
    return (
      <div key={`${nodeId}-${inputName}`} className="space-y-2">
        <Label className="text-xs">{inputName}</Label>
        <Input
          type={
            inputMeta.type === "INT" || inputMeta.type === "FLOAT"
              ? "number"
              : "text"
          }
          value={String(displayValue || "")}
          onChange={e => {
            const value =
              inputMeta.type === "INT" || inputMeta.type === "FLOAT"
                ? Number(e.target.value)
                : e.target.value;
            handleNodeUpdate(nodeId, inputName, value);
          }}
          disabled={!isStreaming}
          className="h-8"
        />
      </div>
    );
  };

  return (
    <div className="space-y-4">
      {/* ComfyUI Workspace Path (Auto-detected, Read-only) */}
      {detectedCwd && (
        <div className="space-y-2">
          <Label>ComfyUI Workspace Path (Auto-detected)</Label>
          <Input
            type="text"
            value={detectedCwd}
            readOnly
            disabled
            className="bg-muted"
          />
          <p className="text-xs text-muted-foreground">
            Auto-detected from COMFYUI_WORKSPACE env var or 'comfy which'
            command
          </p>
        </div>
      )}

      {/* Workflow Selector */}
      <div className="space-y-2">
        <Label>Workflow</Label>
        <Select
          value={selectedWorkflowId}
          onValueChange={handleWorkflowSelect}
          disabled={isStreaming || loadingWorkflows || loadingWorkflow}
        >
          <SelectTrigger>
            <SelectValue
              placeholder={
                loadingWorkflows ? "Loading workflows..." : "Select a workflow"
              }
            />
          </SelectTrigger>
          <SelectContent>
            {workflows.map(wf => (
              <SelectItem key={wf.id} value={wf.id}>
                {wf.name}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <p className="text-xs text-muted-foreground">
          Select a workflow from the registry or upload your own
        </p>
      </div>

      {/* File Upload for Custom Workflow */}
      <div className="space-y-2">
        <Label>Or Upload Custom Workflow</Label>
        <Input
          type="file"
          accept=".json"
          onChange={e => {
            const file = e.target.files?.[0];
            if (file) {
              const reader = new FileReader();
              reader.onload = event => {
                try {
                  const workflow = JSON.parse(event.target?.result as string);
                  onWorkflowChange(workflow);
                  toast.success("Workflow uploaded");
                } catch {
                  toast.error("Invalid workflow file");
                }
              };
              reader.readAsText(file);
            }
          }}
          disabled={isStreaming}
        />
      </div>

      {/* Dynamic Node Editor - Only show when streaming */}
      {isStreaming && Object.keys(nodes).length > 0 && (
        <div className="space-y-4 pt-4 border-t">
          <div className="flex justify-between items-center">
            <Label>Workflow Parameters</Label>
            <Button
              size="sm"
              onClick={applyNodeUpdates}
              disabled={Object.keys(nodeUpdates).length === 0 || loadingNodes}
            >
              Apply Changes
            </Button>
          </div>

          {loadingNodes ? (
            <p className="text-sm text-muted-foreground">
              Loading node information...
            </p>
          ) : (
            <div className="space-y-4 max-h-96 overflow-y-auto">
              {Object.entries(nodes).map(([promptIdx, promptNodes]) => (
                <div key={promptIdx}>
                  {Object.entries(promptNodes).map(([nodeId, nodeMeta]) => {
                    const editableInputs = Object.entries(
                      nodeMeta.inputs
                    ).filter(
                      ([, inputMeta]) =>
                        ![
                          "IMAGE",
                          "LATENT",
                          "MODEL",
                          "CLIP",
                          "VAE",
                          "CONDITIONING",
                        ].includes(inputMeta.type)
                    );

                    if (editableInputs.length === 0) return null;

                    return (
                      <div
                        key={nodeId}
                        className="space-y-3 p-3 bg-muted/30 rounded-lg"
                      >
                        <h4 className="text-sm font-medium">
                          {nodeMeta.class_type} (Node {nodeId})
                        </h4>
                        {editableInputs.map(([inputName, inputMeta]) =>
                          renderNodeInput(nodeId, inputName, inputMeta)
                        )}
                      </div>
                    );
                  })}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
