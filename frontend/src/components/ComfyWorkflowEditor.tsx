import { useMemo, useState } from "react";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "./ui/select";
import { Button } from "./ui/button";
import { Input } from "./ui/input";
import { Toggle } from "./ui/toggle";
import { Badge } from "./ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "./ui/card";
import { Spinner } from "./ui/spinner";
import { uploadComfyImage } from "../lib/api";
import type {
  ComfyWorkflowApiItem,
  ComfyWorkflowGraph,
  ComfyWorkflowNode,
} from "../types";

interface ComfyWorkflowEditorProps {
  workflows: ComfyWorkflowApiItem[];
  isLoading?: boolean;
  error?: string | null;
  selectedWorkflowId?: string;
  selectedWorkflow?: ComfyWorkflowGraph;
  selectedWorkflowName?: string;
  overrides?: Record<string, unknown>;
  onSelectWorkflow: (
    workflowId: string,
    workflow: ComfyWorkflowGraph,
    name: string
  ) => void;
  onOverridesChange: (overrides: Record<string, unknown>) => void;
  onRefresh?: () => void;
}

function isConnectionValue(value: unknown): boolean {
  return (
    Array.isArray(value) &&
    value.length === 2 &&
    typeof value[1] === "number"
  );
}

function parseWorkflow(
  prompts: string | Record<string, ComfyWorkflowNode>
): ComfyWorkflowGraph | null {
  try {
    // The API may return prompts as an already-parsed object or as a JSON string
    const parsed =
      typeof prompts === "string"
        ? (JSON.parse(prompts) as ComfyWorkflowGraph)
        : (prompts as ComfyWorkflowGraph);
    if (parsed && typeof parsed === "object") {
      return parsed;
    }
    return null;
  } catch (error) {
    console.error("ComfyWorkflowEditor: failed to parse workflow", error);
    return null;
  }
}

export function ComfyWorkflowEditor({
  workflows,
  isLoading = false,
  error,
  selectedWorkflowId,
  selectedWorkflow,
  selectedWorkflowName,
  overrides = {},
  onSelectWorkflow,
  onOverridesChange,
  onRefresh,
}: ComfyWorkflowEditorProps) {
  const [parseError, setParseError] = useState<string | null>(null);
  const [uploading, setUploading] = useState<Record<string, boolean>>({});
  const [uploadError, setUploadError] = useState<string | null>(null);

  const workflowOptions = useMemo(
    () =>
      workflows.map(item => ({
        id: item.id,
        name: item.name,
        raw: item,
      })),
    [workflows]
  );

  const currentWorkflow = useMemo(() => {
    if (selectedWorkflow) return selectedWorkflow;
    if (!selectedWorkflowId) return null;
    const item = workflows.find(w => w.id === selectedWorkflowId);
    if (!item) return null;
    return parseWorkflow(item.prompts);
  }, [selectedWorkflow, selectedWorkflowId, workflows]);

  const handleWorkflowChange = (workflowId: string) => {
    const item = workflows.find(w => w.id === workflowId);
    if (!item) return;
    const parsed = parseWorkflow(item.prompts);
    if (!parsed) {
      setParseError("Failed to parse workflow JSON");
      return;
    }
    setParseError(null);
    onSelectWorkflow(workflowId, parsed, item.name);
  };

  const updateOverride = (
    nodeId: string,
    inputKey: string,
    newValue: unknown
  ) => {
    const updated = { ...overrides };
    const key = `${nodeId}.${inputKey}`;
    if (newValue === undefined || newValue === null) {
      delete updated[key];
    } else {
      updated[key] = newValue;
    }
    onOverridesChange(updated);
  };

  const resetOverrides = () => {
    onOverridesChange({});
  };

  const renderControl = (
    nodeId: string,
    inputKey: string,
    value: unknown,
    node: ComfyWorkflowNode
  ) => {
    const overrideKey = `${nodeId}.${inputKey}`;
    const currentValue =
      overrides[overrideKey] !== undefined ? overrides[overrideKey] : value;

    if (typeof value === "boolean") {
      return (
        <Toggle
          pressed={Boolean(currentValue)}
          onPressedChange={checked => updateOverride(nodeId, inputKey, checked)}
          size="sm"
          variant="outline"
          className="h-8"
        >
          {currentValue ? "ON" : "OFF"}
        </Toggle>
      );
    }

    if (typeof value === "number") {
      return (
        <Input
          type="number"
          value={currentValue as number}
          onChange={e => {
            const raw = e.target.value;
            const parsed = raw === "" ? undefined : Number(raw);
            updateOverride(nodeId, inputKey, parsed);
          }}
          className="h-8"
        />
      );
    }

    if (typeof value === "string") {
      const isLoadImageNode =
        node.class_type.toLowerCase().includes("loadimage") &&
        inputKey.toLowerCase() === "image";

      if (isLoadImageNode) {
        const busy = uploading[overrideKey] || false;
        return (
          <div className="flex items-center gap-2">
            <Input
              type="text"
              value={(currentValue as string) ?? ""}
              onChange={e => updateOverride(nodeId, inputKey, e.target.value)}
              className="h-8"
              placeholder="filename in ComfyUI/input"
            />
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={busy}
              onClick={async () => {
                setUploadError(null);
                const input = document.createElement("input");
                input.type = "file";
                input.accept = ".png,.jpg,.jpeg,.webp,.bmp";
                input.onchange = async evt => {
                  const file = (evt.target as HTMLInputElement).files?.[0];
                  if (!file) return;
                  const key = overrideKey;
                  setUploading(prev => ({ ...prev, [key]: true }));
                  try {
                    const result = await uploadComfyImage(file);
                    updateOverride(nodeId, inputKey, result.filename);
                  } catch (err) {
                    const msg =
                      err instanceof Error
                        ? err.message
                        : "Failed to upload image";
                    setUploadError(msg);
                    console.error(msg);
                  } finally {
                    setUploading(prev => {
                      const next = { ...prev };
                      delete next[key];
                      return next;
                    });
                  }
                };
                input.click();
              }}
            >
              {busy ? "Uploading..." : "Upload"}
            </Button>
          </div>
        );
      }

      return (
        <Input
          type="text"
          value={(currentValue as string) ?? ""}
          onChange={e => updateOverride(nodeId, inputKey, e.target.value)}
          className="h-8"
        />
      );
    }

    if (Array.isArray(value) || typeof value === "object") {
      // Render as editable JSON string
      const serialized =
        typeof currentValue === "string"
          ? (currentValue as string)
          : JSON.stringify(currentValue ?? value);
      return (
        <Input
          type="text"
          value={serialized}
          onChange={e => updateOverride(nodeId, inputKey, e.target.value)}
          className="h-8"
        />
      );
    }

    return (
      <Input
        type="text"
        value={String(currentValue)}
        onChange={e => updateOverride(nodeId, inputKey, e.target.value)}
        className="h-8"
      />
    );
  };

  return (
    <Card className="border border-dashed">
      <CardHeader className="space-y-2">
        <div className="flex items-center justify-between gap-2">
          <CardTitle className="text-sm font-semibold">
            Comfy Workflow
          </CardTitle>
          <div className="flex items-center gap-2">
            {onRefresh && (
              <Button
                variant="outline"
                size="sm"
                onClick={onRefresh}
                disabled={isLoading}
              >
                Refresh
              </Button>
            )}
            <Button
              variant="outline"
              size="sm"
              onClick={resetOverrides}
              disabled={!overrides || Object.keys(overrides).length === 0}
            >
              Reset overrides
            </Button>
          </div>
        </div>
        <div className="flex flex-col gap-2">
          <Select
            value={selectedWorkflowId ?? ""}
            onValueChange={handleWorkflowChange}
            disabled={isLoading}
          >
            <SelectTrigger className="w-full h-9">
              <SelectValue placeholder="Select a Comfy workflow" />
            </SelectTrigger>
            <SelectContent>
              {workflowOptions.map(item => (
                <SelectItem key={item.id} value={item.id}>
                  {item.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {isLoading && (
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <Spinner className="h-4 w-4" />
              Loading workflows...
            </div>
          )}
          {(error || parseError) && (
            <p className="text-xs text-red-500">
              {parseError || error}
            </p>
          )}
          {selectedWorkflowName && (
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <Badge variant="outline">Selected</Badge>
              <span className="truncate">{selectedWorkflowName}</span>
            </div>
          )}
        </div>
      </CardHeader>
      <CardContent className="space-y-3">
        {!currentWorkflow && (
          <p className="text-xs text-muted-foreground">
            Choose a workflow to view and override node inputs.
          </p>
        )}
        {uploadError && (
          <p className="text-xs text-red-500">{uploadError}</p>
        )}
        {currentWorkflow && (
          <div className="space-y-4">
            {Object.entries(currentWorkflow).map(([nodeId, node]) => {
              const inputEntries = Object.entries(node.inputs).filter(
                ([, val]) => !isConnectionValue(val)
              );

              if (inputEntries.length === 0) {
                return null;
              }

              return (
                <div
                  key={nodeId}
                  className="rounded-lg border p-3 bg-muted/40 space-y-2"
                >
                  <div className="flex items-center justify-between">
                    <div>
                      <p className="text-sm font-semibold">
                        {node._meta?.title || node.class_type}
                      </p>
                      <p className="text-[11px] text-muted-foreground">
                        Node {nodeId} � {node.class_type}
                      </p>
                    </div>
                    <Badge variant="outline">Inputs</Badge>
                  </div>
                  <div className="h-px bg-border" />
                  <div className="space-y-3">
                    {inputEntries.map(([inputKey, value]) => (
                      <div
                        key={inputKey}
                        className="grid grid-cols-[140px,1fr] gap-2 items-center"
                      >
                        <div className="text-xs text-foreground font-medium truncate">
                          {inputKey}
                        </div>
                        <div>
                          {renderControl(nodeId, inputKey, value, node)}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
