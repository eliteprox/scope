import { useState, useEffect } from "react";
import { getComfyStreamState, type ComfyStreamStateResponse } from "../lib/api";

interface UseComfyStreamStateOptions {
  enabled: boolean; // Whether to fetch state (e.g., when pipeline is comfystream and loaded)
}

export function useComfyStreamState(options: UseComfyStreamStateOptions) {
  const { enabled } = options;
  const [state, setState] = useState<ComfyStreamStateResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!enabled) {
      setState(null);
      setError(null);
      return;
    }

    const fetchState = async () => {
      try {
        setLoading(true);
        setError(null);
        const stateData = await getComfyStreamState();
        setState(stateData);
      } catch (err) {
        const errorMessage =
          err instanceof Error ? err.message : "Failed to fetch state";
        console.error("Failed to fetch ComfyStream state:", errorMessage);
        setError(errorMessage);
        setState(null);
      } finally {
        setLoading(false);
      }
    };

    fetchState();
  }, [enabled]);

  return {
    state,
    loading,
    error,
    cwd: state?.cwd,
    currentWorkflow: state?.current_workflow,
    capabilities: state?.workflow_capabilities,
  };
}
