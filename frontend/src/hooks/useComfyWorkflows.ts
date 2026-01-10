import { useCallback, useEffect, useState } from "react";
import { getComfyWorkflows } from "../lib/api";
import type { ComfyWorkflowApiItem } from "../types";

export function useComfyWorkflows() {
  const [workflows, setWorkflows] = useState<ComfyWorkflowApiItem[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchWorkflows = useCallback(async () => {
    try {
      setIsLoading(true);
      const data = await getComfyWorkflows();
      setWorkflows(data);
      setError(null);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to load workflows";
      setError(message);
      console.error("useComfyWorkflows: failed to fetch workflows", err);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchWorkflows();
  }, [fetchWorkflows]);

  return {
    workflows,
    isLoading,
    error,
    refresh: fetchWorkflows,
  };
}
