"""Pipeline availability detection."""

import logging

logger = logging.getLogger(__name__)

# Base pipelines that are always available
BASE_PIPELINES = [
    "streamdiffusionv2",
    "longlive",
    "krea-realtime-video",
    "passthrough",
]


def is_comfystream_available() -> bool:
    """
    Check if comfystream is installed and configured.

    Returns:
        True if comfystream is available, False otherwise
    """
    try:
        # Try to import comfystream
        import comfystream  # noqa: F401

        from lib.comfystream_installer import detect_comfyui_workspace

        workspace = detect_comfyui_workspace()
        if not workspace:
            logger.debug("ComfyUI workspace not found")
            return False

        # Check if comfystream exists in custom_nodes
        comfystream_path = workspace / "custom_nodes" / "comfystream"
        if not comfystream_path.exists():
            logger.debug(f"ComfyStream not found at {comfystream_path}")
            return False

        return True

    except ImportError:
        logger.debug("ComfyStream not importable")
        return False
    except Exception as e:
        logger.debug(f"ComfyStream availability check failed: {e}")
        return False


def get_available_pipelines() -> list[str]:
    """
    Return list of available pipeline IDs.

    Returns:
        List of pipeline IDs that are currently available
    """
    pipelines = BASE_PIPELINES.copy()

    # Check if comfystream is available
    if is_comfystream_available():
        pipelines.append("comfystream")
        logger.debug("ComfyStream pipeline is available")
    else:
        logger.debug("ComfyStream pipeline is not available")

    return pipelines


def get_pipeline_info() -> dict[str, dict]:
    """
    Get information about available pipelines.

    Returns:
        Dictionary mapping pipeline IDs to their info
    """
    available = get_available_pipelines()
    return {
        "available_pipelines": available,
        "comfystream_available": "comfystream" in available,
    }
