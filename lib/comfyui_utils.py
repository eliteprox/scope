"""Utilities for ComfyUI workspace detection and configuration."""

import logging
import os
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# ComfyStream installation details (should match pyproject.toml dependency)
COMFYSTREAM_REPO = "https://github.com/livepeer/comfystream.git"
COMFYSTREAM_COMMIT = "2cdea1046231895b4f5f48a1f8a95d4a1e0a657c"


def get_comfyui_workspace() -> str:
    """
    Get the ComfyUI workspace directory path.

    Priority:
    1. COMFYUI_WORKSPACE environment variable
    2. COMFY_WORKSPACE environment variable
    3. Output from `comfy which` command
    4. Fallback to error

    Returns:
        str: Path to ComfyUI workspace directory

    Raises:
        RuntimeError: If ComfyUI workspace cannot be detected
    """
    # Check environment variables
    workspace = os.getenv("COMFYUI_WORKSPACE") or os.getenv("COMFY_WORKSPACE")
    if workspace:
        workspace_path = Path(workspace)
        if workspace_path.exists() and workspace_path.is_dir():
            logger.info(f"Using ComfyUI workspace from environment: {workspace}")
            return str(workspace_path)
        else:
            logger.warning(
                f"Environment variable points to non-existent directory: {workspace}"
            )

    # Try `comfy which` command
    try:
        result = subprocess.run(
            ["comfy", "which"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )

        if result.returncode == 0:
            # Parse output - typically "Target ComfyUI path: /path/to/ComfyUI"
            output = result.stdout.strip()
            if ":" in output:
                # Extract path after the colon
                workspace = output.split(":", 1)[1].strip()
            else:
                # Assume the entire output is the path
                workspace = output

            workspace_path = Path(workspace)
            if workspace_path.exists() and workspace_path.is_dir():
                logger.info(
                    f"Detected ComfyUI workspace via 'comfy which': {workspace}"
                )
                return str(workspace_path)
            else:
                logger.warning(
                    f"'comfy which' returned non-existent directory: {workspace}"
                )
        else:
            logger.debug(f"'comfy which' failed: {result.stderr}")

    except FileNotFoundError:
        logger.debug("'comfy' command not found in PATH")
    except subprocess.TimeoutExpired:
        logger.warning("'comfy which' command timed out")
    except Exception as e:
        logger.debug(f"Error running 'comfy which': {e}")

    # No workspace found
    raise RuntimeError(
        "Could not detect ComfyUI workspace. Please set COMFYUI_WORKSPACE "
        "or COMFY_WORKSPACE environment variable, or install comfy-cli "
        "and ensure ComfyUI is configured."
    )


def validate_comfyui_workspace(workspace_path: str) -> bool:
    """
    Validate that a path is a valid ComfyUI workspace.

    Args:
        workspace_path: Path to validate

    Returns:
        bool: True if valid, False otherwise
    """
    path = Path(workspace_path)

    # Check if directory exists
    if not path.exists() or not path.is_dir():
        logger.warning(f"Workspace path does not exist or is not a directory: {path}")
        return False

    # Check for ComfyUI markers (custom_nodes directory is a good indicator)
    custom_nodes = path / "custom_nodes"
    if not custom_nodes.exists():
        logger.warning(f"No custom_nodes directory found in {path}")
        return False

    return True


def ensure_comfystream_installed(workspace_path: str) -> bool:
    """
    Ensure comfystream is installed in the ComfyUI custom_nodes directory.
    If not present, clone it from GitHub at the specified commit.

    Args:
        workspace_path: Path to ComfyUI workspace

    Returns:
        bool: True if comfystream is available, False if installation failed

    Raises:
        RuntimeError: If installation fails
    """
    path = Path(workspace_path)
    custom_nodes = path / "custom_nodes"
    comfystream_path = custom_nodes / "comfystream"

    logger.info("=" * 80)
    logger.info(f"ComfyUI Workspace Path: {workspace_path}")
    logger.info(f"Custom Nodes Directory: {custom_nodes}")
    logger.info(f"Looking for ComfyStream at: {comfystream_path}")
    logger.info(f"Custom nodes directory exists: {custom_nodes.exists()}")
    logger.info(f"ComfyStream path exists: {comfystream_path.exists()}")

    # Check if comfystream already exists
    if comfystream_path.exists():
        # Check if it has the expected structure
        init_file = comfystream_path / "__init__.py"
        logger.info(f"ComfyStream __init__.py exists: {init_file.exists()}")

        # List files in comfystream directory
        if comfystream_path.is_dir():
            files = list(comfystream_path.iterdir())
            logger.info(
                f"Files in comfystream directory: {[f.name for f in files[:10]]}"
            )

        logger.info(f"✓ ComfyStream found at {comfystream_path}")
        logger.info("=" * 80)
        return True

    # comfystream not found, attempt to install it
    logger.info(f"ComfyStream not found in {custom_nodes}")
    logger.info(f"Installing from {COMFYSTREAM_REPO}@{COMFYSTREAM_COMMIT}")
    logger.info("=" * 80)

    try:
        # Clone the repository
        logger.info(f"Cloning comfystream to {comfystream_path}...")
        subprocess.run(
            ["git", "clone", COMFYSTREAM_REPO, str(comfystream_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )

        # Checkout the specific commit
        logger.info(f"Checking out commit {COMFYSTREAM_COMMIT}...")
        subprocess.run(
            ["git", "checkout", COMFYSTREAM_COMMIT],
            cwd=str(comfystream_path),
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )

        # Install as editable so it's available as a Python package
        logger.info("Installing comfystream as editable package...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-e", str(comfystream_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )

        logger.info(f"ComfyStream successfully installed at {comfystream_path}")
        return True

    except subprocess.CalledProcessError as e:
        error_msg = f"Failed to install comfystream: {e.stderr if e.stderr else str(e)}"
        logger.error(error_msg)
        # Clean up partial installation
        if comfystream_path.exists():
            import shutil

            try:
                shutil.rmtree(comfystream_path)
                logger.info(f"Cleaned up partial installation at {comfystream_path}")
            except Exception as cleanup_error:
                logger.warning(
                    f"Failed to clean up {comfystream_path}: {cleanup_error}"
                )
        raise RuntimeError(error_msg) from e

    except subprocess.TimeoutExpired as e:
        error_msg = "Git operation timed out while installing comfystream"
        logger.error(error_msg)
        # Clean up partial installation
        if comfystream_path.exists():
            import shutil

            try:
                shutil.rmtree(comfystream_path)
            except Exception:
                pass
        raise RuntimeError(error_msg) from e

    except Exception as e:
        error_msg = f"Unexpected error installing comfystream: {str(e)}"
        logger.error(error_msg)
        raise RuntimeError(error_msg) from e
