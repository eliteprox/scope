"""ComfyStream installation and setup utilities."""

import logging
import shutil
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# ComfyStream installation details (should match pyproject.toml dependency)
COMFYSTREAM_REPO = "https://github.com/livepeer/comfystream.git"
COMFYSTREAM_COMMIT = "2cdea1046231895b4f5f48a1f8a95d4a1e0a657c"


def detect_comfyui_workspace() -> Path | None:
    """
    Detect ComfyUI workspace directory.

    Priority:
    1. COMFYUI_WORKSPACE environment variable
    2. COMFY_WORKSPACE environment variable
    3. Output from `comfy which` command

    Returns:
        Path to ComfyUI workspace or None if not found
    """
    import os

    # Check environment variables
    workspace = os.getenv("COMFYUI_WORKSPACE") or os.getenv("COMFY_WORKSPACE")
    if workspace:
        workspace_path = Path(workspace)
        if workspace_path.exists() and workspace_path.is_dir():
            logger.info(f"Found ComfyUI workspace from environment: {workspace}")
            return workspace_path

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
            output = result.stdout.strip()
            if ":" in output:
                workspace = output.split(":", 1)[1].strip()
            else:
                workspace = output

            workspace_path = Path(workspace)
            if workspace_path.exists() and workspace_path.is_dir():
                logger.info(
                    f"Detected ComfyUI workspace via 'comfy which': {workspace}"
                )
                return workspace_path

    except (FileNotFoundError, subprocess.TimeoutExpired, Exception) as e:
        logger.debug(f"Could not detect via 'comfy which': {e}")

    return None


def ensure_comfy_cli_installed() -> bool:
    """
    Ensure comfy-cli is installed.

    Returns:
        True if comfy-cli is available

    Raises:
        RuntimeError: If comfy-cli installation fails
    """
    if shutil.which("comfy"):
        return True

    logger.info("comfy-cli not found, installing...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "comfy-cli"],
            check=True,
            capture_output=True,
            text=True,
        )
        logger.info("comfy-cli installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Failed to install comfy-cli: {e.stderr}") from e


def ensure_comfystream_cloned(workspace: Path) -> Path:
    """
    Ensure comfystream is cloned in ComfyUI custom_nodes.

    Args:
        workspace: Path to ComfyUI workspace

    Returns:
        Path to comfystream directory

    Raises:
        RuntimeError: If cloning fails
    """
    comfystream_path = workspace / "custom_nodes" / "comfystream"

    # Check if custom_nodes directory exists
    custom_nodes = workspace / "custom_nodes"
    if not custom_nodes.exists():
        logger.info(f"Creating custom_nodes directory at {custom_nodes}")
        custom_nodes.mkdir(parents=True)

    # Clone comfystream if not present
    if not comfystream_path.exists():
        logger.info(f"Cloning comfystream to {comfystream_path}")
        try:
            subprocess.run(
                ["git", "clone", COMFYSTREAM_REPO, str(comfystream_path)],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )

            # Checkout specific commit
            logger.info(f"Checking out commit {COMFYSTREAM_COMMIT}")
            subprocess.run(
                ["git", "checkout", COMFYSTREAM_COMMIT],
                cwd=str(comfystream_path),
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            logger.info("ComfyStream cloned successfully")
        except subprocess.CalledProcessError as e:
            # Clean up on failure
            if comfystream_path.exists():
                shutil.rmtree(comfystream_path)
            raise RuntimeError(f"Failed to clone comfystream: {e.stderr}") from e
    else:
        logger.info(f"ComfyStream already exists at {comfystream_path}")

    return comfystream_path


def install_comfystream_in_scope(comfystream_path: Path) -> None:
    """
    Install comfystream as editable in Scope's venv.

    Args:
        comfystream_path: Path to comfystream in ComfyUI custom_nodes

    Raises:
        RuntimeError: If installation fails
    """
    logger.info("Installing comfystream in Scope's venv as editable...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-e", str(comfystream_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        logger.info("ComfyStream installed in Scope's venv")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Failed to install comfystream in Scope: {e.stderr}") from e


def setup_comfystream(workspace_path: Path | str | None = None) -> bool:
    """
    Complete ComfyStream setup process.

    Args:
        workspace_path: Optional explicit workspace path

    Returns:
        True if setup successful, False otherwise
    """
    try:
        logger.info("=" * 80)
        logger.info("Starting ComfyStream setup")
        logger.info("=" * 80)

        # Ensure comfy-cli is installed for workspace detection
        ensure_comfy_cli_installed()

        # Detect ComfyUI workspace
        if workspace_path:
            workspace = Path(workspace_path)
            if not workspace.exists() or not workspace.is_dir():
                raise RuntimeError(f"Workspace path does not exist: {workspace_path}")
            logger.info(f"Using provided workspace: {workspace}")
        else:
            workspace = detect_comfyui_workspace()
            if not workspace:
                raise RuntimeError(
                    "ComfyUI workspace not found. Please:\n"
                    "  1. Install ComfyUI using: comfy install\n"
                    "  2. Or set COMFYUI_WORKSPACE environment variable\n"
                    "  3. Or pass --workspace /path/to/ComfyUI"
                )
            logger.info(f"Detected ComfyUI workspace: {workspace}")

        # Ensure comfystream is cloned
        comfystream_path = ensure_comfystream_cloned(workspace)

        # Install comfystream in Scope's venv as editable
        install_comfystream_in_scope(comfystream_path)

        logger.info("=" * 80)
        logger.info("ComfyStream setup completed successfully!")
        logger.info(f"ComfyUI workspace: {workspace}")
        logger.info(f"ComfyStream path: {comfystream_path}")
        logger.info("ComfyStream installed in Scope's venv as editable")
        logger.info("=" * 80)

        return True

    except Exception as e:
        logger.error(f"ComfyStream setup failed: {e}")
        return False
