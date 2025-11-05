#!/usr/bin/env python3
"""Setup script for ComfyStream integration."""

import argparse
import sys
from pathlib import Path

# Add lib to path so we can import comfystream_installer
sys.path.insert(0, str(Path(__file__).parent / "lib"))

from comfystream_installer import setup_comfystream


def main():
    """Run ComfyStream setup."""
    parser = argparse.ArgumentParser(
        description="Set up ComfyStream integration for Scope"
    )
    parser.add_argument(
        "--workspace",
        type=str,
        help="Path to existing ComfyUI workspace (optional, will auto-detect if not provided)",
    )

    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("ComfyStream Setup")
    print("=" * 80)
    print("\nSetting up ComfyStream integration...")
    print("This will:")
    print("  1. Detect existing ComfyUI installation (or use --workspace path)")
    print("  2. Clone comfystream to ComfyUI/custom_nodes (if not present)")
    print("  3. Install comfystream in Scope's venv as editable")
    print()

    if args.workspace:
        print(f"Using provided workspace: {args.workspace}\n")

    success = setup_comfystream(workspace_path=args.workspace)

    if success:
        print("\n✅ ComfyStream setup completed successfully!")
        print("\nYou can now use the 'comfystream' pipeline in Scope.")
        print("Start Scope with: uv run daydream-scope")
        return 0
    else:
        print("\n❌ ComfyStream setup failed.")
        print("\nPlease check the error messages above.")
        print(
            "Scope will still work, but the comfystream pipeline will not be available."
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
