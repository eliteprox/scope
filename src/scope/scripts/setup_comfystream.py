"""
Setup helper for ComfyStream integration.

Performs complete artifact preparation:
1. Clones ComfyUI if missing
2. Installs custom nodes from nodes.yaml
3. Downloads models via registered artifacts
4. Builds TensorRT engines for optimal performance
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

COMFYUI_WORKSPACE = Path.home() / "ComfyUI"
COMFYUI_REPO = "https://github.com/Comfy-Org/ComfyUI"
COMFYUI_VERSION = "v0.3.76"

# Resolve configs from scope repository
SCOPE_ROOT = Path(__file__).parent.parent.parent.parent
CONFIGS_DIR = SCOPE_ROOT / "docs" / "configs"
NODES_CONFIG = CONFIGS_DIR / "nodes-streamdiffusion.yaml"
BUILD_TARGETS_CONFIG = CONFIGS_DIR / "build_targets.yaml"

# TensorRT engine paths
TENSORRT_OUTPUT_DIR = COMFYUI_WORKSPACE / "output" / "tensorrt"
TENSORRT_MODELS_DIR = COMFYUI_WORKSPACE / "models" / "tensorrt"


def get_comfyui_env():
    """Get environment dict with COMFYUI_WORKSPACE set for subprocess calls.

    Note: We intentionally do NOT add the workspace to PYTHONPATH because
    build scripts should use the pip-installed ComfyUI package (comfyui),
    not the cloned workspace. The workspace is only for custom_nodes and models.
    """
    env = os.environ.copy()
    env["COMFYUI_WORKSPACE"] = str(COMFYUI_WORKSPACE)
    env["COMFYUI_CWD"] = str(COMFYUI_WORKSPACE)
    return env


def parse_args():
    parser = argparse.ArgumentParser(
        description="Setup ComfyStream: nodes, models, and TensorRT engines"
    )
    parser.add_argument(
        "--nodes-config",
        type=str,
        default="nodes.yaml",
        help="Nodes config file (default: nodes.yaml). Can be filename in docs/configs/ or absolute path",
    )
    parser.add_argument(
        "--nodes-only",
        action="store_true",
        help="Only install custom nodes, skip models and engines",
    )
    parser.add_argument(
        "--models-only",
        action="store_true",
        help="Only download models, skip nodes and engines",
    )
    parser.add_argument(
        "--engines-only",
        action="store_true",
        help="Only build TensorRT engines, skip nodes and models",
    )
    parser.add_argument(
        "--skip-engines",
        action="store_true",
        help="Skip building TensorRT engines (faster setup for testing)",
    )
    return parser.parse_args()


def setup_comfyui():
    """Clone ComfyUI repository at pinned version if missing, or checkout pinned version."""
    if not COMFYUI_WORKSPACE.exists():
        print(f"Cloning ComfyUI {COMFYUI_VERSION} to {COMFYUI_WORKSPACE}...")
        subprocess.run(
            [
                "git",
                "clone",
                "--branch",
                COMFYUI_VERSION,
                "--depth",
                "1",
                COMFYUI_REPO,
                str(COMFYUI_WORKSPACE),
            ],
            check=True,
        )
        print(f"✓ ComfyUI {COMFYUI_VERSION} cloned successfully")
    else:
        # Ensure we're on the correct version
        result = subprocess.run(
            ["git", "describe", "--tags", "--exact-match"],
            cwd=str(COMFYUI_WORKSPACE),
            capture_output=True,
            text=True,
        )
        current_version = result.stdout.strip() if result.returncode == 0 else None

        if current_version != COMFYUI_VERSION:
            print(f"Checking out ComfyUI {COMFYUI_VERSION}...")
            subprocess.run(
                ["git", "fetch", "--tags"],
                cwd=str(COMFYUI_WORKSPACE),
                check=True,
            )
            subprocess.run(
                ["git", "checkout", COMFYUI_VERSION],
                cwd=str(COMFYUI_WORKSPACE),
                check=True,
            )
            print(f"✓ ComfyUI updated to {COMFYUI_VERSION}")
        else:
            print(
                f"✓ ComfyUI {COMFYUI_VERSION} already installed at {COMFYUI_WORKSPACE}"
            )


def setup_nodes(config_path: Path):
    """Install custom nodes using specified config."""
    if not config_path.exists():
        raise RuntimeError(
            f"Config not found: {config_path}\nEnsure the config file exists."
        )

    print(f"\n=== Installing Custom Nodes (config: {config_path.name}) ===")

    # Find comfystream repo and run setup_nodes directly as a script
    # Look for comfystream in common locations
    comfystream_paths = [
        Path(__file__).parent.parent.parent.parent.parent
        / "comfystream",  # sibling repo
        Path.home() / "repos" / "comfystream",
        Path.home() / "comfystream",
    ]

    setup_nodes_script = None
    for comfystream_path in comfystream_paths:
        candidate = (
            comfystream_path / "src" / "comfystream" / "scripts" / "setup_nodes.py"
        )
        if candidate.exists():
            setup_nodes_script = candidate
            break

    if not setup_nodes_script:
        raise RuntimeError(
            "Could not find comfystream setup_nodes.py script. "
            f"Searched in: {[str(p) for p in comfystream_paths]}"
        )

    # Run setup_nodes directly as a script to avoid triggering comfystream package imports
    subprocess.run(
        [
            sys.executable,
            str(setup_nodes_script),
            "--workspace",
            str(COMFYUI_WORKSPACE),
            "--config",
            str(config_path),
        ],
        check=True,
    )
    print("✓ Custom nodes installed successfully")


def setup_models():
    """Download models using registered artifacts."""
    print("\n=== Downloading Models (registered artifacts) ===")

    # Use Scope's standard artifact downloader
    from scope.server.download_models import download_models

    download_models("comfystream")

    print("✓ Models downloaded successfully")


def build_dreamshaper_engines():
    """Build static and dynamic TensorRT engines for Dreamshaper."""
    dreamshaper_model = (
        COMFYUI_WORKSPACE / "models" / "unet" / "dreamshaper-8-dmd-1kstep.safetensors"
    )

    if not dreamshaper_model.exists():
        print(
            f"⚠ Dreamshaper model not found at {dreamshaper_model}, skipping engine builds"
        )
        return

    TENSORRT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== Building Dreamshaper TensorRT Engines ===")

    # Define engine configurations
    engine_configs = [
        {
            "name": "Square (512x512)",
            "path": TENSORRT_OUTPUT_DIR
            / "static-dreamshaper8_SD15_$stat-b-1-h-512-w-512_00001_.engine",
            "args": ["--width", "512", "--height", "512"],
        },
        {
            "name": "Portrait (384x704)",
            "path": TENSORRT_OUTPUT_DIR
            / "static-dreamshaper8_SD15_$stat-b-1-h-704-w-384_00001_.engine",
            "args": ["--width", "384", "--height", "704"],
        },
        {
            "name": "Landscape (704x384)",
            "path": TENSORRT_OUTPUT_DIR
            / "static-dreamshaper8_SD15_$stat-b-1-h-384-w-704_00001_.engine",
            "args": ["--width", "704", "--height", "384"],
        },
    ]

    # Build static engines
    for config in engine_configs:
        if config["path"].exists():
            print(f"✓ Engine already exists: {config['name']}")
            continue

        print(f"Building {config['name']} engine...")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "comfystream.scripts.build_trt",
                "--workspace",
                str(COMFYUI_WORKSPACE),
                "--model",
                str(dreamshaper_model),
                "--out-engine",
                str(config["path"]),
            ]
            + config["args"],
            env=get_comfyui_env(),
            check=True,
        )
        print(f"✓ Built {config['name']} engine")

    # Build dynamic engine
    dynamic_engine = (
        TENSORRT_OUTPUT_DIR
        / "dynamic-dreamshaper8_SD15_$dyn-b-1-4-2-h-512-704-w-320-384-448_00001_.engine"
    )
    if not dynamic_engine.exists():
        print("Building dynamic engine...")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "comfystream.scripts.build_trt",
                "--workspace",
                str(COMFYUI_WORKSPACE),
                "--model",
                str(dreamshaper_model),
                "--out-engine",
                str(dynamic_engine),
                "--width",
                "384",
                "--height",
                "704",
                "--min-width",
                "320",
                "--min-height",
                "512",
                "--max-width",
                "448",
                "--max-height",
                "704",
            ],
            env=get_comfyui_env(),
            check=True,
        )
        print("✓ Built dynamic engine")
    else:
        print("✓ Dynamic engine already exists")


def build_depthanything_engines():
    """Build DepthAnything V2 TensorRT engines if node is installed."""
    depth_node_dir = (
        COMFYUI_WORKSPACE / "custom_nodes" / "ComfyUI-Depth-Anything-Tensorrt"
    )
    depth_export_script = depth_node_dir / "export_trt.py"

    if not depth_node_dir.exists() or not depth_export_script.exists():
        print("⚠ DepthAnything node not found, skipping engine builds")
        return

    depth_dir = TENSORRT_MODELS_DIR / "depth-anything"
    depth_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== Building DepthAnything TensorRT Engines ===")

    # Build standard DepthAnything engine
    engine_path = depth_dir / "depth_anything_vitl14-fp16.engine"
    if not engine_path.exists():
        print("Building DepthAnything V2 engine...")
        subprocess.run(
            [sys.executable, str(depth_export_script)],
            cwd=str(depth_dir),
            env=get_comfyui_env(),
            check=True,
        )
        print("✓ Built DepthAnything V2 engine")
    else:
        print("✓ DepthAnything V2 engine already exists")

    # Build large DepthAnything engine
    engine_large_path = depth_dir / "depth_anything_v2_vitl-fp16.engine"
    onnx_large_path = depth_dir / "depth_anything_v2_vitl.onnx"
    if not engine_large_path.exists():
        print("Building DepthAnything V2 (large) engine...")
        subprocess.run(
            [
                sys.executable,
                str(depth_export_script),
                "--trt-path",
                str(engine_large_path),
                "--onnx-path",
                str(onnx_large_path),
            ],
            cwd=str(depth_dir),
            env=get_comfyui_env(),
            check=True,
        )
        print("✓ Built DepthAnything V2 (large) engine")
    else:
        print("✓ DepthAnything V2 (large) engine already exists")


def build_liveportrait_engines():
    """Build FasterLivePortrait TensorRT engines if node is installed."""
    liveportrait_node_dir = (
        COMFYUI_WORKSPACE / "custom_nodes" / "ComfyUI-FasterLivePortrait"
    )
    liveportrait_build_script = (
        liveportrait_node_dir / "scripts" / "build_fasterliveportrait_trt.sh"
    )
    liveportrait_models_dir = COMFYUI_WORKSPACE / "models" / "liveportrait_onnx"

    if not liveportrait_node_dir.exists() or not liveportrait_build_script.exists():
        print("⚠ FasterLivePortrait node not found, skipping engine builds")
        return

    engine_check = liveportrait_models_dir / "warping_spade-fix.trt"
    if engine_check.exists():
        print("✓ FasterLivePortrait engines already exist")
        return

    print("\n=== Building FasterLivePortrait TensorRT Engines ===")
    subprocess.run(
        [
            "bash",
            str(liveportrait_build_script),
            str(liveportrait_models_dir),
            str(liveportrait_models_dir),
            str(liveportrait_models_dir),
        ],
        cwd=str(liveportrait_models_dir),
        env=get_comfyui_env(),
        check=True,
    )
    print("✓ Built FasterLivePortrait engines")


def build_streamdiffusion_engines():
    """Build StreamDiffusion engines using build_targets.yaml."""
    if not BUILD_TARGETS_CONFIG.exists():
        print("⚠ build_targets.yaml not found, skipping StreamDiffusion engine builds")
        return

    print("\n=== Building StreamDiffusion TensorRT Engines ===")

    with open(BUILD_TARGETS_CONFIG) as f:
        targets = yaml.safe_load(f)

    info = targets.get("streamdiffusion")
    if not info:
        print("⚠ streamdiffusion not found in build_targets.yaml, skipping")
        return

    # Resolve paths relative to ComfyUI workspace
    folder_rel = info.get("folder", "")
    script_rel = info.get("script", "")
    configs_rel = info.get("configs", [])

    folder = COMFYUI_WORKSPACE / folder_rel if folder_rel else None
    script = COMFYUI_WORKSPACE / script_rel if script_rel else None

    if not folder or not folder.exists() or not script or not script.exists():
        print(
            f"⚠ StreamDiffusion folder or script not found at {folder or 'unknown'}, skipping"
        )
        return

    for config_rel in configs_rel:
        config_path = COMFYUI_WORKSPACE / config_rel
        if not config_path.exists():
            print(f"⚠ Config {config_path} not found, skipping")
            continue

        print(f"Building engine with config: {config_path.name}")
        try:
            subprocess.run(
                [sys.executable, str(script), "--config", str(config_path)],
                env=get_comfyui_env(),
                check=True,
            )
            print(f"✓ Built engine for {config_path.name}")
        except subprocess.CalledProcessError as e:
            print(f"✗ Error building engine for {config_path.name}: {e}")


def build_engines():
    """Build all TensorRT engines."""
    print("\n=== Building TensorRT Engines ===")
    print("This may take 30-60 minutes depending on your GPU...")

    build_dreamshaper_engines()
    build_depthanything_engines()
    build_liveportrait_engines()
    build_streamdiffusion_engines()

    print("\n✓ All engine builds completed")


def resolve_config_path(config_arg: str) -> Path:
    """Resolve config path from argument (filename or absolute/relative path)."""
    config_path = Path(config_arg)

    # If it's just a filename (no path separators), look in CONFIGS_DIR
    if (
        not config_path.is_absolute()
        and "/" not in str(config_path)
        and "\\" not in str(config_path)
    ):
        config_path = CONFIGS_DIR / config_arg

    return config_path


def main() -> None:
    args = parse_args()

    # Resolve config paths from arguments
    nodes_config = resolve_config_path(args.nodes_config)

    # Validate required configs exist
    if not nodes_config.exists():
        raise RuntimeError(
            f"Nodes config not found: {nodes_config}\n"
            f"Specify a valid config with --nodes-config or ensure {nodes_config} exists."
        )

    # Setup ComfyUI workspace
    setup_comfyui()

    # Determine what to run based on flags
    if args.nodes_only:
        setup_nodes(nodes_config)
    elif args.models_only:
        setup_models()
    elif args.engines_only:
        build_engines()
    else:
        # Full setup
        setup_nodes(nodes_config)
        setup_models()

        if not args.skip_engines:
            build_engines()
        else:
            print("\n⚠ Skipping engine builds (--skip-engines flag)")

    print("\n" + "=" * 50)
    print("✓ ComfyStream setup complete!")
    print("=" * 50)


if __name__ == "__main__":
    main()
