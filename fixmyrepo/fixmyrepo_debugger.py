"""
Autonomous Debug Loop for legolas - Modal Sandbox Edition.

Uses Claude Agent SDK to automatically fix errors until prediction succeeds.

┌─────────────────────────────────────────────────────────────────────────────┐
│ TWO-LEVEL ERROR HANDLING:                                                    │
│ 1. Runtime errors (code bugs) → Claude fixes code → re-run in same sandbox  │
│ 2. Environment errors (CANNOT_FIX) → Claude fixes THIS file → full rebuild  │
└─────────────────────────────────────────────────────────────────────────────┘

Usage:
    uv run python fixmyrepo_debugger.py test/data/A001_1KF3A.pdbH \
        -b 10 \
        -atype H,CA,CB,C,N,HA \
        -o all

Requirements:
    uv add modal claude-agent-sdk
"""

import modal
import asyncio
import argparse
import sys
import subprocess
import shlex
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any, Optional, List

from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions, ResultMessage, AssistantMessage, TextBlock

# CONFIGURATION - Auto-generated from repository analysis

APP_NAME = "legolas-autonomous"
REPO_NAME = "legolas"

WORKING_DIR = "/root/legolas"

# Fixed output directory - all outputs go here, then copied to local fixmyrepo/outputs/
OUTPUT_DIR = "/root/fixmyrepo_outputs"
MAX_RETRIES = 10

# GPU configuration
GPU_REQUIRED = True  # Set to False for CPU-only repos

GPU_TYPE = "T4"

# Timeout configuration (in seconds)
SANDBOX_TIMEOUT_MINUTES = 60  # Default: 60
PREDICTION_TIMEOUT_SECONDS = 1800  # Default: 1800

# Checkpoint configuration
CHECKPOINT_URL = None
CHECKPOINT_NAMES = ["ens_model_1_C.pt", "ens_model_1_CA.pt", "ens_model_1_CB.pt", "ens_model_1_H.pt", "ens_model_1_HA.pt", "ens_model_1_N.pt", "ens_model_2_C.pt", "ens_model_2_CA.pt", "ens_model_2_CB.pt", "ens_model_2_H.pt", "ens_model_2_HA.pt", "ens_model_2_N.pt", "ens_model_3_C.pt", "ens_model_3_CA.pt", "ens_model_3_CB.pt", "ens_model_3_H.pt", "ens_model_3_HA.pt", "ens_model_3_N.pt", "ens_model_4_C.pt", "ens_model_4_CA.pt", "ens_model_4_CB.pt", "ens_model_4_H.pt", "ens_model_4_HA.pt", "ens_model_4_N.pt", "ens_model_5_C.pt", "ens_model_5_CA.pt", "ens_model_5_CB.pt", "ens_model_5_H.pt", "ens_model_5_HA.pt", "ens_model_5_N.pt"]  # Valid checkpoint options
DEFAULT_CHECKPOINT = "ens_model_1_C.pt"
CHECKPOINT_EXTENSION = ".pt"  # e.g., ".ckpt", ".pt", ".pth", or ""
CHECKPOINT_AUTO_DOWNLOAD = False  # True if framework downloads weights automatically (ColabFold, HuggingFace, etc.)

# File sync configuration
EXCLUDE_PATTERNS = [".venv", "venv", ".git", "__pycache__", "*.pyc", ".pytest_cache", "node_modules", ".mypy_cache", ".tox", "dist", "build", ".eggs", "*.egg-info", "site-packages"]
SYNC_PATTERNS = ["**/*.py", "*.yaml", "*.toml", "test/data/**/*", "test/ens_models/**/*"]

# Optional parameters (set to None if not used by this repo)
HAS_N_SAMPLES = False  # Whether the model accepts n_samples parameter

# SETUP METHOD CONFIGURATION (NEW - handles diverse repo patterns)
# Setup method determines how the environment is built:
#   - docker: Use pre-built Docker image (FASTEST & PREFERRED - use when docker_image is set)
#   - deprecated: Repo is deprecated, error with redirect
#   - external_docs: Setup info at external URL
#   - setup_script: Run setup.sh or install.sh
#   - conda_env_yaml: Use environment.yaml file
#   - conda_requirements: conda create + pip install -r requirements.txt
#   - pip_install: Simple pip install

SETUP_METHOD = "conda_env_yaml"

ENVIRONMENT_FILE = "legolas_env.yaml"

# Optional: Command to install repo itself (e.g., "pip install -e .[cuda]")
# Use --no-deps for conda setups to avoid pyproject.toml dependency conflicts
REPO_INSTALL_CMD = None  # None or "pip install --no-deps -e ."

# Optional: Command to download checkpoints
CHECKPOINT_DOWNLOAD_CMD = None  # None or "bash get_model_params.sh ./model_params"

# Optional: Special pip commands with flags (e.g., PyTorch Geometric)
# For PyG packages: use --only-binary :all: to force pre-built wheels and avoid build failures
# Example: "uv pip install --only-binary :all: torch-scatter -f https://data.pyg.org/whl/torch-1.12.1+cu113.html"
SPECIAL_PIP_COMMANDS = ["pip install --index-url https://download.pytorch.org/whl/cu129 --extra-index-url https://pypi.python.org/simple torch==2.8.*", "pip install torchani>=2.7"]  # [] - only add if repo actually requires these packages

# Conda packages that uv/pip MUST NOT upgrade (prevents ABI conflicts)
# These will be pinned via --constraint when running uv pip install
CONDA_PROTECTED = ["torch", "numpy"]  # e.g., ["torch", "numpy", "scipy"]

# ─── Legacy/Fallback Configuration ───
# These are used when SETUP_METHOD is conda_requirements or pip_install

USE_PREBUILT_IMAGE = False
DOCKER_IMAGE = None

# Conda packages (scientific/compiled - need conda for prebuilt binaries)
CONDA_PACKAGES = ["python=3.11", "pip", "numpy", "nvidia::cuda-toolkit=12.9", "gxx_linux-64=12.2", "gcc_linux-64=12.2", "biopython=1.85", "pandas=2.2.3", "mdtraj=1.10.1", "pyarrow=20.0.0"]

# Pip packages (installed via uv for speed)
PIP_PACKAGES = []

# Conda channels
CONDA_CHANNELS = "nvidia conda-forge"

# PREDICTION COMMAND TEMPLATE
# NOTE ON TEMPLATE SYNTAX:
#   - python test/legolas.py {input_files} -b {batch_size} -atype {interested_atypes} -t {topology} -o {output} is a Jinja2 variable (replaced during template rendering)
#   - The PREDICTION_CMD VALUE contains Python format strings like {protein}, {checkpoint}
#   - These Python format strings are filled at RUNTIME by run_prediction()
# Example: If PREDICTION_CMD = "python run.py --input {protein} --ckpt {checkpoint}"
#   - Jinja2 replaces python test/legolas.py {input_files} -b {batch_size} -atype {interested_atypes} -t {topology} -o {output} with the literal string
#   - At runtime, .format(protein="/path/to/file", checkpoint="/path/to/ckpt") fills values
# Checkpoint placeholders available at runtime:
#   - {checkpoint} → Full path (e.g., "/root/weights/v_48_020.pt")
#   - {checkpoint_name} → Just the name/stem (e.g., "v_48_020")
# Use {checkpoint_name} for repos where the script builds the path internally
# OUTPUT ENABLE FLAGS:
#   - Some outputs require CLI flags to be enabled (e.g., --save_score 1)
#   - These are collected from OUTPUTS[].enable_flag and appended to the command
#   - Empty enable_flags are skipped (output is always produced)
PREDICTION_CMD = """python test/legolas.py {input_files} -b {batch_size} -atype {interested_atypes} -t {topology} -o {output}"""

# Base command for programmatic construction (used by _build_command)
# This contains the script path without any placeholders - args are added programmatically
PREDICTION_CMD_BASE = """python test/legolas.py"""

# Input definitions at runtime (for _build_command to handle bool flags correctly)
# Each input specifies: name, flag, input_type ("file", "directory", "value", "bool"), default
INPUTS = [
    {
        "name": "input_files",
        "flag": "",
        "description": "Path to input file(s), could be a PDB or netcdf trajectory file",
        "extension": ".pdb,.pdbH,.nc",
        "required": True,
        "remote_path": "/root/input.pdb",
        "input_type": "file",
        "default": None,
        "is_output": False
    },
    {
        "name": "topology",
        "flag": "-t",
        "description": "Path to topology file (required for trajectory files)",
        "extension": ".parm7",
        "required": False,
        "remote_path": "/root/topology.parm7",
        "input_type": "file",
        "default": None,
        "is_output": False
    },
    {
        "name": "batch_size",
        "flag": "-b",
        "description": "Batch size for processing frames (adjust based on GPU memory)",
        "extension": "",
        "required": False,
        "remote_path": "",
        "input_type": "value",
        "default": "10",
        "is_output": False
    },
    {
        "name": "interested_atypes",
        "flag": "-atype",
        "description": "Atom types to predict for, separated by comma (e.g., H,HA,CA,CB,C,N)",
        "extension": "",
        "required": False,
        "remote_path": "",
        "input_type": "value",
        "default": "H,CA,CB,C,N,HA",
        "is_output": False
    },
    {
        "name": "output",
        "flag": "-o",
        "description": "Output file format: csv, parquet, pdbcs, or all",
        "extension": "",
        "required": False,
        "remote_path": "",
        "input_type": "value",
        "default": "all",
        "is_output": False
    }
]

# Repository-specific notes for Claude (helps Claude understand repo quirks)
REPO_NOTES = """legolas: PyTorch-based protein chemical shift predictor from PDB structures.
- Uses ensemble of 5 models for predictions with confidence via standard deviation
- Supports both single PDB files and MD trajectory files (.nc with .parm7 topology)
- Output formats: csv, parquet, pdbcs (PDB only), or all
- Default predicts all atom types (HA, H, CA, CB, C, N) unless specified with -atype
- TorchANI compiled extensions are optional but improve efficiency
- Model checkpoints are in test/ens_models/ directory (synced via SYNC_PATTERNS)
"""

# Execution strategy from README analysis (full text, not parsed)
# Contains setup flow, environment activation, special considerations, GitHub deps
EXECUTION_STRATEGY = """STRATEGY: LEGOLAS

SUMMARY: PyTorch-based protein chemical shift predictor from PDB structures

SETUP FLOW:
1. Clone repository - git clone https://github.com/roitberg-group/legolas.git && cd legolas
2. Create conda environment - conda env create -f legolas_env.yaml
3. Activate environment - conda activate legolas
4. (Optional) Build TorchANI extensions - ani build-extensions

ENV ACTIVATION: conda activate legolas

PREDICTION PATTERN: python legolas.py <COORDINATES_FILE(S)> [-b BATCH_SIZE] [-atype REQUESTED_ATYPES] [-t TOPOLOGY] [-o OUTPUT_FILETYPE]

SPECIAL CONSIDERATIONS:
- TorchANI compiled extensions are optional but improve efficiency
- Supports both single PDB files and MD trajectory files (.nc with .parm7 topology)
- Output formats: csv, parquet, pdbcs (PDB only), or all
- Default predicts all atom types (HA, H, CA, CB, C, N) unless specified with -atype
- Uses ensemble of 5 models for predictions with confidence via standard deviation
- GPU-capable but also runs on CPU

WORKING DIR: repo root (legolas/)

GITHUB DEPENDENCIES:
None explicitly required from source (uses conda-packaged torchani)
"""

# TIERED PACKAGE CONFIGURATION (for optimized Modal image caching)
# FOUNDATION: Heavy packages (CUDA, C extensions) - cached forever
# STABLE: Repo frameworks - cached, occasionally updated
# RUNTIME: Light packages - installed at startup, NO REBUILD needed

FOUNDATION_PACKAGES = ["torch==2.8.*"]  # From modal_config.json (default: [])
STABLE_PACKAGES = ["torchani>=2.7", "biopython==1.85", "pandas==2.2.3", "mdtraj==1.10.1", "pyarrow==20.0.0"]          # From modal_config.json (default: [])

# Runtime packages are stored on Modal Volume (survives sandbox restarts)
RUNTIME_PACKAGES_PATH = "/mnt/data/runtime_packages.json"

# Foundation packages that require NEEDS_REBUILD (not runtime installable)
# DEFINED AT MODULE LEVEL for access by fix_error_with_claude()
# NOTE: Packages with "# GPU" comment require gpu=GPU_TYPE param during install
FOUNDATION_SET = frozenset({
    "torch", "pytorch", "jax", "jaxlib", "tensorflow",
    "rdkit", "openmm", "openbabel", "pyrosetta",
    "flash-attn", "flash_attn", "apex", "deepspeed", "triton", "xformers",  # GPU
    "bitsandbytes",  # GPU
})

# CACHE ENVIRONMENT VARIABLES (shared across all SETUP_METHOD branches)
# Use repo-specific subdirectory to avoid volume mount conflicts
CACHE_ENV_VARS = {
    "HF_HOME": f"/mnt/cache/{APP_NAME}/huggingface",
    "TORCH_HOME": f"/mnt/cache/{APP_NAME}/torch",
    "XDG_CACHE_HOME": f"/mnt/cache/{APP_NAME}",
    "PIP_CACHE_DIR": f"/mnt/cache/{APP_NAME}/pip",
    "UV_CACHE_DIR": f"/mnt/cache/{APP_NAME}/uv",  # uv has its own cache (preferred installer)
    "TRANSFORMERS_CACHE": f"/mnt/cache/{APP_NAME}/huggingface",  # Some libs use this
    "HF_DATASETS_CACHE": f"/mnt/cache/{APP_NAME}/huggingface/datasets",
    "HUGGINGFACE_HUB_CACHE": f"/mnt/cache/{APP_NAME}/huggingface/hub",
}

# CLI MANIFEST (backup for automated arg parsing)
# This JSON defines the CLI structure. Used as fallback if --help parsing fails.
# Format: Single-line JSON comment for safe parsing with json.loads()
# FIXMYREPO_CLI: {"positional_args": ["input_files"], "flag_args": {"topology": "-t", "batch_size": "-b", "interested_atypes": "-atype", "output": "-o"}, "defaults": {"checkpoint": "ens_model_1_C.pt", "output": "all"}}

# DATA STRUCTURES

@dataclass
class PredictionResult:
    """Result of a prediction run."""
    success: bool
    stdout: str
    stderr: str
    returncode: int

@dataclass
class InputFile:
    """Definition of an input file."""
    name: str
    local_path: Path
    remote_path: str

# MODAL SANDBOX MANAGER

class ModalSandboxManager:
    """
    Manages a long-lived Modal sandbox for iterative debugging.

    Key features:
    - Keeps sandbox alive between prediction attempts (no rebuild per retry)
    - Syncs local code changes into running sandbox
    - Handles checkpoint downloading and caching
    - Supports both pre-built Docker images and from-scratch builds
    """

    def __init__(self):
        self.app = modal.App.lookup(APP_NAME, create_if_missing=True)
        self.local_dir = Path(__file__).parent.parent.resolve()  # Go up from fixmyrepo/ to repo root
        self.sandbox = None
        self.python_cmd = None  # Detected after sandbox creation by _detect_python()
        self._synced_hashes: dict[str, str] = {}
        # For discovery-based output download
        self._last_remote_inputs: Dict[str, str] = {}
        self._last_output_name: str = ""
        # For checkpoint-derived inputs: path to extracted checkpoint archive
        self._checkpoint_extract_path: str = ""
        self._populate_initial_hashes()  # Pre-populate so sync only uploads edited files
        self._build_image()
        # Use Volumes v2 for better performance (no 500K file limit, faster commits/reloads)
        # Checkpoint volume: per-repo model weights (persists across retries)
        self.volume = modal.Volume.from_name(f"{APP_NAME}-data", create_if_missing=True, version=2)
        # Shared cache volume: HuggingFace/torch weights (persists across ALL repos)
        self.cache_volume = modal.Volume.from_name("fixmyrepo-cache", create_if_missing=True, version=2)

    def _populate_initial_hashes(self):
        import hashlib
        # Exclude fixmyrepo/ - debugger runs locally, not in sandbox (no need to sync)
        SYNC_EXCLUDE_DIRS = {'.venv', 'venv', '.git', '__pycache__', '.pytest_cache',
                            'node_modules', '.mypy_cache', '.tox', 'dist', 'build',
                            '.eggs', 'site-packages', 'fixmyrepo'}
        for pattern in SYNC_PATTERNS:
            for local_path in self.local_dir.glob(pattern):
                if local_path.is_file():
                    rel_path = local_path.relative_to(self.local_dir)
                    if any(ex in rel_path.parts for ex in SYNC_EXCLUDE_DIRS):
                        continue
                    self._synced_hashes[str(rel_path)] = hashlib.md5(local_path.read_bytes()).hexdigest()

    def _build_image(self):


        # ─── CONDA ENVIRONMENT FILE MODE ───
        # Use the repo's environment.yaml directly
        print(f"Using conda environment file: {ENVIRONMENT_FILE}")

        # Build special pip commands string
        special_pip_cmds = SPECIAL_PIP_COMMANDS if SPECIAL_PIP_COMMANDS else []

        # BUILD ISOLATION FIX
        # Some packages (flash-attn, deepspeed, xformers) fail when pip builds them
        # in isolation because they import torch in setup.py. When these packages
        # are in special_pip_commands with --no-build-isolation, we need to:
        # 1. Remove them from environment.yml's pip section BEFORE micromamba runs
        # 2. Install them AFTER micromamba using special_pip_commands

        # Extract package names from special_pip_commands that use --no-build-isolation
        packages_to_skip = []
        for cmd in special_pip_cmds:
            if "--no-build-isolation" in cmd:
                # Extract package name from "pip install flash-attn --no-build-isolation"
                parts = cmd.replace("pip install", "").replace("--no-build-isolation", "").strip().split()
                if parts:
                    # Get the package name (first part, without version specifiers)
                    pkg = parts[0].split("==")[0].split(">=")[0].split("<=")[0].split("[")[0]
                    packages_to_skip.append(pkg)

        self.image = (
            modal.Image.debian_slim()
            .apt_install("curl", "ca-certificates", "git", "wget", "bzip2", "python3", "python3-pip", "python3-yaml")
            .run_commands(
                "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /usr bin/micromamba",
                "micromamba shell init -s bash --root-prefix /opt/conda",
                "mkdir -p /opt/conda/bin",
                # Create activate shim
                'echo "#!/bin/bash" > /opt/conda/bin/activate',
                'echo "eval \"\`/usr/bin/micromamba shell hook --shell bash\`\"" >> /opt/conda/bin/activate',
                'echo "if [ -n \"\$1\" ]; then micromamba activate \"\`basename \"\$1\"\`\" ; fi" >> /opt/conda/bin/activate',
                "chmod +x /opt/conda/bin/activate",
                # Create conda wrapper (many setup scripts expect 'conda' command)
                'echo "#!/bin/bash" > /opt/conda/bin/conda',
                'echo "if [ \"\$1\" = \"info\" ] && [ \"\$2\" = \"--base\" ]; then echo /opt/conda; exit 0; fi" >> /opt/conda/bin/conda',
                'echo "exec micromamba \"\$@\"" >> /opt/conda/bin/conda',
                "chmod +x /opt/conda/bin/conda",
                "curl -LsSf https://astral.sh/uv/install.sh | sh",
            )
            .env({
                "MAMBA_ROOT_PREFIX": "/opt/conda",
                "PATH": "/opt/conda/envs/legolas-autonomous/bin:/opt/conda/bin:/root/.local/bin:$PATH",
                "LD_LIBRARY_PATH": "/opt/conda/envs/legolas-autonomous/lib:$LD_LIBRARY_PATH",
                # NOTE: CACHE_ENV_VARS intentionally NOT set here - set at runtime via env_prefix
            })
            # copy=True required because run_commands follows and needs access to environment.yaml
            # EXCLUDE fixmyrepo/ so debugger edits don't invalidate base image cache
            .add_local_dir(
                str(self.local_dir),
                WORKING_DIR,
                ignore=EXCLUDE_PATTERNS + ["fixmyrepo", "fixmyrepo/"],
                copy=True,
            )
            .run_commands(
                # Create fixmyrepo directory (debugger will be mounted here)
                f"mkdir -p {WORKING_DIR}/fixmyrepo",
            )
        )

        # If we have packages to skip, modify environment.yml before running micromamba
        if packages_to_skip:
            skip_list = ",".join(f'"{p}"' for p in packages_to_skip)
            print(f"Removing packages from environment.yml pip section (will install separately with --no-build-isolation): {packages_to_skip}")

            # Python script to remove packages from environment.yml pip section
            modify_env_script = f'''
import yaml
import re

env_file = "{WORKING_DIR}/{ENVIRONMENT_FILE}"
with open(env_file, "r") as f:
    env = yaml.safe_load(f)

packages_to_skip = [{skip_list}]
packages_to_skip_normalized = [p.lower().replace("-", "_") for p in packages_to_skip]

# Find and modify the pip section
new_deps = []
for dep in env.get("dependencies", []):
    if isinstance(dep, dict) and "pip" in dep:
        # Filter out packages we want to skip
        filtered_pip = []
        for pkg in dep["pip"]:
            pkg_name = pkg.split("==")[0].split(">=")[0].split("<=")[0].split("[")[0].strip()
            pkg_normalized = pkg_name.lower().replace("-", "_")
            if pkg_normalized not in packages_to_skip_normalized:
                filtered_pip.append(pkg)
            else:
                print(f"  Removed from pip section: {{pkg}}")
        if filtered_pip:
            new_deps.append({{"pip": filtered_pip}})
    else:
        new_deps.append(dep)

env["dependencies"] = new_deps

with open(env_file, "w") as f:
    yaml.dump(env, f, default_flow_style=False)
print(f"Modified {{env_file}} - removed {{len(packages_to_skip)}} packages from pip section")
'''
            self.image = self.image.run_commands(
                f"python3 -c '{modify_env_script}'"
            )

        # Now run micromamba with (potentially modified) environment file
        self.image = self.image.run_commands(
            f"micromamba create -n legolas-autonomous -f {WORKING_DIR}/{ENVIRONMENT_FILE} -y",
        )

        # Add special pip commands (e.g., --no-build-isolation packages, PyTorch Geometric with -f URL)
        # Batch all commands into single run_commands() call to minimize Docker layers
        if special_pip_cmds:
            prefixed_cmds = [f"cd {WORKING_DIR} && {cmd}" for cmd in special_pip_cmds]
            self.image = self.image.run_commands(*prefixed_cmds)

        # Add repo install command if needed
        if REPO_INSTALL_CMD:
            self.image = self.image.run_commands(
                f"cd {WORKING_DIR} && {REPO_INSTALL_CMD}"
            )



        # DEBUGGER MOUNT LAYER (Jan 2026 - Image Caching Optimization)
        # Add debugger file as a MOUNT layer (copy=False by default).
        # This is CRITICAL for caching: mount layers don't invalidate parent image cache.
        # When Claude edits the debugger, only this mount changes - no rebuild needed!
        # NOTE: Modal requires mount layers to be LAST in the image chain.
        # No run_commands() can follow add_local_file(copy=False).
        debugger_path = Path(__file__)
        self.image = self.image.add_local_file(
            str(debugger_path),
            f"{WORKING_DIR}/fixmyrepo/fixmyrepo_debugger.py",
        )

    # PRE-FLIGHT VERIFICATION (Dec 2025)
    # These methods detect the working Python command and verify the environment
    # after sandbox creation. This prevents "executable 'python' not found" errors
    # that fell through the cracks between meta-loop and internal debug loop.

    def _detect_python(self) -> str:
        repo_env_name = REPO_NAME.lower().replace("-", "_").replace(" ", "_")

        # Single comprehensive bash script - ONE exec call instead of many
        # Use regular string + .format() to avoid f-string escaping hell with bash syntax
        # NOTE: Use double-quotes (3x) not single-quotes (3x) - this code is inside CODE_TEMPLATE
        detection_script = """
#!/bin/bash
# Python detection script - tests all candidates in one execution

# Static candidates (common paths)
CANDIDATES=(
    "python3"
    "python"
    "/usr/bin/python3"
    "/usr/bin/python"
    "/opt/conda/bin/python"
    "/opt/conda/bin/python3"
    "/opt/conda/envs/{app_name}/bin/python"
    "/opt/conda/envs/{env_name}/bin/python"
    "/opt/miniconda3/bin/python"
    "/root/.local/bin/python3"
    "/root/.local/bin/python"
)

# Add MAMBA_ROOT_PREFIX paths if set
if [ -n "$MAMBA_ROOT_PREFIX" ]; then
    CANDIDATES+=(
        "$MAMBA_ROOT_PREFIX/envs/{env_name}/bin/python"
        "$MAMBA_ROOT_PREFIX/envs/{app_name}/bin/python"
        "$MAMBA_ROOT_PREFIX/bin/python"
    )
fi

# Discover user micromamba/conda environments
for env_dir in /home/*/micromamba/envs/*/bin /home/*/conda/envs/*/bin; do
    if [ -d "$env_dir" ]; then
        CANDIDATES+=("$env_dir/python" "$env_dir/python3")
    fi
done

# Discover via find (limit to 10 results for speed)
while IFS= read -r found_python; do
    [ -n "$found_python" ] && CANDIDATES+=("$found_python")
done < <(find /home /opt /root -maxdepth 6 -name 'python3' -o -name 'python' 2>/dev/null | grep -E 'bin/python3?$' | head -10)

# Test each candidate
for cmd in "${{CANDIDATES[@]}}"; do
    if [ -x "$cmd" ] || command -v "$cmd" &>/dev/null; then
        if version=$("$cmd" --version 2>&1) && [ $? -eq 0 ]; then
            echo "FOUND:$cmd:$version"
            exit 0
        fi
    fi
done

# Try micromamba run wrapper as last resort
for mamba_env in "{app_name}" "{env_name}"; do
    if version=$(micromamba run -n "$mamba_env" python --version 2>&1) && [ $? -eq 0 ]; then
        echo "FOUND:micromamba run -n $mamba_env python:$version"
        exit 0
    fi
done

# Also try any discovered micromamba environments
if command -v micromamba &>/dev/null; then
    while IFS= read -r discovered_env; do
        [ -z "$discovered_env" ] && continue
        if version=$(micromamba run -n "$discovered_env" python --version 2>&1) && [ $? -eq 0 ]; then
            echo "FOUND:micromamba run -n $discovered_env python:$version"
            exit 0
        fi
    done < <(micromamba env list 2>/dev/null | grep -E '^[a-zA-Z]' | awk '{{print $1}}')
fi

echo "NOT_FOUND"
exit 1
""".format(app_name=APP_NAME, env_name=repo_env_name)

        print("Running Python detection (single exec call)...")

        try:
            p = self.sandbox.exec("bash", "-c", detection_script)
            stdout = p.stdout.read().strip()
            stderr = p.stderr.read().strip()
            p.wait()

            if stdout.startswith("FOUND:"):
                parts = stdout.split(":", 2)
                cmd = parts[1]
                version = parts[2] if len(parts) > 2 else "unknown"
                print(f"Detected Python: {cmd} ({version})")
                self.python_cmd = cmd
                return cmd

            # If we get here, no Python was found
            print(f"Detection output: {stdout}")
            if stderr:
                print(f"Detection stderr: {stderr}")

        except Exception as e:
            print(f"Detection script error: {e}")

        raise RuntimeError(
            f"INFRASTRUCTURE_ERROR: No Python executable found in sandbox. "
            f"The detection script tested common paths, MAMBA_ROOT_PREFIX, "
            f"/home/*/micromamba/envs/*, and micromamba run wrappers. "
            f"Check that the Docker image has Python installed."
        )

    def _verify_environment(self) -> None:
        # Test basic Python functionality
        test_script = "import sys, os; print(f'Python {sys.version_info.major}.{sys.version_info.minor} OK')"
        try:
            p = self._exec_python("-c", test_script)
            p.wait()
            if p.returncode != 0:
                stderr = p.stderr.read()
                raise RuntimeError(
                    f"INFRASTRUCTURE_ERROR: Python environment check failed. "
                    f"stderr: {stderr}"
                )
            result = p.stdout.read().strip()
            print(f"Environment verified: {result}")
        except Exception as e:
            if "INFRASTRUCTURE_ERROR" in str(e):
                raise
            raise RuntimeError(
                f"INFRASTRUCTURE_ERROR: Failed to verify Python environment: {e}"
            )

        # Verify working directory exists
        p = self.sandbox.exec("bash", "-c", f"test -d {WORKING_DIR} && echo OK || echo MISSING")
        p.wait()
        result = p.stdout.read().strip()
        if result != "OK":
            raise RuntimeError(
                f"INFRASTRUCTURE_ERROR: Working directory {WORKING_DIR} does not exist in sandbox."
            )

    # RUNTIME PACKAGE INSTALLATION (NO IMAGE REBUILD NEEDED)

    def _get_pip_installer(self) -> str:
        if hasattr(self, '_pip_installer'):
            return self._pip_installer

        try:
            p = self.sandbox.exec("bash", "-c", "which uv 2>/dev/null")
            p.wait()
            if p.returncode == 0:
                self._pip_installer = "uv pip install --no-build-isolation --quiet"
                return self._pip_installer
        except:
            pass

        # Fallback to pip (slower but always available)
        self._pip_installer = f"{self.python_cmd} -m pip install --quiet"
        return self._pip_installer

    def _load_runtime_packages(self) -> list:
        try:
            # Reload volume to see packages saved by previous runs
            self.volume.reload()

            result = self._exec_python("-c", f'''
import json, os
if os.path.exists("{RUNTIME_PACKAGES_PATH}"):
    with open("{RUNTIME_PACKAGES_PATH}") as f:
        print(json.dumps(json.load(f).get("packages", [])))
else:
    print("[]")
''')
            result.wait()
            if result.returncode == 0:
                import json
                return json.loads(result.stdout.read().strip())
        except Exception as e:
            print(f"  Warning: Could not load runtime packages: {e}")
        return []

    def _save_runtime_package(self, package: str) -> None:
        save_script = f'''
import json, os
os.makedirs(os.path.dirname("{RUNTIME_PACKAGES_PATH}"), exist_ok=True)
packages = []
if os.path.exists("{RUNTIME_PACKAGES_PATH}"):
    try:
        with open("{RUNTIME_PACKAGES_PATH}") as f:
            packages = json.load(f).get("packages", [])
    except: pass
if "{package}" not in packages:
    packages.append("{package}")
    with open("{RUNTIME_PACKAGES_PATH}", "w") as f:
        json.dump({{"packages": packages}}, f, indent=2)
    print("Persisted {package} to runtime_packages.json")
'''
        p = self._exec_python("-c", save_script)
        p.wait()
        # Note: Volume data is auto-persisted when sandbox terminates.
        # commit() can only be called from inside a Modal function, not from local subprocess.

    def _is_package_installed(self, package: str) -> bool:
        # Strip version specifiers and extras: "biopython==1.0[extra]" -> "biopython"
        pkg_name = package.split("==")[0].split("[")[0].split(">=")[0].split("<=")[0]
        # Use detected Python to ensure we check the same interpreter that runs predictions
        # In micromamba+uv envs, 'python' and 'python3' can be different interpreters!
        python_cmd = getattr(self, 'python_cmd', 'python3')
        p = self.sandbox.exec("bash", "-c", f"{python_cmd} -m pip show {pkg_name} >/dev/null 2>&1 && echo INSTALLED || echo NOT_INSTALLED")
        p.wait()
        return "INSTALLED" in p.stdout.read()

    def _install_runtime_packages(self) -> None:
        runtime_pkgs = self._load_runtime_packages()
        if not runtime_pkgs:
            return

        print(f"Installing {len(runtime_pkgs)} runtime packages (no rebuild)...")

        # Check which packages actually need installation
        to_install = []
        for pkg in runtime_pkgs:
            if not self._is_package_installed(pkg):
                to_install.append(pkg)
            else:
                print(f"  {pkg}: already installed")

        if not to_install:
            print("  All runtime packages already installed")
            return

        # Use detected installer (uv preferred, pip fallback)
        installer_cmd = self._get_pip_installer()
        installer_name = "uv" if "uv" in installer_cmd else "pip"

        try:
            # Use sandbox.exec for shell commands, NOT _exec_python
            pkg_list = " ".join(to_install)
            p = self.sandbox.exec("bash", "-c", f"{installer_cmd} {pkg_list}")
            p.wait()
            if p.returncode == 0:
                print(f"  Installed via {installer_name}: {', '.join(to_install)}")
            else:
                print(f"  Warning: {installer_name} install returned {p.returncode}")
        except Exception as e:
            print(f"  Warning: Failed to install runtime packages: {e}")

    def _runtime_install_package(self, package: str) -> bool:
        pkg_normalized = package.lower().replace("-", "_").split("==")[0].split("[")[0]

        # Check against FOUNDATION packages (CUDA/compilation required)
        if pkg_normalized in FOUNDATION_SET:
            print(f"  {package} is a foundation package - use NEEDS_REBUILD instead")
            return False  # Signal to caller to use NEEDS_REBUILD

        # Check against CONDA_PROTECTED packages (ABI compatibility)
        if CONDA_PROTECTED:
            conda_protected_normalized = {p.lower().replace("-", "_") for p in CONDA_PROTECTED}
            if pkg_normalized in conda_protected_normalized:
                print(f"  {package} is conda-protected - use NEEDS_REBUILD instead")
                return False  # Signal to caller to use NEEDS_REBUILD

        # Skip if already installed
        if self._is_package_installed(package):
            print(f"  {package}: already installed (skipping)")
            return True

        installer_cmd = self._get_pip_installer()
        installer_name = "uv" if "uv" in installer_cmd else "pip"
        print(f"Runtime installing {package} (no rebuild, using {installer_name})...")

        try:
            # Use sandbox.exec for shell commands, NOT _exec_python
            p = self.sandbox.exec("bash", "-c", f"{installer_cmd} {package}")
            p.wait()
            if p.returncode == 0:
                print(f"  Installed {package}")
                # Persist for future runs (includes volume.commit())
                self._save_runtime_package(package)
                return True
            else:
                print(f"  Failed to install {package}: exit code {p.returncode}")
                return False
        except Exception as e:
            print(f"  Failed to install {package}: {e}")
            return False

    def _exec_python(self, *args) -> "modal.sandbox.ContainerProcess":
        if not self.python_cmd:
            raise RuntimeError(
                "INFRASTRUCTURE_ERROR: python_cmd not set. Call _detect_python() first."
            )

        # Prepend cache environment variables to exec calls
        # Modal Sandbox.create() doesn't support 'environment' parameter,
        # so we set env vars inline with each command execution
        env_prefix = " ".join([f"{k}={v}" for k, v in CACHE_ENV_VARS.items()])

        # Properly quote arguments for shell safety (prevents f-string quote conflicts)
        quoted_args = " ".join([shlex.quote(arg) for arg in args])

        # Handle compound commands like "micromamba run -n env python"
        # Always use bash -c with env prefix for consistent env var handling
        full_cmd = f"{env_prefix} {self.python_cmd} {quoted_args}"
        return self.sandbox.exec("bash", "-c", full_cmd)

    def create(self, timeout_minutes: int = None):
        timeout_minutes = timeout_minutes or SANDBOX_TIMEOUT_MINUTES


        print(f"Creating Modal Sandbox with {GPU_TYPE} GPU...")


        print("Using from-scratch build with micromamba + uv")


        with modal.enable_output():
            self.sandbox = modal.Sandbox.create(
                image=self.image,

                gpu=GPU_TYPE,

                # Volume mounts for persistent caching (re-enabled Jan 2026 after Modal v1.2.5 fix)
                # - /mnt/data: Per-repo checkpoint storage (survives retries)
                # - /mnt/cache: Shared HuggingFace/torch cache (survives across ALL repos)
                # This prevents re-downloading 4GB+ model weights on every retry!
                volumes={
                    "/mnt/data": self.volume,
                    "/mnt/cache": self.cache_volume,
                },
                # NOTE: Cache env vars are set via env_prefix in _exec_python()
                # Modal Sandbox.create() doesn't support 'environment' parameter
                workdir=WORKING_DIR,
                timeout=timeout_minutes * 60,
                app=self.app,
            )
        print("Sandbox created successfully.")

        # ─── CACHE VOLUME NOTE ───
        # Modal Volumes mounted in Sandboxes are automatically consistent.
        # The volume.reload()/commit() SDK methods can only be called from INSIDE
        # a running Modal function, not from the local debugger subprocess.
        # Files written to /mnt/cache are auto-persisted when the sandbox terminates.
        print("Cache volume mounted at /mnt/cache (HF models may be pre-cached)")

        # ─── PRE-FLIGHT VERIFICATION ───
        # Detect working Python executable and verify environment
        # Raises INFRASTRUCTURE_ERROR if issues found (caught by orchestration3)
        print("Running pre-flight verification...")
        self._detect_python()
        self._verify_environment()
        print("Pre-flight verification passed.")

        # ─── INSTALL RUNTIME PACKAGES (no rebuild needed!) ───
        # Load packages saved by previous debugging sessions from Modal Volume
        self._install_runtime_packages()

        return self.sandbox

    def ensure_checkpoint(self, checkpoint_name: str) -> str:

        # ─── CHECKPOINT AUTO-DOWNLOAD MODE ───
        # Framework downloads weights automatically (ColabFold, HuggingFace, etc.)
        # Checkpoints are stored in cache volume (TORCH_HOME, HF_HOME)
        print(f"Checkpoint auto-download mode: {checkpoint_name}")
        print("Weights will be downloaded by framework to cache volume on first run")

        # Return the checkpoint name for use in command line
        return checkpoint_name


    def _upload_file_chunked(self, local_path: Path, remote_path: str, chunk_size: int = 40000) -> None:
        import base64

        file_bytes = local_path.read_bytes()
        total_size = len(file_bytes)

        if total_size == 0:
            # Empty file - just touch it
            p = self.sandbox.exec("bash", "-c", f"touch {remote_path}", timeout=30)
            p.wait()
            return

        file_content = base64.b64encode(file_bytes).decode('ascii')

        # Use echo pipe instead of stdin streaming (Modal stdin is broken)
        # Chunk if needed to stay under ARG_MAX (~128KB on Linux, but Modal may have lower limits)
        max_chunk_encoded = 50000  # Safe limit for base64 encoded data in command args

        if len(file_content) <= max_chunk_encoded:
            # Small file - single command
            p = self.sandbox.exec("bash", "-c", f"echo -n {file_content} | base64 -d > {remote_path}", timeout=120)
            p.wait()
        else:
            # Large file - chunk and append
            chunks = [file_content[i:i + max_chunk_encoded] for i in range(0, len(file_content), max_chunk_encoded)]
            for idx, chunk in enumerate(chunks):
                if idx == 0:
                    # First chunk - overwrite
                    p = self.sandbox.exec("bash", "-c", f"echo -n {chunk} | base64 -d > {remote_path}", timeout=120)
                else:
                    # Subsequent chunks - append
                    p = self.sandbox.exec("bash", "-c", f"echo -n {chunk} | base64 -d >> {remote_path}", timeout=120)
                p.wait()

    def _upload_directory(self, local_dir: Path, remote_dir: str) -> int:
        import base64

        # Create remote directory
        p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_dir}")
        p.wait()

        uploaded_count = 0
        for local_file in local_dir.rglob("*"):
            if local_file.is_file():
                # Preserve relative path structure
                rel_path = local_file.relative_to(local_dir)
                remote_path = f"{remote_dir}/{rel_path}"

                # Ensure parent directory exists
                remote_parent = str(Path(remote_path).parent)
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_parent}")
                p.wait()

                # Upload file
                self._upload_file_chunked(local_file, remote_path)
                uploaded_count += 1

        return uploaded_count

    def upload_inputs(self, **input_files) -> Dict[str, str]:
        remote_paths = {}


        if "input_files" in input_files:
            input_value = input_files["input_files"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["input_files"] = input_value
                print(f"  Using cached: input_files = {Path(input_value).name}")
            else:
                # Normal upload logic for local files
                input_type = "file"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["input_files"]
                    if value is not None:
                        remote_paths["input_files"] = str(value)
                        print(f"  Value: input_files = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "/root/input.pdb".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["input_files"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["input_files"])
                    remote_path = "/root/input.pdb".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["input_files"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: input_files expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["input_files"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["input_files"])
                    remote_path = "/root/input.pdb".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["input_files"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "topology" in input_files:
            input_value = input_files["topology"]

            # Skip if value is None (optional input not provided)
            if input_value is None:
                pass
            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            elif isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["topology"] = input_value
                print(f"  Using cached: topology = {Path(input_value).name}")
            else:
                # Normal upload logic for local files
                input_type = "file"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["topology"]
                    if value is not None:
                        remote_paths["topology"] = str(value)
                        print(f"  Value: topology = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "/root/topology.parm7".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["topology"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["topology"])
                    remote_path = "/root/topology.parm7".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["topology"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: topology expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["topology"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["topology"])
                    remote_path = "/root/topology.parm7".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["topology"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "batch_size" in input_files:
            input_value = input_files["batch_size"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["batch_size"] = input_value
                print(f"  Using cached: batch_size = {Path(input_value).name}")
            else:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["batch_size"]
                    if value is not None:
                        remote_paths["batch_size"] = str(value)
                        print(f"  Value: batch_size = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["batch_size"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["batch_size"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["batch_size"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: batch_size expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["batch_size"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["batch_size"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["batch_size"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "interested_atypes" in input_files:
            input_value = input_files["interested_atypes"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["interested_atypes"] = input_value
                print(f"  Using cached: interested_atypes = {Path(input_value).name}")
            else:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["interested_atypes"]
                    if value is not None:
                        remote_paths["interested_atypes"] = str(value)
                        print(f"  Value: interested_atypes = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["interested_atypes"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["interested_atypes"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["interested_atypes"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: interested_atypes expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["interested_atypes"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["interested_atypes"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["interested_atypes"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "output" in input_files:
            input_value = input_files["output"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["output"] = input_value
                print(f"  Using cached: output = {Path(input_value).name}")
            else:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["output"]
                    if value is not None:
                        remote_paths["output"] = str(value)
                        print(f"  Value: output = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["output"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["output"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["output"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: output expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["output"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["output"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["output"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")


        return remote_paths

    def _build_command(
        self,
        remote_paths: Dict[str, str],
        checkpoint_path: str,
        output_name: str,
        **extra_args
    ) -> str:
        """
        Build prediction command with type-aware argument handling.

        This replaces PREDICTION_CMD.format() with programmatic command construction
        that correctly handles boolean flags (store_true) vs regular arguments.

        Boolean flags (input_type == "bool"):
          - Include flag ONLY (no value) if the input is truthy
          - Example: --no_final_step_noise (flag only, no value)

        Regular args (file, directory, value):
          - Include flag + value
          - Example: --input /path/to/file.pdb

        Args:
            remote_paths: Dict mapping input names to their values/paths
            checkpoint_path: Path to checkpoint file
            output_name: Output filename

        Returns:
            Complete command string ready for execution
        """
        import shlex
        from pathlib import Path

        # Start with base command
        cmd_parts = shlex.split(PREDICTION_CMD_BASE)

        # Track checkpoint name for repos that expect just the stem
        checkpoint_name = Path(checkpoint_path).stem

        # Process each input from INPUTS list
        for inp in INPUTS:
            name = inp.get("name", "")
            flag = inp.get("flag", "")
            input_type = inp.get("input_type", "file")
            is_output = inp.get("is_output", False)
            inp_remote_path = inp.get("remote_path", "")

            if is_output:
                # OUTPUT ARG: Always use fixed OUTPUT_DIR (simple, predictable)
                if flag:
                    ext = inp.get("extension", "")
                    output_path = f"{OUTPUT_DIR}/{name}{ext}" if ext else OUTPUT_DIR
                    cmd_parts.extend([flag, output_path])
                continue

            if input_type == "bool":
                # BOOLEAN FLAG: include flag only (no value) if truthy
                # Get value from remote_paths if provided, otherwise use default
                value = remote_paths.get(name, inp.get("default", False))

                # Convert string representations to bool
                if isinstance(value, str):
                    value = value.lower() not in ("false", "0", "no", "", "none")

                if value and flag:
                    cmd_parts.append(flag)
                    print(f"  Bool flag: {flag} (enabled)")

            elif input_type in ("file", "directory", "value"):
                # REGULAR ARG: include flag + value if value exists
                if name in remote_paths and remote_paths[name]:
                    value = str(remote_paths[name])
                    if flag:
                        cmd_parts.extend([flag, value])
                    else:
                        # Positional argument
                        cmd_parts.append(value)

        # Add checkpoint (handle both full path and name-only formats)
        # Check PREDICTION_CMD to see which format is expected
        if "{checkpoint}" in PREDICTION_CMD or "--checkpoint" in PREDICTION_CMD:
            cmd_parts.extend(["--checkpoint", checkpoint_path])
        if "{checkpoint_name}" in PREDICTION_CMD:
            cmd_parts.extend(["--checkpoint_name", checkpoint_name])

        # NOTE: Outputs are handled in the INPUTS loop above (is_output=True entries)
        # Only add output flags if defined in INPUTS with is_output=True and a flag
        # Do NOT unconditionally add --output - many tools don't support it

        # Add any extra args
        for key, value in extra_args.items():
            if value is not None:
                cmd_parts.extend([f"--{key}", str(value)])

        # Build final command with proper quoting
        return " ".join(shlex.quote(p) for p in cmd_parts)

    def run_prediction(
        self,
        remote_inputs: Dict[str, str],
        checkpoint_path: str,
        output_name: str,
        **extra_args
    ) -> PredictionResult:
        """
        Run prediction command and capture result.

        Args:
            remote_inputs: Dict mapping input names to remote paths
            checkpoint_path: Path to checkpoint file in sandbox
            output_name: Name for output file
            **extra_args: Additional arguments to pass to prediction command

        Returns:
            PredictionResult with success status and captured output
        """
        # ─── STORE FOR DOWNLOAD DISCOVERY ───
        # Save remote_inputs so download_outputs() can find the output directory
        self._last_remote_inputs = remote_inputs
        self._last_output_name = output_name

        # Build command with type-aware handling (bool flags get no values)
        cmd = self._build_command(remote_inputs, checkpoint_path, output_name, **extra_args)

        # Substitute hardcoded 'python' with detected python_cmd
        # This handles cases where the Docker image uses conda/micromamba environments
        import re
        if re.match(r'^python3?\s', cmd):
            # Replace 'python' or 'python3' at start with detected python command
            cmd = re.sub(r'^python3?\s', f'{self.python_cmd} ', cmd)
        elif ' python ' in cmd or ' python3 ' in cmd:
            # Handle 'python -m module' style commands embedded in other commands
            cmd = cmd.replace(' python ', f' {self.python_cmd} ')
            cmd = cmd.replace(' python3 ', f' {self.python_cmd} ')

        # Ensure output directory exists
        self.sandbox.exec("bash", "-c", f"mkdir -p {OUTPUT_DIR}", timeout=30)

        # Set cache env vars so HuggingFace/torch models go to mounted volume
        env_prefix = " ".join([f"{k}={v}" for k, v in CACHE_ENV_VARS.items()])
        full_cmd = f"{env_prefix} {cmd}"

        print(f"\n{'═'*70}")
        print(f"Running prediction...")
        print(f"Command: {cmd}")
        print(f"{'═'*70}\n")

        p = self.sandbox.exec("bash", "-c", full_cmd, timeout=PREDICTION_TIMEOUT_SECONDS)

        # Stream stdout in real-time
        stdout_lines = []
        for line in p.stdout:
            print(line, end="")
            stdout_lines.append(line)

        # Capture stderr
        stderr = p.stderr.read()
        if stderr:
            print(f"\nSTDERR:\n{stderr}")

        p.wait()

        return PredictionResult(
            success=(p.returncode == 0),
            stdout="".join(stdout_lines),
            stderr=stderr,
            returncode=p.returncode,
        )

    def download_outputs(self, output_name: str, local_dir: Optional[Path] = None) -> List[Path]:
        local_dir = local_dir or Path.cwd()
        downloaded = []
        import base64

        # ─── USE FIXED OUTPUT DIRECTORY ───
        # All outputs go to OUTPUT_DIR (created in run_prediction)
        output_dir = OUTPUT_DIR

        print(f"\n{'─'*50}")
        print(f"Collecting outputs from: {output_dir}")
        print(f"{'─'*50}")

        # ─── PRIMARY: DISCOVER ALL FILES IN OUTPUT DIRECTORY ───
        find_cmd = f"find {output_dir} -type f 2>/dev/null | head -500"
        p = self.sandbox.exec("bash", "-c", find_cmd, timeout=60)
        p.wait()
        files = [f.strip() for f in p.stdout.read().split('\n') if f.strip()]

        # ─── FALLBACK: SEARCH FOR COMMON OUTPUT EXTENSIONS ───
        if not files:
            print(f"  No files in {output_dir}, searching {WORKING_DIR} for outputs...")

            # Common bioinformatics/ML output extensions
            extensions = ["fa", "fasta", "pdb", "sdf", "mol2", "json", "csv", "tsv", "npy", "pt", "pkl"]
            ext_pattern = " -o ".join([f'-name "*.{ext}"' for ext in extensions])
            fallback_cmd = f"find {WORKING_DIR} -type f \\( {ext_pattern} \\) 2>/dev/null | head -200"

            p = self.sandbox.exec("bash", "-c", fallback_cmd, timeout=60)
            p.wait()
            files = [f.strip() for f in p.stdout.read().split('\n') if f.strip()]

            # Filter out input files and checkpoints (heuristic)
            files = [f for f in files if not any(x in f.lower() for x in ['input', 'checkpoint', 'weight', 'model_param'])]

        if not files:
            print("  ⚠ Warning: No output files found")
            return downloaded

        print(f"  Found {len(files)} output file(s)")

        # ─── DOWNLOAD ALL DISCOVERED FILES ───
        for remote_file in files:
            try:
                # Compute relative path for local storage (preserve directory structure)
                try:
                    rel_path = Path(remote_file).relative_to(output_dir)
                except ValueError:
                    try:
                        rel_path = Path(remote_file).relative_to(WORKING_DIR)
                    except ValueError:
                        rel_path = Path(remote_file).name

                local_path = local_dir / rel_path
                local_path.parent.mkdir(parents=True, exist_ok=True)

                # Download via base64 encoding
                p = self.sandbox.exec("bash", "-c", f"base64 '{remote_file}'", timeout=120)
                encoded_data = p.stdout.read().strip()
                p.wait()

                if encoded_data and p.returncode == 0:
                    try:
                        data = base64.b64decode(encoded_data)
                        local_path.write_bytes(data)
                        downloaded.append(local_path)
                        # Show relative path for cleaner output
                        print(f"  ✓ {rel_path}")
                    except Exception as decode_err:
                        print(f"  ✗ Failed to decode {rel_path}: {decode_err}")
                else:
                    print(f"  ✗ Failed to read {remote_file}")

            except Exception as e:
                print(f"  ✗ Error downloading {remote_file}: {e}")

        # ─── ADVISORY VALIDATION ───
        # Check if we got expected file types (warn but don't fail)
        expected_extensions = set()

        expected_extensions.add(".csv")

        expected_extensions.add(".parquet")

        expected_extensions.add(".pdb")


        if expected_extensions and downloaded:
            found_extensions = {p.suffix.lower() for p in downloaded}
            missing = expected_extensions - found_extensions - {''}  # Remove empty string
            if missing:
                print(f"\n  ⚠ Advisory: Expected {missing} files but found {found_extensions}")
                print(f"    (This may be normal - tool output format may differ from config)")

        print(f"{'─'*50}")
        print(f"Downloaded {len(downloaded)} file(s) to {local_dir}")

        return downloaded

    def sync_local_changes(self):
        import hashlib

        print("Syncing local changes to sandbox...")
        synced_count = 0
        skipped_count = 0

        # Exclude fixmyrepo/ - debugger runs locally, not in sandbox (no need to sync)
        SYNC_EXCLUDE_DIRS = {'.venv', 'venv', '.git', '__pycache__', '.pytest_cache',
                            'node_modules', '.mypy_cache', '.tox', 'dist', 'build',
                            '.eggs', 'site-packages', 'fixmyrepo'}

        for pattern in SYNC_PATTERNS:
            for local_path in self.local_dir.glob(pattern):
                if local_path.is_file():
                    rel_path = local_path.relative_to(self.local_dir)
                    if any(ex in rel_path.parts for ex in SYNC_EXCLUDE_DIRS):
                        continue

                    rel_path_str = str(rel_path)
                    try:
                        file_bytes = local_path.read_bytes()
                        file_hash = hashlib.md5(file_bytes).hexdigest()

                        if self._synced_hashes.get(rel_path_str) == file_hash:
                            skipped_count += 1
                            continue

                        remote_path = f"{WORKING_DIR}/{rel_path}"
                        parent = str(Path(remote_path).parent)
                        self.sandbox.exec("bash", "-c", f"mkdir -p {parent}").wait()

                        # Use _upload_file_chunked which uses echo pipe (Modal stdin is broken)
                        self._upload_file_chunked(local_path, remote_path)

                        self._synced_hashes[rel_path_str] = file_hash
                        print(f"  Synced: {rel_path}")
                        synced_count += 1
                    except Exception as e:
                        print(f"  Failed to sync {rel_path}: {e}")

        if synced_count > 0:
            print(f"Synced {synced_count} changed file(s), skipped {skipped_count} unchanged.")

    def terminate(self):
        if self.sandbox:
            print("Terminating sandbox...")
            self.sandbox.terminate()
            self.sandbox = None

# CLAUDE AGENT INTEGRATION - THE CORE DEBUGGING LOGIC

async def fix_error_with_claude(
    client: ClaudeSDKClient,
    error_stdout: str,
    error_stderr: str,
    attempt: int,
    manager: "ModalSandboxManager",  # Required for runtime package installation
):
    """
    Send error to Claude Agent and let it fix the code.

    This is the CORE of the autonomous debugging loop:
    1. Claude analyzes the error output
    2. Claude edits local files to fix the issue
    3. Changes are synced to sandbox (handled by caller)
    4. Returns status indicating what to do next

    IMPORTANT: Uses ClaudeSDKClient for session continuity - Claude remembers
    previous fix attempts and won't repeat failed fixes.

    Args:
        client: ClaudeSDKClient instance (maintains conversation history)
        error_stdout: Captured stdout from failed prediction
        error_stderr: Captured stderr from failed prediction
        attempt: Current attempt number
        manager: ModalSandboxManager instance for runtime package installation

    Returns:
        True - Claude made fixes, should retry in same sandbox
        False - Claude cannot fix (CANNOT_FIX), stop trying
        "NEEDS_REBUILD" - Claude added FOUNDATION packages, needs image rebuild
        "RUNTIME_INSTALLED" - Claude added runtime package, retry immediately
    """

    # ─── CLAUDE FIXING PROMPT ───
    # For first attempt, provide full context. For follow-ups, Claude remembers.
    if attempt == 1:
        prompt = f"""Debugging {REPO_NAME}. Prediction failed.

## ERROR
```
{error_stdout[-3000:]}

{error_stderr[-2000:] if error_stderr else ""}
```

## CONTEXT
Repository: {REPO_NAME}
Sandbox working directory: {WORKING_DIR}
{REPO_NOTES}
{("## EXECUTION STRATEGY (from README)\n" + EXECUTION_STRATEGY[:2000] + "\n") if EXECUTION_STRATEGY else ""}
## PHASE 1: ANALYZE
Identify the error type:
1. **Import/Module error** → missing package or wrong import path
2. **File/Path error** → missing file, wrong path, permission issue
3. **Runtime error** → logic bug, type mismatch, assertion failure
4. **Data error** → input format issue, missing data, schema mismatch

## PHASE 2: CLASSIFY (for package errors only)
For ModuleNotFoundError/ImportError, determine package category:
- **FOUNDATION**: Requires CUDA/compilation at build time (torch, jax, tensorflow, flash-attn, apex, deepspeed, triton, xformers, rdkit, openmm)
- **RUNTIME**: Pure Python or binary wheels that install quickly (everything else)

## PHASE 3: FIX
Apply the appropriate fix based on error type:
- **Code bug** → Edit the source file to fix the issue
- **Missing RUNTIME package** → Signal: `RUNTIME_INSTALL: package_name`
- **Missing FOUNDATION package** → Signal: `NEEDS_REBUILD: package requires compilation`
- **Unfixable environment issue** → Signal: `CANNOT_FIX: reason`

## CONSTRAINTS
- Your file edits sync automatically to the remote sandbox
- Do NOT run shell commands (pip install, python, uv) - they won't work
- Do NOT guess - investigate the actual error traceback
- Do NOT repeat a fix that already failed - try a different approach
- Signal immediately after applying fix (don't continue exploring)

## SIGNALS (respond with ONE)
- `FIXED` - code changes made that address the error
- `RUNTIME_INSTALL: package` - lightweight package, installs in seconds
- `NEEDS_REBUILD: reason` - foundation package, requires image rebuild
- `CANNOT_FIX: reason` - impossible to fix from this context"""
    else:
        # Follow-up prompt - Claude remembers previous context
        prompt = f"""Previous fix failed. New error (attempt {attempt}/{MAX_RETRIES}):

## ERROR
```
{error_stdout[-3000:]}

{error_stderr[-2000:] if error_stderr else ""}
```

## REFLECTION
- Same error → your fix didn't address root cause, try different approach
- New error → progress, but something else broke

## CONSTRAINTS
- You have context from previous attempts - do NOT repeat failed fixes
- Investigate WHY the previous fix didn't work
- Signal immediately after fix

## SIGNALS
- `FIXED` - code changes made
- `RUNTIME_INSTALL: package` - lightweight package
- `NEEDS_REBUILD: reason` - foundation/CUDA package
- `CANNOT_FIX: reason` - truly unfixable"""

    print(f"\n{'═'*70}")
    print(f"Claude is analyzing error (attempt {attempt}/{MAX_RETRIES})...")
    print(f"{'═'*70}\n")

    fixed = False
    gave_up = False
    needs_rebuild = False
    runtime_install_pkg = None

    # Use client.query() for session continuity
    await client.query(prompt)

    async for message in client.receive_response():
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    text = block.text
                    print(text)

                    # Check for RUNTIME_INSTALL first (preferred - no rebuild!)
                    if "RUNTIME_INSTALL:" in text.upper():
                        import re
                        match = re.search(r"RUNTIME_INSTALL:\s*(\S+)", text, re.IGNORECASE)
                        if match:
                            # Strip markdown formatting characters (**, *, `, etc.)
                            runtime_install_pkg = match.group(1).strip().strip('*`_')

                    if "FIXED" in text.upper():
                        fixed = True
                    if "CANNOT_FIX" in text.upper() or "GIVE UP" in text.upper():
                        gave_up = True
                    if "NEEDS_REBUILD" in text.upper():
                        needs_rebuild = True
                        # Print signal for orchestration3 to detect
                        print(f"\nNEEDS_REBUILD: {text}")

        if isinstance(message, ResultMessage):
            if message.is_error:
                print(f"Claude encountered an error: {message.result}")
                gave_up = True

    # ─── HANDLE RUNTIME_INSTALL (highest priority - fastest path) ───
    if runtime_install_pkg:
        pkg_normalized = runtime_install_pkg.lower().replace("-", "_").split("==")[0]

        # Check if it's actually a foundation package
        if pkg_normalized in FOUNDATION_SET:
            print(f"  Note: {runtime_install_pkg} is a foundation package, using NEEDS_REBUILD instead")
            return "NEEDS_REBUILD"

        # Install at runtime using manager (passed as parameter)
        success = manager._runtime_install_package(runtime_install_pkg)
        if success:
            return "RUNTIME_INSTALLED"
        else:
            # Runtime install failed - fall back to image rebuild
            # (package may not exist, network error, or requires compilation)
            print(f"  Runtime install failed for {runtime_install_pkg} - triggering rebuild")
            return "NEEDS_REBUILD"

    # NEEDS_REBUILD means exit immediately so orchestration3 can rebuild
    if needs_rebuild:
        return "NEEDS_REBUILD"  # Special signal for main loop

    if gave_up:
        return False  # Cannot fix

    return True  # Should retry

async def fix_fixmyrepo_debugger_itself(
    error_stdout: str,
    error_stderr: str,
    cwd: str
) -> bool:
    """
    Meta-fix: When CANNOT_FIX occurs, try to fix THIS debugger file.

    This handles environment/image issues by modifying:
    - CONDA_PACKAGES / PIP_PACKAGES lists
    - DOCKER_IMAGE version
    - PATH / environment variables
    - Image build commands

    After fixing, the script will be re-run from scratch to rebuild.

    Uses ClaudeSDKClient for a dedicated meta-fix session.

    Args:
        error_stdout: Captured stdout from failed run
        error_stderr: Captured stderr from failed run
        cwd: Working directory for file operations

    Returns:
        True if Claude fixed this file (should rebuild)
        False if impossible to fix
    """


    image_context = """Image type: Built FROM SCRATCH with micromamba + uv
Editable: CONDA_PACKAGES, PIP_PACKAGES, CONDA_CHANNELS, env vars, run_commands"""


    prompt = f"""Modal sandbox environment failed. Runtime fix not possible.

## ERROR
```
{error_stdout[-4000:]}

{error_stderr[-2000:] if error_stderr else ""}
```

## TARGET
File: `fixmyrepo_debugger.py` (current directory)
{image_context}

## PHASE 1: DIAGNOSE
Identify the failure point:
1. **WHAT failed** — exact command, script, or package
2. **WHERE in build chain** — apt_install, pip_install, conda_install, run_commands
3. **WHY it failed** — missing dependency, version conflict, compilation error, path issue

## PHASE 2: LOCATE
Find the relevant code section in the debugger:
- **Package lists**: `CONDA_PACKAGES`, `PIP_PACKAGES` constants
- **Image definition**: `ModalSandboxManager._build_image()` method
- **Environment**: `.env()` calls for PATH, LD_LIBRARY_PATH, CUDA_HOME
- **Build commands**: `.run_commands()` for setup scripts

## PHASE 3: FIX
Apply a targeted fix:
- **Missing package** → add to appropriate package list
- **Version conflict** → pin or remove conflicting package
- **Build-time CUDA error** → remove package that requires nvcc at build time
- **Path issue** → fix PATH or MAMBA_ROOT_PREFIX in .env()
- **Library mismatch** → add libstdcxx-ng or fix LD_LIBRARY_PATH

## CONSTRAINTS
- Edit ONLY `fixmyrepo_debugger.py` — no other files
- CUDA SDK unavailable at build time — packages requiring nvcc must be removed
- Removing optional packages is valid — check if functionality is core or auxiliary
- Do NOT guess — read the error traceback carefully
- Modal uses /bin/sh — avoid bash-only syntax in run_commands

## SIGNALS
- `FIXED_DEBUGGER` — changes made that address the build failure
- `IMPOSSIBLE` — cannot be fixed (missing proprietary tools, fundamental incompatibility)"""

    # Use ClaudeSDKClient for meta-fix session (separate from main debug session)
    options = ClaudeAgentOptions(
        allowed_tools=["Read", "Edit"],  # Only need to read and edit the debugger file
        disallowed_tools=["Bash", "Write", "Task", "WebFetch", "WebSearch"],  # Focused scope
        permission_mode="acceptEdits",
        cwd=cwd,
        max_turns=10,
    )

    print(f"\n{'═'*70}")
    print("CANNOT_FIX: Claude is attempting to fix fixmyrepo_debugger.py...")
    print(f"{'═'*70}\n")

    fixed = False
    impossible = False

    async with ClaudeSDKClient(options=options) as meta_client:
        await meta_client.query(prompt)

        async for message in meta_client.receive_response():
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        text = block.text
                        print(text)

                        if "FIXED_DEBUGGER" in text.upper():
                            fixed = True
                        if "IMPOSSIBLE" in text.upper():
                            impossible = True

            if isinstance(message, ResultMessage):
                if message.is_error:
                    print(f"Claude encountered an error: {message.result}")

    return fixed and not impossible

def sync_packages_to_result1() -> bool:
    import re
    import ast
    import json

    debugger_path = Path(__file__).resolve()

    # Find result1.json path: workspace is {project_root}/workspaces/{repo}/
    # result1.json is at {project_root}/fixmyrepo/results/orch1/sbloop_result1_{repo}.json
    workspace_dir = debugger_path.parent
    project_root = workspace_dir.parent.parent
    result1_path = project_root / "fixmyrepo" / "results" / "orch1" / f"sbloop_result1_{REPO_NAME}.json"

    if not result1_path.exists():
        print(f"Warning: result1.json not found at {result1_path}")
        return False

    try:
        # Extract current PIP_PACKAGES from this debugger file
        debugger_content = debugger_path.read_text()
        match = re.search(r'^PIP_PACKAGES\s*=\s*(\[.*?\])', debugger_content, re.MULTILINE | re.DOTALL)
        if not match:
            print("Warning: Could not find PIP_PACKAGES in debugger file")
            return False

        # Parse the list (handle multiline)
        pip_packages_str = match.group(1)
        # Clean up for ast.literal_eval
        pip_packages_str = pip_packages_str.replace('\n', '').replace('  ', ' ')
        current_packages = ast.literal_eval(pip_packages_str)

        # Load result1.json
        result1 = json.loads(result1_path.read_text())
        original_packages = result1.get("pip_packages", [])

        # Find new packages
        original_set = set(original_packages)
        new_packages = [p for p in current_packages if p not in original_set]

        if not new_packages:
            return False

        # Add new packages to result1
        result1["pip_packages"] = current_packages
        result1_path.write_text(json.dumps(result1, indent=2))

        print(f"\n{'─'*70}")
        print(f"✓ Synced {len(new_packages)} new package(s) to result1.json:")
        for pkg in new_packages:
            print(f"  + {pkg}")
        print(f"{'─'*70}\n")

        return True

    except Exception as e:
        print(f"Warning: Failed to sync packages to result1.json: {e}")
        return False

def rerun_from_scratch(args_list: List[str]) -> int:
    print(f"\n{'═'*70}")
    print("RE-RUNNING FROM SCRATCH (rebuilding image)...")
    print(f"{'═'*70}\n")

    cmd = ["uv", "run", "python", __file__] + args_list
    print(f"Running: {' '.join(cmd)}\n")

    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    return result.returncode

# MAIN AUTONOMOUS DEBUG LOOP

async def autonomous_debug_loop(

    input_files_path: str,

    topology_path: str,

    batch_size_path: str,

    interested_atypes_path: str,

    output_path: str,

    output_name: str = "all",

    checkpoint: str = DEFAULT_CHECKPOINT,
) -> Dict[str, Any]:
    """
    Main autonomous debug loop.

    Flow:
    ┌─────────────────────────────────────────────────────────────────┐
    │  1. Create sandbox (keep alive for all attempts)                │
    │  2. Create Claude client (session continuity for all fixes)     │
    │  3. Upload inputs & ensure checkpoint                           │
    │  4. Run prediction                                              │
    │     ├─ SUCCESS → Download output, return                        │
    │     └─ FAILURE → Send to Claude                                 │
    │         ├─ FIXED → Sync changes, goto 4                         │
    │         └─ CANNOT_FIX → Return for meta-fix                     │
    │  5. Repeat until success or max retries                         │
    └─────────────────────────────────────────────────────────────────┘

    IMPORTANT: Uses ClaudeSDKClient for session continuity. Claude remembers
    all previous fix attempts, making debugging more efficient.

    Returns:
        Dict with:
        - success: bool
        - attempts: int
        - needs_rebuild: bool (if CANNOT_FIX occurred)
        - last_stdout/last_stderr: str (if failed)
    """

    manager = ModalSandboxManager()
    cwd = str(Path(__file__).parent.resolve())

    # Create outputs directory for downloaded results
    outputs_dir = Path(cwd) / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Configure Claude client for the debugging session
    # Session continuity: Claude remembers previous fix attempts
    client_options = ClaudeAgentOptions(
        allowed_tools=["Read", "Edit", "Write", "Glob", "Grep", "Bash"],
        disallowed_tools=["Task", "WebFetch", "WebSearch"],  # Focus on local fixes
        permission_mode="acceptEdits",
        cwd=cwd,
        max_turns=15,
    )

    try:
        # ─── SETUP ───
        manager.create()  # Uses SANDBOX_TIMEOUT_MINUTES from config
        checkpoint_path = manager.ensure_checkpoint(checkpoint)

        print("\nUploading input files...")
        remote_inputs = manager.upload_inputs(

            input_files=input_files_path,

            topology=topology_path,

            batch_size=batch_size_path,

            interested_atypes=interested_atypes_path,

            output=output_path,

        )

        attempt = 0

        # ─── CAPTURE DEBUGGER STATE FOR SELF-EDIT DETECTION ───
        # If Claude edits this debugger file itself (e.g., _build_command),
        # we must restart the process to pick up the changes.
        # Python modules are loaded once - methods in memory won't auto-update.
        debugger_file = Path(__file__)
        debugger_mtime_before = debugger_file.stat().st_mtime

        # ─── MAIN LOOP WITH CLAUDE SESSION ───
        # Using ClaudeSDKClient maintains conversation history across fix attempts
        async with ClaudeSDKClient(options=client_options) as claude_client:
            while attempt < MAX_RETRIES:
                attempt += 1

                result = manager.run_prediction(
                    remote_inputs=remote_inputs,
                    checkpoint_path=checkpoint_path,
                    output_name=output_name,

                )

                if result.success:
                    print(f"\n{'═'*70}")
                    print(f"✓ SUCCESS on attempt {attempt}!")
                    print(f"{'═'*70}\n")

                    # Download outputs to fixmyrepo/outputs/ directory
                    downloaded = manager.download_outputs(output_name, local_dir=outputs_dir)
                    return {
                        "success": True,
                        "attempts": attempt,
                        "outputs": [str(p) for p in downloaded],
                    }

                # ─── ERROR: Let Claude fix it ───
                print(f"\n{'═'*70}")
                print(f"✗ FAILED (attempt {attempt}/{MAX_RETRIES})")
                print(f"{'═'*70}")

                if attempt >= MAX_RETRIES:
                    print("Max retries reached.")
                    break

                # Pass the client and manager for session continuity and runtime installs
                fix_result = await fix_error_with_claude(
                    claude_client, result.stdout, result.stderr, attempt, manager
                )

                if fix_result == "RUNTIME_INSTALLED":
                    # RUNTIME_INSTALLED: Package installed in sandbox (no rebuild!)
                    # Re-run prediction immediately without incrementing attempt
                    print("\n" + "─"*50)
                    print("RUNTIME_INSTALLED: Package installed in sandbox.")
                    print("Re-running prediction immediately (no rebuild)...")
                    print("─"*50 + "\n")
                    # Don't increment attempt - this was a quick fix
                    attempt -= 1  # Counter increment at start of loop, so decrement here
                    continue

                if fix_result == "NEEDS_REBUILD":
                    print("\n" + "═"*70)
                    print("NEEDS_REBUILD: Claude added packages that require image rebuild.")
                    print("Exiting so orchestration3 can rebuild the sandbox image.")
                    print("═"*70 + "\n")

                    # Return special status to trigger rebuild in orchestration3
                    return {
                        "success": False,
                        "attempts": attempt,
                        "needs_rebuild": True,
                        "last_stdout": result.stdout,
                        "last_stderr": result.stderr,
                    }

                if not fix_result:
                    print("\n" + "═"*70)
                    print("CANNOT_FIX: Claude cannot fix this error in the runtime sandbox.")
                    print("This is likely an environment/image issue.")
                    print("═"*70 + "\n")

                    # Return special status to trigger meta-fix
                    return {
                        "success": False,
                        "attempts": attempt,
                        "needs_rebuild": True,
                        "last_stdout": result.stdout,
                        "last_stderr": result.stderr,
                    }

                # ─── CHECK FOR DEBUGGER SELF-EDIT ───
                # If Claude edited this debugger file itself (e.g., _build_command, INPUTS),
                # we must restart the entire process to pick up the changes.
                # Python modules are loaded once - methods in memory won't auto-update.
                debugger_mtime_after = debugger_file.stat().st_mtime
                if debugger_mtime_after != debugger_mtime_before:
                    print("\n" + "═"*70)
                    print("DEBUGGER SELF-EDIT DETECTED")
                    print("The debugger's own code was modified (e.g., _build_command).")
                    print("Restarting process to load the fixed code...")
                    print("═"*70 + "\n")

                    # Terminate current sandbox before restart
                    manager.terminate()

                    # Restart with original CLI args - new process loads fixed code
                    exit_code = rerun_from_scratch(sys.argv[1:])
                    sys.exit(exit_code)

                # ─── SYNC FIXES AND RETRY ───
                print("\nSyncing local changes to sandbox...")
                manager.sync_local_changes()

                # ─── RELOAD INPUTS FROM DISK ───
                # Claude may have edited INPUTS in the file (e.g., removed invalid flags)
                # We must reload to use the corrected flags in the next run_prediction()
                global INPUTS
                try:
                    import ast
                    import re as reload_re
                    with open(__file__, 'r') as f:
                        file_content = f.read()
                    inputs_match = reload_re.search(
                        r'^INPUTS\s*=\s*(\[.*?^\])',
                        file_content,
                        reload_re.MULTILINE | reload_re.DOTALL
                    )
                    if inputs_match:
                        new_inputs = ast.literal_eval(inputs_match.group(1))
                        INPUTS = new_inputs
                        print(f"  Reloaded INPUTS from disk ({len(INPUTS)} inputs)")
                        # Also rebuild remote_inputs to match new INPUTS structure
                        new_remote_inputs = {}
                        for inp in INPUTS:
                            name = inp["name"]
                            if name in remote_inputs:
                                new_remote_inputs[name] = remote_inputs[name]
                        remote_inputs = new_remote_inputs
                        print(f"  Updated remote_inputs: {list(remote_inputs.keys())}")
                except Exception as e:
                    print(f"  Warning: Could not reload INPUTS from disk: {e}")

                print("Re-running prediction with fixes...\n")

        return {"success": False, "attempts": attempt, "needs_rebuild": False}

    finally:
        # ─── CLEANUP ───
        # Note: Cache volume (HF models, pip wheels) is auto-persisted when sandbox terminates.
        # Modal Volumes in Sandboxes don't support commit()/reload() from the local SDK client.
        manager.terminate()

# CLI ENTRY POINT

def main():
    parser = argparse.ArgumentParser(
        description=f"Autonomous debugger for {REPO_NAME}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
    uv run python fixmyrepo_debugger.py test/data/A001_1KF3A.pdbH -b 10 -atype H,CA,CB,C,N,HA -o all

Available checkpoints: {', '.join(CHECKPOINT_NAMES)}
        """
    )

    # Input arguments - dynamically generated from INPUTS at runtime
    # This respects any edits Claude made to the INPUTS array (e.g., flag name fixes)
    # IMPORTANT: Handle argument types differently:
    # - BOOL args (input_type == "bool"): use action="store_true", never include value
    # - Positional args (flag == ""): use the NAME, no required= (positional is always required)
    # - FLAG args (flag == "--name"): use the FLAG with required= parameter
    for inp in INPUTS:
        arg_name = inp["name"].replace("-", "_")
        input_type = inp.get("input_type", "")
        flag = inp.get("flag", "")
        description = inp.get("description", "")
        required = inp.get("required", False)
        default = inp.get("default")

        if input_type == "bool":
            # BOOLEAN FLAG: store_true - flag only, no value
            if flag:  # Only add if flag is not empty
                parser.add_argument(
                    flag,
                    dest=arg_name,
                    action="store_true",
                    default=bool(default) if default else False,
                    help=description
                )
            # else: bool without flag - skip (can't be a positional bool)
        elif flag:
            # FLAG argument: --flag value
            add_kwargs = {"dest": arg_name, "help": description}
            if required:
                add_kwargs["required"] = True
            elif default is not None:
                add_kwargs["default"] = str(default)
            else:
                add_kwargs["default"] = None
            parser.add_argument(flag, **add_kwargs)
        else:
            # POSITIONAL argument: just the name
            parser.add_argument(inp["name"], help=description)

    # Output arguments
    parser.add_argument("--output", default="all", help="Output filename")


    # Checkpoint selection
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        choices=CHECKPOINT_NAMES,
        help=f"Model checkpoint (default: {DEFAULT_CHECKPOINT})"
    )

    # Debug loop configuration
    parser.add_argument("--max_retries", type=int, default=10, help="Max fix attempts per run")
    parser.add_argument("--max_rebuilds", type=int, default=3, help="Max image rebuilds for CANNOT_FIX")
    parser.add_argument("--_rebuild_count", type=int, default=0, help=argparse.SUPPRESS)

    args = parser.parse_args()

    global MAX_RETRIES
    MAX_RETRIES = args.max_retries

    # ─── RUN DEBUG LOOP ───
    result = asyncio.run(autonomous_debug_loop(

        input_files_path=args.input_files,

        topology_path=args.topology,

        batch_size_path=args.batch_size,

        interested_atypes_path=args.interested_atypes,

        output_path=args.output,

        output_name=args.output,

        checkpoint=args.checkpoint,
    ))

    if result["success"]:
        # Sync any packages that were added during debugging to result1.json
        sync_packages_to_result1()

        print(f"\n✓ Completed successfully in {result['attempts']} attempt(s).")
        print(f"Outputs: {', '.join(result.get('outputs', []))}")
        sys.exit(0)

    # ─── HANDLE NEEDS_REBUILD: Rebuild image with new packages ───
    if result.get("needs_rebuild", False):
        rebuild_count = args._rebuild_count

        if rebuild_count >= args.max_rebuilds:
            print(f"\n{'═'*70}")
            print(f"MAX REBUILDS REACHED ({args.max_rebuilds})")
            print("The environment/image issue could not be resolved.")
            print("Manual intervention required.")
            print(f"{'═'*70}\n")
            sys.exit(1)

        print(f"\nAttempting to fix fixmyrepo_debugger.py (rebuild {rebuild_count + 1}/{args.max_rebuilds})...")

        cwd = str(Path(__file__).parent.resolve())
        fixed = asyncio.run(fix_fixmyrepo_debugger_itself(
            result.get("last_stdout", ""),
            result.get("last_stderr", ""),
            cwd
        ))

        if fixed:
            print("\nfixmyrepo_debugger.py was modified. Re-running from scratch...")

            # RELOAD INPUTS FROM EDITED FILE
            # Claude may have edited the INPUTS array (e.g., fixed flag names).
            # The in-memory INPUTS is stale - we must reload from disk.
            import ast
            import re as reload_re

            updated_inputs = INPUTS  # Fallback to in-memory if reload fails
            old_inputs = INPUTS  # Keep reference to old inputs for value mapping

            try:
                with open(__file__, 'r') as f:
                    file_content = f.read()

                # Parse INPUTS = [...] from the edited file
                # Match multiline list definition
                inputs_match = reload_re.search(
                    r'^INPUTS\s*=\s*(\[.*?^\])',
                    file_content,
                    reload_re.MULTILINE | reload_re.DOTALL
                )
                if inputs_match:
                    updated_inputs = ast.literal_eval(inputs_match.group(1))
                    print(f"  Reloaded INPUTS from disk ({len(updated_inputs)} inputs)")
            except Exception as e:
                print(f"  Warning: Could not reload INPUTS from disk: {e}")
                print(f"  Using in-memory INPUTS (may have stale flags)")

            # BUILD RERUN_ARGS WITH UPDATED FLAGS + OLD VALUES
            # Strategy: Map by INDEX (assume input order is preserved)
            # - Use NEW flags from updated_inputs
            # - Use OLD values from args (which were parsed with old argparse)
            rerun_args = []

            # Build old name -> value mapping from current args
            old_values = {}
            for inp in old_inputs:
                old_name = inp["name"].replace("-", "_")
                old_values[old_name] = getattr(args, old_name, None)

            # First, add positional args IN ORDER (just values, no flags)
            for i, inp in enumerate(updated_inputs):
                if not inp.get("flag"):
                    # Try to get value by index from old inputs
                    if i < len(old_inputs):
                        old_name = old_inputs[i]["name"].replace("-", "_")
                        value = old_values.get(old_name)
                    else:
                        # New input added - try by new name
                        new_name = inp["name"].replace("-", "_")
                        value = getattr(args, new_name, None)

                    if value is not None:
                        rerun_args.append(str(value))

            # Then, add flag args (--flag value pairs) using NEW flags
            for i, inp in enumerate(updated_inputs):
                flag = inp.get("flag")
                if flag:
                    # Try to get value by index from old inputs
                    if i < len(old_inputs):
                        old_name = old_inputs[i]["name"].replace("-", "_")
                        value = old_values.get(old_name)
                    else:
                        # New input added - try by new name
                        new_name = inp["name"].replace("-", "_")
                        value = getattr(args, new_name, None)

                    if value is not None:
                        # Handle boolean flags differently (store_true)
                        if inp.get("input_type") == "bool":
                            if value:  # Only add flag if True
                                rerun_args.append(flag)
                        else:
                            rerun_args.extend([flag, str(value)])

            # Add standard args
            rerun_args.extend([
                "--output", args.output,

                "--checkpoint", args.checkpoint,
                "--max_retries", str(args.max_retries),
                "--max_rebuilds", str(args.max_rebuilds),
                "--_rebuild_count", str(rebuild_count + 1),
            ])

            exit_code = rerun_from_scratch(rerun_args)
            sys.exit(exit_code)
        else:
            print("\nClaude could not fix fixmyrepo_debugger.py. Manual intervention required.")
            sys.exit(1)

    print(f"\n✗ Failed after {result['attempts']} attempt(s).")
    sys.exit(1)

if __name__ == "__main__":
    main()
