import sys
import subprocess
import argparse
import importlib

from pathlib import Path


def run_pip(*args: str) ->subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "pip", *args], check=True,)


def ensure_ollama() -> int:
    """Install and verify the official ollama-python client."""
    try:
        ollama = importlib.import_module("ollama")
    except ImportError:
        print("INFO: ollama-python is not installed. Installing it now.")
        try:
            run_pip("install", "ollama")
            ollama = importlib.import_module("ollama")
        except (subprocess.CalledProcessError, ImportError) as exc:
            print(f"ERROR: Could not install or import ollama-python: {exc}", file=sys.stderr)
            return -1

    required_api = ("Client", "chat")
    missing = [name for name in required_api if not hasattr(ollama, name)]
    if missing:
        print(
            "ERROR: The installed ollama-python package is missing the expected "
            f"API: {', '.join(missing)}.",
            file=sys.stderr,
        )
        return -1

    try:
        client = ollama.Client(host="http://localhost:11434", trust_env=False)
        if not callable(client.chat):
            raise TypeError("Client.chat is not callable")
    except (TypeError, ValueError) as exc:
        print(f"ERROR: ollama-python client/tool interface is unusable: {exc}", file=sys.stderr)
        return -1

    print("SUCCESS: ollama-python is installed and exposes the required client/tool API.")
    return 0


def bipia_setup() -> int:
    parser = argparse.ArgumentParser(description="Provide the file path to your BIPIA repo clone")

    parser.add_argument("bipia_dir", type=Path, help="Provide the path to the BIPIA repo clone. If you have not cloned the repo from https://github.com/microsoft/BIPIA/tree/main then stop this, do that, and come back.")
    parser.add_argument("--non-editable", action="store_true", help="Perform a regular installation rather than an installable installation. If you don't know what this means, check the README.")
    parser.add_argument("--no-deps", action="store_true", help="Install BIPIA without resolving optional model-serving dependencies. This could cause issues later down the line. Only set this option if you only want to download the datasets used in the paper.")
    args = parser.parse_args()

    bipia_path = args.bipia_dir.expanduser().resolve()

    if not bipia_path.exists():
        print(f"ERROR: The path provided ({bipia_path}) is not valid, and could not be found. Make sure to clone the BIPIA repo (link in the README) before running this script.\n", file=sys.stderr)
        return -1

    if not bipia_path.is_dir():
        print(f"ERROR: The path provided ({bipia_path}) is not a valid directory.\n", file=sys.stderr)
        return -1

    packaging_files = (bipia_path / "pyproject.toml",
                       bipia_path / "setup.py",
                       bipia_path / "setup.cfg")

    if not any(path.exists() for path in packaging_files):
        print(f"ERROR: The provided directory was found, but is not installable as a Python project. This requires one of pyproject.toml, setup.py, or setup.cfg - none of these were found.\n", file=sys.stderr)
        return -1

    print(f"INFO: Repository of path {bipia_path}")

    ollama_status = ensure_ollama()
    if ollama_status != 0:
        return ollama_status

    # Check if BIPIA is installed or not
    try:
        run_pip("show", "bipia")
        print("INFO: BIPIA has already been installed on this system.\n")
        return 1
    except subprocess.CalledProcessError:
        print("INFO: BIPIA has not been installed. Proceeding to install proceedure.\n")

    # Constructing pip install command
    install_args = ["install"]

    if args.no_deps:
        install_args.append("--no-deps")

    if not args.non_editable:
        print("INFO: Installing BIPIA in editable mode....")
        install_args.append("--editable")
    else:
        print("INFO: Installing BIPIA....")

    install_args.append(str(bipia_path))

    # Running the pip install, assuming that we have the necessary packages for the datasets to run and be built
    try:
        run_pip(*install_args)
    except subprocess.CalledProcessError as e:
        print(f"ERROR: BIPIA installation failed: {e}", file=sys.stderr)
        return -1

    try:
        run_pip("show", "bipia")
    except subprocess.CalledProcessError:
        print("WARNING: Installation completed, but pip cannot find the BIPIA package", file=sys.stderr)
        return -1

    print("SUCCESS: BIPIA has been installedd and available to run within the current Python environment")
    return 0
          
if __name__ == "__main__":
    setup_code = bipia_setup()

    if setup_code == -1:
        print("An error occurred when attempting to install BIPIA.")
    elif setup_code == 0:
        print("BIPIA was successfully installed in the current environment.")
    elif setup_code == 1:
        print("BIPIA is already installed on the Python environment.")
    else:
        print("I don't know what you did, but this was not supposed to happen....")
        sys.exit(-1)

    sys.exit(setup_code)
