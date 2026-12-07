"""Compatibility entry point for the Artifact Tool presentation builder."""
from pathlib import Path
import os, subprocess
if __name__ == '__main__':
    subprocess.run([os.environ.get('CODEX_PRIMARY_RUNTIME_NODE', 'node'), str(Path(__file__).with_suffix('.mjs'))], check=True)
