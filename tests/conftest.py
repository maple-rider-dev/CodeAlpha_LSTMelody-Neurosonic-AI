import sys
from pathlib import Path

# Allow `import neurosonic` without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Local tool paths (FluidSynth, SoundFont) come from the gitignored .env, if present.
from neurosonic.envfile import load_dotenv  # noqa: E402

load_dotenv()
