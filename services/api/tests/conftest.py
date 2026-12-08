import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                 # services/api  -> import app
sys.path.insert(0, str(HERE.parents[2] / "src"))     # repo src      -> import voiceguard
