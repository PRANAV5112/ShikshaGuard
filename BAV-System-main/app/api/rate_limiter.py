from slowapi import Limiter
from slowapi.util import get_remote_address
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import RATE_LIMIT_PER_MINUTE

limiter = Limiter(key_func=get_remote_address, default_limits=[f"{RATE_LIMIT_PER_MINUTE}/minute"])
