import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(path: str, payload: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def ensure_dirs_from_config(cfg: Dict[str, Any]) -> None:
    paths = cfg.get("paths", {})
    for _, p in paths.items():
        p_obj = Path(p)
        if p_obj.suffix:
            p_obj.parent.mkdir(parents=True, exist_ok=True)
        else:
            p_obj.mkdir(parents=True, exist_ok=True)
    Path("external").mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def now_iso() -> str:
    from datetime import datetime

    return datetime.utcnow().isoformat() + "Z"


def normalize_model_name(model: str) -> str:
    m = model.lower().strip()
    aliases = {
        "minilm": "minilm",
        "all-minilm-l6-v2": "minilm",
        "matbert": "matbert",
        "m3rg-iitd/matscibert": "matbert",
        "specter": "specter",
        "openai": "openai",
    }
    return aliases.get(m, m)
