"""Load user-supplied model services from an untracked configuration."""

import json
from pathlib import Path


def load_models():
    path = Path(__file__).with_name("model_info.json")
    if not path.is_file():
        raise ValueError("Create models/model_info.json from models/model_info.example.json and add your own services.")
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("Add your own entries to models/model_info.json before running inference.")
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(key), str) and entry[key].strip()
            for key in ("model_name", "model_arch", "EOS")
        ):
            raise ValueError(f"Entry {i} requires model_name, model_arch and EOS strings.")
        urls = entry.get("model_url")
        if not isinstance(urls, list) or not urls or not all(
            isinstance(url, str) and url.startswith(("http://", "https://")) for url in urls
        ):
            raise ValueError(f"Entry {i} needs a nonempty model_url array of HTTP(S) base URLs.")
        entry["id"] = str(i)
    return entries
