"""Fill gaps in media_cache.json with Gemini VLM. Cached creatives are never re-inspected."""
from __future__ import annotations

import json
import mimetypes
import os
import tempfile
import time
from pathlib import Path

from schemas import MediaInspection


def write_json_atomic(path: Path, data) -> None:
    """Write via a temp file so a crash can never leave a truncated JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=1)
    for attempt in range(5):  # Windows: antivirus can briefly lock the target
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.2 * (attempt + 1))
    os.replace(tmp, path)


def inspect_missing(store, pool, cache_path: Path, usage_path: Path) -> int:
    missing = {}
    for ad in store.t["ads"]:
        if ad["media_path"] and store.media_for(ad["media_path"]) is None:
            missing.setdefault(ad["media_path"], ad)
    if not missing:
        return 0
    from google.genai import types

    usage = json.loads(usage_path.read_text(encoding="utf-8")) if usage_path.exists() else {"by_model": {}}
    done = 0
    for media_path, ad in missing.items():
        file = store.dir / media_path
        if not file.exists():
            print(f"[media] missing file, skipped: {media_path}")
            continue
        mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        part = types.Part.from_bytes(data=file.read_bytes(), mime_type=mime)
        prompt = (f"Inspect this ad creative (ad_id={ad['ad_id']}). Report only what is visible or audible. "
                  "For video give MM:SS timestamps.")
        try:
            config = types.GenerateContentConfig(response_mime_type="application/json",
                                                 response_json_schema=MediaInspection.model_json_schema())
            response, model = pool.generate([part, prompt], config)
            record = MediaInspection.model_validate_json(response.text).model_dump()
        except Exception as error:  # one bad file must not stop the run
            print(f"[media] failed for {media_path}: {error}")
            continue
        store.media[media_path] = record
        meta = response.usage_metadata
        stats = usage["by_model"].setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        stats["calls"] += 1
        stats["input_tokens"] += meta.prompt_token_count or 0
        stats["output_tokens"] += (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)
        done += 1
        usage["files_inspected"] = len(store.media)
        write_json_atomic(cache_path, store.media)
        write_json_atomic(usage_path, usage)
    return done
