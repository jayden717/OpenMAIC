"""Serve OpenMAIC v1.6.1's legacy MinerU endpoint using the local 4.2.3 SDK."""

import base64
import logging
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated, Literal

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

os.environ.setdefault("MINERU_MODEL_SMALL_BACKEND", "onnx")
os.environ.setdefault("MINERU_MODEL_ONNX_DEVICE", "cpu")

from docvortex.export import materialize_middle, validate_materialized_assets
from mineru.parser import parse
from mineru.render import render_content_list, render_markdown


app = FastAPI(title="OpenMAIC MinerU Bridge")
log = logging.getLogger("uvicorn.error")
parse_lock = Lock()

OFFICE_SUFFIXES = {".docx", ".pptx", ".xlsx"}
OCR_SUFFIXES = {".pdf", ".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".jp2"}
MAX_FILE_BYTES = 100 * 1024 * 1024


@app.get("/")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "openmaic-mineru-bridge"}


@app.post("/file_parse")
def file_parse(
    files: Annotated[list[UploadFile], File()],
    parse_method: Annotated[Literal["auto", "ocr", "txt"], Form()] = "auto",
    return_content_list: Annotated[bool, Form()] = True,
    return_images: Annotated[bool, Form()] = True,
) -> dict:
    # OpenMAIC uploads one document (or PDF chunk) per request.
    if len(files) != 1:
        raise HTTPException(422, "Send one document in the 'files' field.")

    upload = files[0]
    filename = upload.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix not in OCR_SUFFIXES | OFFICE_SUFFIXES:
        raise HTTPException(415, "Unsupported MinerU document format.")
    if upload.size == 0:
        raise HTTPException(422, "The document is empty.")
    if upload.size is not None and upload.size > MAX_FILE_BYTES:
        raise HTTPException(413, "The document exceeds 100 MiB.")

    tier = "flash" if suffix in OFFICE_SUFFIXES else "basic"
    try:
        # Use a generated path and serialize inference to share one model cache.
        with parse_lock, TemporaryDirectory(prefix="openmaic-mineru-") as directory:
            source = Path(directory) / ("upload" + suffix)
            with source.open("wb") as destination:
                shutil.copyfileobj(upload.file, destination)
            parsed = parse(source, tier=tier, ocr_mode=parse_method)
            middle, assets = materialize_middle(parsed.middle_json)
            validate_materialized_assets(middle, assets)

            result = {"md_content": render_markdown(middle)}
            if return_content_list:
                result["content_list"] = render_content_list(middle)
            if return_images:
                result["images"] = {
                    name: base64.b64encode(payload).decode("ascii")
                    for name, payload in assets.items()
                }
    except Exception as error:
        log.exception("MinerU failed to parse %s input with tier %s", suffix, tier)
        raise HTTPException(502, "Local MinerU parsing failed. See the bridge log.") from error

    return {"results": {filename: result}}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8888)
