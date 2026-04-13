# app.py
# run: uvicorn app:app --host 127.0.0.1 --port 8000

import os
import re
import traceback
from io import BytesIO
from typing import Tuple, List

import numpy as np
import cv2
from PIL import Image, ImageOps, ImageFilter

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

import pytesseract


# --- Tesseract path (Windows) ---
# daca ai Tesseract instalat in alta parte, schimba aici
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# optional (daca ai probleme cu limbile):
# os.environ["TESSDATA_PREFIX"] = r"C:\Program Files\Tesseract-OCR\tessdata"


app = FastAPI(title="Photo-to-Text OCR")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _limit_max_dim(bgr: np.ndarray, max_dim: int = 2000) -> np.ndarray:
    h, w = bgr.shape[:2]
    m = max(h, w)
    if m <= max_dim:
        return bgr
    scale = max_dim / float(m)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _to_bgr(pil_img: Image.Image) -> np.ndarray:
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _ocr_tesseract(img: np.ndarray, psm: int) -> str:
    # eng merge pt RO+EN in majoritatea cazurilor; poti incerca si "ron+eng" daca ai ron.traineddata
    cfg = f'--oem 3 --psm {psm} -c preserve_interword_spaces=1'
    txt = pytesseract.image_to_string(img, lang="eng", config=cfg)
    return txt.strip()


def _normalize_text(s: str) -> str:
    s = s.replace("\r", "")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _score_text(s: str) -> int:
    # scor simplu: prefera text mai lung + cu litere/cifre, penalizeaza “gibberish”
    if not s:
        return -10_000
    raw = s
    s = s.strip()

    alnum = sum(ch.isalnum() for ch in s)
    letters = sum(ch.isalpha() for ch in s)
    digits = sum(ch.isdigit() for ch in s)
    bad = sum(ch in "@#$%^&*_~" for ch in s)

    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    long_lines = sum(1 for ln in lines if len(ln) >= 6)

    score = 0
    score += min(len(s), 2000)          # lungime
    score += alnum * 2                  # continut util
    score += letters * 2
    score += digits
    score += long_lines * 25            # structura
    score -= bad * 30                   # zgomot
    score -= raw.count("�") * 200
    return score


def _prep_variants(pil_img: Image.Image) -> List[Tuple[str, np.ndarray]]:
    """
    Intoarce 3 variante rapide, nu “mega pipeline” care iti omoara timpul:
    A) grayscale + Otsu
    B) invert daca fundal inchis
    C) upscaling moderat + sharpen + Otsu (pt text mic)
    """
    pil = pil_img.convert("RGB")

    # A: grayscale + Otsu
    bgr = _limit_max_dim(_to_bgr(pil), 1600)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    thr_a = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    # B: inversare daca pare “alb pe rosu/negru”
    mean_a = float(thr_a.mean())
    thr_b = cv2.bitwise_not(thr_a) if mean_a > 127 else thr_a.copy()

    # C: text mic -> upscale moderat (max 2x), sharpen, apoi Otsu
    pil_small = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    w, h = pil_small.size
    scale = 2.0
    # limiteaza sa nu explodeze dimensiunea
    if max(w, h) * scale > 2200:
        scale = 2200 / float(max(w, h))
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    up = pil_small.resize((new_w, new_h), Image.Resampling.LANCZOS)
    up = up.filter(ImageFilter.UnsharpMask(radius=2, percent=160, threshold=2))
    up_bgr = _to_bgr(up)
    up_gray = cv2.cvtColor(up_bgr, cv2.COLOR_BGR2GRAY)
    up_gray = cv2.GaussianBlur(up_gray, (3, 3), 0)
    thr_c = cv2.threshold(up_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    return [
        ("A_otsu", thr_a),
        ("B_invert_if_needed", thr_b),
        ("C_upscale_sharpen_otsu", thr_c),
    ]


def ocr_auto(pil_img: Image.Image) -> str:
    variants = _prep_variants(pil_img)

    # + varianta “raw” (fara threshold) ca sa nu pierzi ROAST
    pil = ImageOps.exif_transpose(pil_img).convert("RGB")
    bgr = _limit_max_dim(_to_bgr(pil), 1800)
    raw_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    raw_gray = cv2.GaussianBlur(raw_gray, (3, 3), 0)
    variants.append(("RAW_gray", raw_gray))

    psms = [6, 4, 11]  # block / column / sparse

    candidates = []
    for name, img in variants:
        for psm in psms:
            try:
                txt = _ocr_tesseract(img, psm=psm)
                txt = _normalize_text(txt)
                sc = _score_text(txt)
                candidates.append((sc, name, psm, txt))
            except Exception:
                continue

    if not candidates:
        return ""

    candidates.sort(key=lambda x: x[0], reverse=True)

    # ia top N rezultate si le combina pe linii (ca sa prinzi si ROAST si COMEDY EVENT)
    top = candidates[:6]

    seen = set()
    merged_lines = []
    for sc, name, psm, txt in top:
        for ln in txt.splitlines():
            line = ln.strip()
            if not line:
                continue
            key = re.sub(r"\s+", " ", line).lower()
            if key in seen:
                continue
            seen.add(key)
            merged_lines.append(line)

    return "\n".join(merged_lines).strip()



@app.post("/photo-to-text")
async def photo_to_text(file: UploadFile = File(...)):
    try:
        content = await file.read()
        pil = Image.open(BytesIO(content))
        pil = ImageOps.exif_transpose(pil)

        # ruleaza OCR in thread, ca sa nu blochezi event loop-ul
        text = await run_in_threadpool(ocr_auto, pil)

        return {"text": text}

    except Exception as e:
        tb = traceback.format_exc()
        return JSONResponse(
            status_code=500,
            content={
                "error": f"OCR a esuat: {type(e).__name__}: {e}",
                "trace": tb,
            },
        )
