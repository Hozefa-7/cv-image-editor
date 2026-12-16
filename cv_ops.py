"""
cv_ops.py - all image-processing for the CV Image Editor.

Everything here is pure OpenCV + NumPy and is built from the lab concepts:
  Lab 3  : resize, flip, rotation, translation, affine (shear), 4-point perspective
  Lab 4  : salt & pepper / gaussian noise, mean / gaussian / median denoising
  Week 6 : morphology (erode, dilate, open, close, gradient, tophat, blackhat), contours
  Week 7 : global / Otsu / adaptive thresholding, connected components, watershed
  Extra  : brightness/contrast, gamma, HSV, histogram equalisation, CLAHE,
           sharpening, edge detection, artistic effects, vignette.

The pipeline is *non-destructive*: it always starts from the source image and
re-applies every setting, so sliders can be moved freely in real time.

`f` is a spatial factor: slider values (kernel sizes, block sizes, min area...)
are expressed in *preview* pixels. When exporting at full resolution we pass
f = full_width / preview_width so the exported result looks like the preview.
"""
import math

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Default parameters (also defines the type of every GUI control)
# --------------------------------------------------------------------------
DEFAULTS = {
    # Adjust
    "brightness": 0.0, "contrast": 100.0, "gamma": 1.0, "saturation": 100.0,
    "hue": 0.0, "warmth": 0.0, "equalize": "None", "clahe_clip": 2.0,
    "grayscale": False, "invert": False, "auto_wb": False,
    # Noise
    "sp_amount": 0.0, "gauss_sigma": 0.0,
    # Filters
    "blur": "None", "blur_k": 5.0, "sharpen": 0.0,
    "edges": "None", "canny_lo": 50.0, "canny_hi": 150.0,
    # Geometry
    "rotate": 0.0, "scale": 100.0, "tx": 0.0, "ty": 0.0, "shear": 0.0,
    "flip_h": False, "flip_v": False, "expand": True, "border": "Black",
    # Effects
    "effect": "None", "pixel_size": 12.0, "vignette": 0.0, "splash": "None",
    # Overlay
    "text": "", "text_size": 40.0, "text_pos": "Bottom-Right", "text_color": "White",
    "border_px": 0.0, "border_color": "White",
    # Threshold
    "thresh": "None", "thresh_T": 127.0, "block": 31.0, "C": 5.0,
    # Morphology
    "morph": "None", "morph_shape": "Rectangle", "morph_k": 5.0, "morph_iter": 1.0,
    # Detect
    "detect": "None", "min_area": 50.0, "ws_ratio": 0.5,
    "dark_objects": False, "overlay": True,
    "motion": False, "motion_sens": 25.0,
}

SPLASH_TYPES = ["None", "Red", "Orange", "Yellow", "Green", "Cyan", "Blue", "Purple", "Pink"]
_SPLASH_HUES = {"Red": [(0, 10), (170, 180)], "Orange": [(10, 22)], "Yellow": [(22, 35)],
                "Green": [(35, 85)], "Cyan": [(85, 100)], "Blue": [(100, 130)],
                "Purple": [(130, 150)], "Pink": [(150, 170)]}
TEXT_POSITIONS = ["Top-Left", "Top-Center", "Top-Right", "Center",
                  "Bottom-Left", "Bottom-Center", "Bottom-Right"]
COLORS = {"White": (255, 255, 255), "Black": (0, 0, 0), "Red": (40, 40, 230),
          "Yellow": (0, 220, 255), "Green": (80, 200, 60), "Cyan": (230, 220, 0),
          "Blue": (230, 120, 30), "Pink": (180, 105, 255)}
COLOR_NAMES = list(COLORS)

BLUR_TYPES = ["None", "Mean (Box)", "Gaussian", "Median", "Bilateral"]
EDGE_TYPES = ["None", "Canny", "Sobel", "Laplacian"]
EQ_TYPES = ["None", "Global", "CLAHE"]
BORDER_TYPES = ["Black", "White", "Replicate", "Reflect"]
EFFECT_TYPES = ["None", "Sepia", "Pencil Sketch", "Cartoon", "Comic", "Watercolor",
                "Detail Enhance", "Emboss", "Pixelate", "Posterize", "Thermal", "Night Vision",
                "Neon Edges"]
THRESH_TYPES = ["None", "Binary", "Binary Inverse", "Otsu", "Otsu Inverse",
                "Triangle", "Adaptive Mean", "Adaptive Gaussian"]
MORPH_TYPES = ["None", "Erode", "Dilate", "Open", "Close", "Gradient", "Top Hat", "Black Hat"]
MORPH_SHAPES = ["Rectangle", "Ellipse", "Cross"]
DETECT_TYPES = ["None", "Contours", "Count Objects", "Watershed"]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def odd(v, minimum=1):
    v = max(minimum, int(round(v)))
    return v if v % 2 else v + 1


def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def imread_any(path):
    """Unicode-safe imread (cv2.imread fails on non-ASCII Windows paths)."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)  # applies EXIF orientation
    return img


def imwrite_any(path, img):
    ext = (path.rsplit(".", 1)[-1] if "." in path else "png").lower()
    params = []
    if ext in ("jpg", "jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    elif ext == "webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, 95]
    ok, buf = cv2.imencode("." + ext, img, params)
    if not ok:
        raise IOError("OpenCV could not encode ." + ext)
    buf.tofile(path)


def make_preview(img, max_side=1280):
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return img, s


# --------------------------------------------------------------------------
# Lab 3 - geometric transformations
# --------------------------------------------------------------------------
_BORDERS = {
    "Black": (cv2.BORDER_CONSTANT, (0, 0, 0)),
    "White": (cv2.BORDER_CONSTANT, (255, 255, 255)),
    "Replicate": (cv2.BORDER_REPLICATE, 0),
    "Reflect": (cv2.BORDER_REFLECT_101, 0),
}


def geometry(img, p, steps):
    if p["flip_h"] or p["flip_v"]:
        code = -1 if (p["flip_h"] and p["flip_v"]) else (1 if p["flip_h"] else 0)
        img = cv2.flip(img, code)
        steps.append("Flip " + {-1: "both", 1: "horizontal", 0: "vertical"}[code])

    sc = p["scale"] / 100.0
    if abs(sc - 1.0) > 1e-3:
        interp = cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC
        img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=interp)
        steps.append(f"Resize {p['scale']:.0f}%")

    ang, sh = float(p["rotate"]), p["shear"] / 100.0
    txp, typ = p["tx"] / 100.0, p["ty"] / 100.0
    if ang == 0 and sh == 0 and txp == 0 and typ == 0:
        return img

    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    C = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], float)          # move centre to origin
    S = np.array([[1, sh, 0], [0, 1, 0], [0, 0, 1]], float)             # shear
    R = np.vstack([cv2.getRotationMatrix2D((0, 0), ang, 1.0), [0, 0, 1]])  # rotation
    M = R @ S @ C
    if p["expand"]:
        corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float).T
        pts = M @ corners
        xmin, ymin = pts[0].min(), pts[1].min()
        nw = int(math.ceil(pts[0].max() - xmin))
        nh = int(math.ceil(pts[1].max() - ymin))
        M = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], float) @ M
    else:
        nw, nh = w, h
        M = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], float) @ M
    M[0, 2] += txp * w
    M[1, 2] += typ * h
    mode, val = _BORDERS.get(p["border"], _BORDERS["Black"])
    img = cv2.warpAffine(img, M[:2], (max(1, nw), max(1, nh)), flags=cv2.INTER_LINEAR,
                         borderMode=mode, borderValue=val)
    parts = []
    if ang: parts.append(f"rotate {ang:.0f}°")
    if sh: parts.append(f"shear {p['shear']:.0f}%")
    if txp or typ: parts.append(f"translate ({p['tx']:.0f}%, {p['ty']:.0f}%)")
    steps.append("Affine: " + ", ".join(parts))
    return img


def order_points(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left (Lab 3 task 3)."""
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
                    dtype=np.float32)


def perspective_correct(img, pts):
    src = order_points(pts)
    tl, tr, br, bl = src
    w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    w, h = max(w, 2), max(h, 2)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC)


# --------------------------------------------------------------------------
# Point operations / colour
# --------------------------------------------------------------------------
def adjust(img, p, steps):
    if p["auto_wb"]:  # gray-world white balance: scale each channel to the common mean
        means = cv2.mean(img)[:3]
        g = sum(means) / 3.0
        chans = [cv2.convertScaleAbs(c, alpha=g / max(m, 1.0)) for c, m in zip(cv2.split(img), means)]
        img = cv2.merge(chans)
        steps.append("Auto white balance (gray world)")

    a, b = p["contrast"] / 100.0, p["brightness"]
    if a != 1.0 or b != 0:
        # g(x) = a*(f(x) - 128) + 128 + b   (contrast around mid-grey, saturating)
        img = cv2.addWeighted(img, a, img, 0, 128 * (1 - a) + b)
        steps.append(f"Brightness {b:+.0f} / Contrast {p['contrast']:.0f}%")

    g = p["gamma"]
    if abs(g - 1.0) > 1e-3:
        lut = np.clip(((np.arange(256) / 255.0) ** (1.0 / g)) * 255.0, 0, 255).astype(np.uint8)
        img = cv2.LUT(img, lut)
        steps.append(f"Gamma {g:.2f}")

    sat, hue = p["saturation"] / 100.0, int(p["hue"])
    if sat != 1.0 or hue != 0:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        if hue:
            h = ((h.astype(np.int16) + hue) % 180).astype(np.uint8)
        if sat != 1.0:
            s = cv2.convertScaleAbs(s, alpha=sat)
        img = cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)
        steps.append(f"HSV: saturation {p['saturation']:.0f}%, hue {hue:+d}")

    wm = int(p["warmth"])
    if wm:
        base = np.arange(256, dtype=np.int16)
        lut_r = np.clip(base + wm, 0, 255).astype(np.uint8)
        lut_b = np.clip(base - wm, 0, 255).astype(np.uint8)
        b_, g_, r_ = cv2.split(img)
        img = cv2.merge([cv2.LUT(b_, lut_b), g_, cv2.LUT(r_, lut_r)])
        steps.append(f"Warmth {wm:+d}")

    eq = p["equalize"]
    if eq == "Global":
        ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        ycc[:, :, 0] = cv2.equalizeHist(ycc[:, :, 0])
        img = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
        steps.append("Histogram equalisation")
    elif eq == "CLAHE":
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=float(p["clahe_clip"]), tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        steps.append(f"CLAHE clip {p['clahe_clip']:.1f}")

    if p["grayscale"]:
        img = to_bgr(to_gray(img))
        steps.append("Grayscale")
    if p["invert"]:
        img = cv2.bitwise_not(img)
        steps.append("Invert")
    return img


# --------------------------------------------------------------------------
# Lab 4 - noise and denoising filters
# --------------------------------------------------------------------------
def add_noise(img, p, steps, seed):
    amt, sigma = p["sp_amount"] / 100.0, p["gauss_sigma"]
    if amt <= 0 and sigma <= 0:
        return img
    rng = np.random.default_rng(seed)
    if sigma > 0:
        noise = rng.standard_normal(img.shape, dtype=np.float32)
        noise *= sigma
        img = cv2.add(img.astype(np.float32), noise)
        img = np.clip(img, 0, 255).astype(np.uint8)
        steps.append(f"Gaussian noise σ={sigma:.0f}")
    if amt > 0:
        img = img.copy()
        r = rng.random(img.shape[:2])
        img[r < amt / 2] = 0              # pepper
        img[r > 1 - amt / 2] = 255        # salt
        steps.append(f"Salt & pepper {p['sp_amount']:.1f}%")
    return img


def filters(img, p, f, steps):
    bt = p["blur"]
    if bt != "None":
        k = odd(p["blur_k"] * f)
        if bt == "Mean (Box)":
            img = cv2.blur(img, (k, k))
        elif bt == "Gaussian":
            img = cv2.GaussianBlur(img, (k, k), 0)
        elif bt == "Median":
            img = cv2.medianBlur(img, k)
        elif bt == "Bilateral":
            img = cv2.bilateralFilter(img, min(k, 25), 75, 75)
        steps.append(f"{bt} blur k={odd(p['blur_k'])}")

    amt = p["sharpen"] / 100.0
    if amt > 0:  # unsharp masking
        blurred = cv2.GaussianBlur(img, (0, 0), max(0.5, 2.0 * f))
        img = cv2.addWeighted(img, 1 + amt, blurred, -amt, 0)
        steps.append(f"Sharpen {p['sharpen']:.0f}%")

    et = p["edges"]
    if et != "None":
        gray = to_gray(img)
        if et == "Canny":
            e = cv2.Canny(gray, p["canny_lo"], p["canny_hi"])
            steps.append(f"Canny ({p['canny_lo']:.0f}, {p['canny_hi']:.0f})")
        elif et == "Sobel":
            gx = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3))
            gy = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3))
            e = cv2.addWeighted(gx, 0.5, gy, 0.5, 0)
            steps.append("Sobel gradient magnitude")
        else:
            e = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_16S, ksize=3))
            steps.append("Laplacian")
        img = to_bgr(e)
    return img


# --------------------------------------------------------------------------
# Artistic effects
# --------------------------------------------------------------------------
_SEPIA = np.array([[0.131, 0.534, 0.272],
                   [0.168, 0.686, 0.349],
                   [0.189, 0.769, 0.393]], dtype=np.float32)  # BGR -> BGR
_EMBOSS = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32)


def effects(img, p, f, steps):
    ef = p["effect"]
    if ef == "Sepia":
        img = cv2.transform(img, _SEPIA)
    elif ef == "Pencil Sketch":
        gray = to_gray(img)
        blur = cv2.GaussianBlur(255 - gray, (odd(21 * f), odd(21 * f)), 0)
        img = to_bgr(cv2.divide(gray, 255 - blur, scale=256))
    elif ef == "Cartoon":
        gray = cv2.medianBlur(to_gray(img), odd(7 * f, 3))
        edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, odd(9 * f, 3), 2)
        color = cv2.bilateralFilter(img, min(odd(9 * f), 25), 150, 150)
        img = cv2.bitwise_and(color, color, mask=edges)
    elif ef == "Emboss":
        img = cv2.filter2D(img, -1, _EMBOSS)
    elif ef == "Pixelate":
        h, w = img.shape[:2]
        b = max(1, int(round(p["pixel_size"] * f)))
        small = cv2.resize(img, (max(1, w // b), max(1, h // b)), interpolation=cv2.INTER_LINEAR)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    elif ef in ("Watercolor", "Detail Enhance"):
        # edge-preserving filters are slow: run on a reduced copy, then upscale (keeps it real-time)
        h, w = img.shape[:2]
        k = min(1.0, (420 if ef == "Watercolor" else 720) * f / max(h, w))
        small = cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
        if ef == "Watercolor":
            small = cv2.stylization(small, sigma_s=60 * k * max(h, w) / 1000, sigma_r=0.45)
        else:
            small = cv2.detailEnhance(small, sigma_s=10, sigma_r=0.15)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) if k < 1 else small
    elif ef == "Posterize":
        img = (img // 64) * 64 + 32
    elif ef == "Comic":
        poster = (img // 64) * 64 + 32
        edges = cv2.adaptiveThreshold(cv2.medianBlur(to_gray(img), 5), 255,
                                      cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, odd(9 * f, 3), 2)
        img = cv2.bitwise_and(poster, poster, mask=edges)
    elif ef == "Thermal":
        img = cv2.applyColorMap(to_gray(img), cv2.COLORMAP_INFERNO)
    elif ef == "Night Vision":
        g = cv2.equalizeHist(to_gray(img))
        img = cv2.merge([cv2.convertScaleAbs(g, alpha=0.15), g, cv2.convertScaleAbs(g, alpha=0.35)])
    elif ef == "Neon Edges":
        h, w = img.shape[:2]
        e = cv2.Canny(cv2.GaussianBlur(to_gray(img), (5, 5), 0), 50, 150)
        k = max(1, int(round(2 * f)))
        e = cv2.dilate(e, np.ones((k, k), np.uint8))
        ramp = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))
        rainbow = cv2.applyColorMap(ramp, cv2.COLORMAP_HSV)
        neon = cv2.bitwise_and(rainbow, rainbow, mask=e)
        img = cv2.add(neon, cv2.GaussianBlur(neon, (0, 0), max(1.0, 4 * f)))
    if ef != "None":
        steps.append(f"Effect: {ef}")

    sp = p["splash"]
    if sp != "None" and img.ndim == 3:  # colour splash: keep one hue range, rest grayscale
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = np.zeros(img.shape[:2], np.uint8)
        for lo, hi in _SPLASH_HUES[sp]:
            mask |= cv2.inRange(hsv, (lo, 70, 50), (hi, 255, 255))
        mask = cv2.medianBlur(mask, 5)
        gray = to_bgr(to_gray(img))
        img = np.where(mask[:, :, None] > 0, img, gray)
        steps.append(f"Colour splash: keep {sp}")

    v = p["vignette"] / 100.0
    if v > 0:
        h, w = img.shape[:2]
        kx = cv2.getGaussianKernel(w, w * 0.55)
        ky = cv2.getGaussianKernel(h, h * 0.55)
        mask = ky @ kx.T
        mask = (mask / mask.max()).astype(np.float32)
        mask = (1 - v) + v * mask
        img = np.clip(img.astype(np.float32) * mask[:, :, None], 0, 255).astype(np.uint8)
        steps.append(f"Vignette {p['vignette']:.0f}%")
    return img


# --------------------------------------------------------------------------
# Week 7 - thresholding
# --------------------------------------------------------------------------
def threshold(img, p, f, steps, info):
    mode = p["thresh"]
    if mode == "None":
        return img, False
    gray = to_gray(img)
    T = float(p["thresh_T"])
    if mode == "Binary":
        _, out = cv2.threshold(gray, T, 255, cv2.THRESH_BINARY)
        steps.append(f"Global threshold T={T:.0f}")
    elif mode == "Binary Inverse":
        _, out = cv2.threshold(gray, T, 255, cv2.THRESH_BINARY_INV)
        steps.append(f"Global threshold (inv) T={T:.0f}")
    elif mode in ("Otsu", "Otsu Inverse"):
        flag = cv2.THRESH_BINARY if mode == "Otsu" else cv2.THRESH_BINARY_INV
        t, out = cv2.threshold(gray, 0, 255, flag | cv2.THRESH_OTSU)
        info["otsu_T"] = t
        steps.append(f"{mode} → T={t:.0f}")
    elif mode == "Triangle":
        t, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE)
        info["otsu_T"] = t
        steps.append(f"Triangle → T={t:.0f}")
    else:
        method = cv2.ADAPTIVE_THRESH_MEAN_C if mode == "Adaptive Mean" else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        blk = odd(p["block"] * f, 3)
        out = cv2.adaptiveThreshold(gray, 255, method, cv2.THRESH_BINARY, blk, float(p["C"]))
        steps.append(f"{mode} block={odd(p['block'], 3)} C={p['C']:.0f}")
    return out, True


# --------------------------------------------------------------------------
# Week 6 - morphology
# --------------------------------------------------------------------------
_MORPH_OPS = {
    "Open": cv2.MORPH_OPEN, "Close": cv2.MORPH_CLOSE, "Gradient": cv2.MORPH_GRADIENT,
    "Top Hat": cv2.MORPH_TOPHAT, "Black Hat": cv2.MORPH_BLACKHAT,
}
_SHAPES = {"Rectangle": cv2.MORPH_RECT, "Ellipse": cv2.MORPH_ELLIPSE, "Cross": cv2.MORPH_CROSS}


def morphology(img, p, f, steps):
    op = p["morph"]
    if op == "None":
        return img
    k = max(1, int(round(p["morph_k"] * f)))
    it = max(1, int(p["morph_iter"]))
    kernel = cv2.getStructuringElement(_SHAPES[p["morph_shape"]], (k, k))
    if op == "Erode":
        img = cv2.erode(img, kernel, iterations=it)
    elif op == "Dilate":
        img = cv2.dilate(img, kernel, iterations=it)
    else:
        img = cv2.morphologyEx(img, _MORPH_OPS[op], kernel, iterations=it)
    steps.append(f"{op} ({p['morph_shape']} {int(p['morph_k'])}x{int(p['morph_k'])}, ×{it})")
    return img


# --------------------------------------------------------------------------
# Week 6/7 - contours, object counting, watershed
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Pre-built filters (presets). Each is a set of overrides on top of DEFAULTS,
# so they work identically on still images and on the live camera.
# --------------------------------------------------------------------------
PRESETS = {
    "Original": {},
    "Vivid": dict(contrast=120, saturation=150, sharpen=60),
    "HDR Pop": dict(equalize="CLAHE", clahe_clip=3.0, saturation=130, sharpen=80),
    "Warm Sunset": dict(warmth=35, saturation=120, gamma=1.1, vignette=35),
    "Cool Blue": dict(warmth=-35, contrast=110, saturation=90),
    "Vintage": dict(effect="Sepia", contrast=90, gauss_sigma=8, vignette=60),
    "B&W Classic": dict(grayscale=True, contrast=130),
    "Noir": dict(grayscale=True, contrast=170, brightness=-15, vignette=70),
    "Old Film": dict(grayscale=True, gauss_sigma=22, contrast=120, vignette=80),
    "Soft Glow": dict(blur="Bilateral", blur_k=15, brightness=12, saturation=90),
    "Auto Fix": dict(auto_wb=True, equalize="CLAHE", clahe_clip=2.0, sharpen=40),
    "Pencil Sketch": dict(effect="Pencil Sketch"),
    "Watercolor": dict(effect="Watercolor"),
    "Red Splash": dict(splash="Red", contrast=115),
    "Blue Splash": dict(splash="Blue", contrast=115),
    "Cartoon": dict(effect="Cartoon", saturation=140),
    "Comic": dict(effect="Comic", saturation=130),
    "Pop Art": dict(effect="Posterize", saturation=220, contrast=130),
    "Pixel Art": dict(effect="Pixelate", pixel_size=10, saturation=140),
    "Emboss": dict(effect="Emboss"),
    "Thermal": dict(effect="Thermal"),
    "Night Vision": dict(effect="Night Vision", gauss_sigma=15, vignette=70),
    "Neon Edges": dict(effect="Neon Edges"),
    "Inverted": dict(invert=True),
    "Edge Detect": dict(edges="Canny", blur="Gaussian", blur_k=5),
    "Document Scan": dict(thresh="Adaptive Gaussian", block=31, C=10, blur="Median", blur_k=3),
}
# keys a preset never touches (geometry, overlay text/border, motion detection)
PRESET_KEEP = ("rotate", "scale", "tx", "ty", "shear", "flip_h", "flip_v", "expand", "border",
               "text", "text_size", "text_pos", "text_color", "border_px", "border_color",
               "motion", "motion_sens")


def _palette(n, seed=7):
    rng = np.random.default_rng(seed)
    return rng.integers(60, 256, size=(max(n, 1), 3)).astype(np.uint8)


def detect(cur, color_stage, is_binary, p, f, steps, info):
    mode = p["detect"]
    if mode == "None":
        return cur
    gray = to_gray(cur)
    if is_binary:
        mask = gray
    else:
        _, mask = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255,
                                cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if p["dark_objects"]:
        mask = cv2.bitwise_not(mask)
    base = (color_stage if p["overlay"] else to_bgr(cur)).copy()
    if base.shape[:2] != mask.shape[:2]:
        base = cv2.resize(base, (mask.shape[1], mask.shape[0]))
    min_area = p["min_area"] * f * f
    th = max(1, int(round(2 * f)))
    fs = max(0.4, 0.6 * f)

    if mode == "Contours":
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [c for c in cnts if cv2.contourArea(c) >= min_area]
        cv2.drawContours(base, cnts, -1, (0, 255, 0), th)
        n = len(cnts)
    elif mode == "Count Objects":
        num, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        n = 0
        for i in range(1, num):
            x, y, w, h, area = stats[i]
            if area < min_area:
                continue
            n += 1
            cv2.rectangle(base, (x, y), (x + w, y + h), (0, 255, 255), th)
            cv2.putText(base, str(n), (x, max(0, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (0, 0, 255), th, cv2.LINE_AA)
    else:  # Watershed (Week 7 T05)
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        dmax = float(dist.max()) if dist.size else 0.0
        _, sure_fg = cv2.threshold(dist, float(p["ws_ratio"]) * dmax, 255, cv2.THRESH_BINARY)
        sure_fg = sure_fg.astype(np.uint8)
        unknown = cv2.subtract(sure_bg, sure_fg)
        cnt, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        markers = cv2.watershed(base.copy(), markers)
        m = np.clip(markers, 0, None)
        areas = np.bincount(m.ravel(), minlength=int(m.max()) + 1)
        valid = areas >= max(min_area, 1)
        valid[:2] = False                       # 0 = unknown/boundary, 1 = background
        region = valid[m]
        pal = _palette(len(areas))
        colored = pal[m]
        base[region] = cv2.addWeighted(base, 0.45, colored, 0.55, 0)[region]
        keep = np.flatnonzero(valid)
        edge = cv2.dilate((markers == -1).astype(np.uint8), np.ones((th, th), np.uint8)) > 0
        base[edge] = (0, 0, 255)
        n = len(keep)
    info["count"] = n
    label = f"{mode}: {n} object(s)"
    cv2.putText(base, label, (int(10 * f), int(30 * f)), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.4,
                (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(base, label, (int(10 * f), int(30 * f)), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.4,
                (255, 255, 255), th, cv2.LINE_AA)
    steps.append(label)
    return base


# --------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------
def pipeline(src, p, f=1.0, seed=1234):
    """Apply every setting in `p` to `src`. Returns (result_bgr, info)."""
    steps, info = [], {}
    img = to_bgr(src)
    img = geometry(img, p, steps)
    img = adjust(img, p, steps)
    img = add_noise(img, p, steps, seed)
    img = filters(img, p, f, steps)
    img = effects(img, p, f, steps)
    color_stage = img
    img, is_binary = threshold(img, p, f, steps, info)
    img = morphology(img, p, f, steps)
    img = detect(img, color_stage, is_binary, p, f, steps, info)
    img = overlay(to_bgr(img), p, f, steps)
    info["steps"] = steps
    return to_bgr(img), info


# --------------------------------------------------------------------------
# Overlay: border (copyMakeBorder) + text watermark (putText)
# --------------------------------------------------------------------------
def overlay(img, p, f, steps):
    b = int(round(p["border_px"] * f))
    if b > 0:
        img = cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_CONSTANT,
                                 value=COLORS.get(p["border_color"], (255, 255, 255)))
        steps.append(f"Border {int(p['border_px'])}px {p['border_color']}")
    text = str(p["text"]).strip().encode("ascii", "replace").decode()  # Hershey fonts are ASCII only
    if text:
        img = np.ascontiguousarray(img).copy()  # never draw on the caller's source image
        font = cv2.FONT_HERSHEY_DUPLEX
        hpx = max(6, int(p["text_size"] * f))
        th = max(1, hpx // 14)
        scale = cv2.getFontScaleFromHeight(font, hpx, th)
        (tw, tht), base = cv2.getTextSize(text, font, scale, th)
        H, W = img.shape[:2]
        m = max(4, int(hpx * 0.5))
        pos = p["text_pos"]
        x = m if "Left" in pos else (W - tw - m if "Right" in pos else (W - tw) // 2)
        y = tht + m if "Top" in pos else (H - base - m if "Bottom" in pos else (H + tht) // 2)
        col = COLORS.get(p["text_color"], (255, 255, 255))
        shadow = (0, 0, 0) if sum(col) > 300 else (255, 255, 255)
        cv2.putText(img, text, (x, y), font, scale, shadow, th + max(2, th), cv2.LINE_AA)
        cv2.putText(img, text, (x, y), font, scale, col, th, cv2.LINE_AA)
        steps.append(f'Text "{text}"')
    return img


# --------------------------------------------------------------------------
# Motion detection (live camera / video) - frame differencing, Lab 4 absdiff
# --------------------------------------------------------------------------
def motion_detect(prev, frame, out, sens, min_area):
    """Compare two raw frames and draw boxes around moving regions onto `out`."""
    if prev is None or prev.shape != frame.shape:
        return out, 0
    g1 = cv2.GaussianBlur(to_gray(prev), (21, 21), 0)
    g2 = cv2.GaussianBlur(to_gray(frame), (21, 21), 0)
    diff = cv2.absdiff(g1, g2)
    _, m = cv2.threshold(diff, sens, 255, cv2.THRESH_BINARY)
    m = cv2.dilate(m, None, iterations=2)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) >= max(300.0, min_area)]
    out = to_bgr(out).copy()
    sx, sy = out.shape[1] / frame.shape[1], out.shape[0] / frame.shape[0]
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(out, (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy)),
                      (0, 0, 255), 2)
    if cnts:
        cv2.putText(out, "MOTION", (10, out.shape[0] - 15), cv2.FONT_HERSHEY_DUPLEX, 1.0,
                    (0, 0, 255), 2, cv2.LINE_AA)
    return out, len(cnts)


def histogram_image(img, w=256, h=110):
    """Draw a B/G/R (or gray) histogram into an image using OpenCV only."""
    canvas = np.full((h, w, 3), 30, np.uint8)
    for gx in range(0, w, 64):
        cv2.line(canvas, (gx, 0), (gx, h), (45, 45, 45), 1)
    if img.ndim == 3 and not (np.array_equal(img[:, :, 0], img[:, :, 1]) and
                              np.array_equal(img[:, :, 1], img[:, :, 2])):
        chans = [(0, (255, 140, 60)), (1, (90, 220, 90)), (2, (80, 80, 255))]
    else:
        img = to_gray(img)
        chans = [(None, (220, 220, 220))]
    for c, col in chans:
        src = img if c is None else img[:, :, c]
        hist = cv2.calcHist([src], [0], None, [256], [0, 256]).ravel()
        if hist.max() > 0:
            hist = hist / hist.max() * (h - 4)
        xs = np.linspace(0, w - 1, 256)
        pts = np.stack([xs, h - 2 - hist], axis=1).astype(np.int32)
        cv2.polylines(canvas, [pts], False, col, 1, cv2.LINE_AA)
    return canvas
