from fastapi import FastAPI, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from sklearn.cluster import KMeans

app = FastAPI(title="LUMIÈRE.AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=1,
    min_face_detection_confidence=0.6
)
detector = vision.FaceLandmarker.create_from_options(options)


def classify_face_shape(landmarks, img_w, img_h):
    forehead_y = landmarks[10].y * img_h
    chin_y = landmarks[152].y * img_h
    face_height = abs(chin_y - forehead_y)

    cheek_left_x = landmarks[234].x * img_w
    cheek_right_x = landmarks[454].x * img_w
    cheek_width = abs(cheek_right_x - cheek_left_x)

    jaw_left_x = landmarks[172].x * img_w
    jaw_right_x = landmarks[397].x * img_w
    jaw_width = abs(jaw_right_x - jaw_left_x)

    height_to_cheek = face_height / (cheek_width + 1e-5)
    jaw_to_cheek = jaw_width / (cheek_width + 1e-5)

    if height_to_cheek < 1.22 and jaw_to_cheek > 0.78:
        return {
            "face_shape": "Round / Soft Full",
            "ratios": {"height_to_width": round(height_to_cheek, 2), "jaw_to_cheek": round(jaw_to_cheek, 2)},
            "dos": [
                "Sweep blush high along the upper cheekbones toward the temples for a lifted, sculpted effect.",
                "Add a soft nose-bridge highlight and elongated wing liner to visually lengthen the mid-face."
            ],
            "donts": [
                "Don't place heavy blush low on the apples of your cheeks—it pulls the face downward and adds width.",
                "Don't use overly harsh, round over-lined lips without softening the outer corners."
            ]
        }
    elif jaw_to_cheek < 0.72:
        return {
            "face_shape": "Heart / V-Line",
            "ratios": {"height_to_width": round(height_to_cheek, 2), "jaw_to_cheek": round(jaw_to_cheek, 2)},
            "dos": [
                "Place diffused blush across the mid-cheek and nose tip (Douyin / Strawberry Girl style) to balance a narrower chin.",
                "Focus glossy volume on the center of the lower lip."
            ],
            "donts": [
                "Don't over-highlight the forehead or temples, which widens the upper third.",
                "Don't drag contour sharply down to the chin tip."
            ]
        }
    elif height_to_cheek >= 1.36:
        return {
            "face_shape": "Oval / Elongated",
            "ratios": {"height_to_width": round(height_to_cheek, 2), "jaw_to_cheek": round(jaw_to_cheek, 2)},
            "dos": [
                "Apply horizontal blush across the cheeks and nose bridge to add youthful width and shorten the mid-face.",
                "Experiment freely with gradient inner-lip tints or classic winged liner."
            ],
            "donts": [
                "Don't place blush too high vertically toward the hairline, which stretches proportions further.",
                "Don't over-arch eyebrows too high."
            ]
        }
    else:
        return {
            "face_shape": "Balanced / Soft Square",
            "ratios": {"height_to_width": round(height_to_cheek, 2), "jaw_to_cheek": round(jaw_to_cheek, 2)},
            "dos": [
                "Blend rounded, cloud-like blush across the cheekbones to soften angular jawlines.",
                "Pair dewy skin finish with softly blurred lip edges."
            ],
            "donts": [
                "Don't carve harsh, straight contour lines under the cheekbones.",
                "Don't use heavy matte base products that flatten natural dimension."
            ]
        }


def analyze_skin_undertone(img_bgr, landmarks, img_w, img_h):
    sample_indices = [118, 119, 100, 347, 348, 329, 151]
    patch_radius = max(4, int(img_w * 0.015))
    skin_pixels_bgr = []

    for idx in sample_indices:
        cx = int(landmarks[idx].x * img_w)
        cy = int(landmarks[idx].y * img_h)
        y1, y2 = max(0, cy - patch_radius), min(img_h, cy + patch_radius)
        x1, x2 = max(0, cx - patch_radius), min(img_w, cx + patch_radius)
        patch = img_bgr[y1:y2, x1:x2]
        if patch.size > 0:
            skin_pixels_bgr.append(patch.reshape(-1, 3))

    if not skin_pixels_bgr:
        return {"error": "Could not sample skin region"}

    all_skin_bgr = np.vstack(skin_pixels_bgr).astype(np.uint8)
    skin_lab = cv2.cvtColor(all_skin_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)

    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
    labels = kmeans.fit_predict(skin_lab)
    dominant_cluster = np.argmax(np.bincount(labels))
    dominant_lab = kmeans.cluster_centers_[dominant_cluster]

    dominant_bgr = cv2.cvtColor(np.uint8([[dominant_lab]]), cv2.COLOR_LAB2BGR)[0][0]
    skin_hex = "#{:02x}{:02x}{:02x}".format(int(dominant_bgr[2]), int(dominant_bgr[1]), int(dominant_bgr[0]))

    L_val = float(dominant_lab[0]) * (100.0 / 255.0)
    a_val = float(dominant_lab[1]) - 128.0
    b_val = float(dominant_lab[2]) - 128.0

    if b_val >= 14.5:
        season = "Warm Spring" if L_val >= 62 else "Warm Autumn"
        undertone = "Warm / Golden"
        palette = {
            "blush": "#F48C7F",
            "lip": "#D95D4E",
            "highlight": "#FFE8C8",
            "contour": "#8C6249"
        }
    elif b_val <= 9.5 or (a_val > b_val + 2.0):
        season = "Cool Summer" if L_val >= 62 else "Cool Winter"
        undertone = "Cool / Rosy"
        palette = {
            "blush": "#F285B0",
            "lip": "#C73E67",
            "highlight": "#F7EBF5",
            "contour": "#7A6368"
        }
    else:
        season = "Neutral Soft"
        undertone = "Neutral / Olive Balanced"
        palette = {
            "blush": "#E88B96",
            "lip": "#C45263",
            "highlight": "#FFF0E5",
            "contour": "#826960"
        }

    return {
        "undertone": undertone,
        "color_season": season,
        "detected_skin_hex": skin_hex,
        "cielab_metrics": {
            "L_lightness": round(L_val, 1),
            "a_red_green": round(a_val, 1),
            "b_yellow_blue": round(b_val, 1)
        },
        "recommended_palette": palette
    }


def recommend_makeup_for_face(face_shape: str, undertone: str):
    is_warm = "Warm" in undertone
    is_cool = "Cool" in undertone

    if "Round" in face_shape:
        if is_warm:
            return {
                "top_match": {"id": "latte", "name": "Latte Makeup"},
                "runner_up": {"id": "clean_girl", "name": "Clean Girl"},
                "reason": "Lifted cheekbone bronzer and diagonal peach-caramel blush sculpt fuller cheeks while complementing warm golden undertones."
            }
        elif is_cool:
            return {
                "top_match": {"id": "siren", "name": "Siren / Fox Eye"},
                "runner_up": {"id": "soft_glam", "name": "Soft Glam"},
                "reason": "Elongated foxy wing liner and lifted contour add upward definition to round proportions and flatter cool undertones."
            }
        else:
            return {
                "top_match": {"id": "soft_glam", "name": "Soft Glam"},
                "runner_up": {"id": "clean_girl", "name": "Clean Girl"},
                "reason": "Softly sculpted cheekbones and a diffused wing lift the mid-face while keeping neutral skin balanced."
            }

    elif "Heart" in face_shape:
        if is_warm:
            return {
                "top_match": {"id": "clean_girl", "name": "Clean Girl"},
                "runner_up": {"id": "douyin", "name": "Douyin"},
                "reason": "Dewy cheekbone glow and glossy center-focused lips harmonize with a delicate V-line chin and warm undertones."
            }
        else:
            return {
                "top_match": {"id": "douyin", "name": "Douyin"},
                "runner_up": {"id": "strawberry", "name": "Strawberry Girl"},
                "reason": "Mid-cheek cloud blush, nose-tip flush, and gradient berry lips soften temple width and highlight a V-line jaw."
            }

    elif "Oval" in face_shape:
        if is_warm:
            return {
                "top_match": {"id": "strawberry", "name": "Strawberry Girl"},
                "runner_up": {"id": "latte", "name": "Latte Makeup"},
                "reason": "Horizontal blush swept across the cheeks and nose bridge visually balances longer proportions with a sun-kissed finish."
            }
        else:
            return {
                "top_match": {"id": "classic_glam", "name": "Old Money / Classic Red"},
                "runner_up": {"id": "strawberry", "name": "Strawberry Girl"},
                "reason": "Symmetrical oval proportions carry bold classic red lips and crisp winged liner effortlessly against cool undertones."
            }

    else:  # Balanced / Soft Square
        if is_warm:
            return {
                "top_match": {"id": "soft_glam", "name": "Soft Glam"},
                "runner_up": {"id": "latte", "name": "Latte Makeup"},
                "reason": "Rounded, diffused blush and warm satin lips soften structured jawlines while glowing on warm skin."
            }
        else:
            return {
                "top_match": {"id": "douyin", "name": "Douyin"},
                "runner_up": {"id": "classic_glam", "name": "Old Money / Classic Red"},
                "reason": "Soft-focus blurred lip edges and rounded cheek blush bring ethereal softness to structured bone structure."
            }


def _pt(landmarks, idx, w, h):
    return (int(landmarks[idx].x * w), int(landmarks[idx].y * h))


def _blend_soft_layer(base_img, mask, color_bgr, opacity, blur_kernel):
    if blur_kernel % 2 == 0:
        blur_kernel += 1
    soft_mask = cv2.GaussianBlur(mask.astype(np.float32), (blur_kernel, blur_kernel), 0)
    alpha = (soft_mask / 255.0) * opacity
    alpha_3ch = np.dstack([alpha, alpha, alpha])

    color_layer = np.full_like(base_img, color_bgr, dtype=np.float32)
    blended = base_img.astype(np.float32) * (1.0 - alpha_3ch) + color_layer * alpha_3ch
    return np.clip(blended, 0, 255).astype(np.uint8)


def render_makeup_look(img_bgr, landmarks, look: str):
    h, w, _ = img_bgr.shape
    canvas = img_bgr.copy()
    face_scale = abs(_pt(landmarks, 454, w, h)[0] - _pt(landmarks, 234, w, h)[0])
    blur_large = max(21, int(face_scale * 0.22))
    blur_lip = max(7, int(face_scale * 0.04))

    OUTER_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
    INNER_LIPS = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]

    look_key = look.lower().strip()

    presets = {
        "clean_girl": {
            "blush": (127, 140, 244), "blush_op": 0.24,
            "lip": (99, 108, 205), "lip_op": 0.30, "inner_lip": None,
            "highlight": (215, 238, 255), "high_op": 0.34,
            "contour": None, "contour_op": 0.0,
            "shadow": None, "shadow_op": 0.0,
            "liner": None
        },
        "douyin": {
            "blush": (150, 132, 236), "blush_op": 0.30,
            "lip": (88, 65, 210), "lip_op": 0.42, "inner_lip": (55, 35, 185),
            "highlight": (230, 242, 255), "high_op": 0.35,
            "contour": None, "contour_op": 0.0,
            "shadow": (145, 135, 215), "shadow_op": 0.18,
            "liner": "puppy"
        },
        "soft_glam": {
            "blush": (118, 125, 215), "blush_op": 0.26,
            "lip": (94, 96, 186), "lip_op": 0.38, "inner_lip": None,
            "highlight": (215, 235, 252), "high_op": 0.32,
            "contour": (78, 98, 138), "contour_op": 0.20,
            "shadow": (95, 115, 165), "shadow_op": 0.22,
            "liner": "lifted"
        },
        "latte": {
            "blush": (95, 118, 185), "blush_op": 0.28,
            "lip": (82, 96, 168), "lip_op": 0.38, "inner_lip": None,
            "highlight": (195, 226, 248), "high_op": 0.32,
            "contour": (68, 92, 135), "contour_op": 0.24,
            "shadow": (75, 98, 148), "shadow_op": 0.26,
            "liner": "lifted"
        },
        "strawberry": {
            "blush": (132, 108, 242), "blush_op": 0.34,
            "lip": (96, 72, 224), "lip_op": 0.40, "inner_lip": (72, 48, 200),
            "highlight": (235, 242, 255), "high_op": 0.34,
            "contour": None, "contour_op": 0.0,
            "shadow": (150, 130, 225), "shadow_op": 0.14,
            "liner": None
        },
        "siren": {
            "blush": (125, 105, 175), "blush_op": 0.22,
            "lip": (62, 34, 142), "lip_op": 0.46, "inner_lip": (40, 20, 110),
            "highlight": (235, 240, 250), "high_op": 0.26,
            "contour": (74, 86, 122), "contour_op": 0.26,
            "shadow": (72, 76, 112), "shadow_op": 0.25,
            "liner": "foxy"
        },
        "classic_glam": {
            "blush": (135, 122, 215), "blush_op": 0.22,
            "lip": (42, 32, 198), "lip_op": 0.52, "inner_lip": None,
            "highlight": (245, 244, 255), "high_op": 0.30,
            "contour": (82, 96, 130), "contour_op": 0.18,
            "shadow": (125, 132, 165), "shadow_op": 0.16,
            "liner": "classic"
        }
    }

    cfg = presets.get(look_key, presets["clean_girl"])
    r_cheek = max(12, int(face_scale * 0.13))

    # 1. Sculpted Contour
    if cfg["contour"] is not None:
        contour_mask = np.zeros((h, w), dtype=np.uint8)
        thick_c = max(10, int(face_scale * 0.08))
        cv2.line(contour_mask, _pt(landmarks, 234, w, h), _pt(landmarks, 138, w, h), 255, thick_c)
        cv2.line(contour_mask, _pt(landmarks, 454, w, h), _pt(landmarks, 367, w, h), 255, thick_c)
        nose_thick = max(3, int(face_scale * 0.022))
        cv2.line(contour_mask, _pt(landmarks, 193, w, h), _pt(landmarks, 114, w, h), 200, nose_thick)
        cv2.line(contour_mask, _pt(landmarks, 417, w, h), _pt(landmarks, 343, w, h), 200, nose_thick)
        canvas = _blend_soft_layer(canvas, contour_mask, cfg["contour"], cfg["contour_op"], blur_large)

    # 2. Blush Placement
    blush_mask = np.zeros((h, w), dtype=np.uint8)
    if look_key == "strawberry":
        # Sun-flushed W-sweep across cheeks & nose bridge
        cv2.line(blush_mask, _pt(landmarks, 50, w, h), _pt(landmarks, 118, w, h), 255, max(12, int(r_cheek * 1.05)))
        cv2.line(blush_mask, _pt(landmarks, 118, w, h), _pt(landmarks, 195, w, h), 220, max(8, int(r_cheek * 0.75)))
        cv2.line(blush_mask, _pt(landmarks, 195, w, h), _pt(landmarks, 347, w, h), 220, max(8, int(r_cheek * 0.75)))
        cv2.line(blush_mask, _pt(landmarks, 347, w, h), _pt(landmarks, 280, w, h), 255, max(12, int(r_cheek * 1.05)))
    elif look_key in ["clean_girl", "soft_glam", "latte", "siren", "classic_glam"]:
        # Lifted diagonal sweep along upper cheekbones toward temples
        cv2.line(blush_mask, _pt(landmarks, 50, w, h), _pt(landmarks, 226, w, h), 255, max(12, int(r_cheek * 1.1)))
        cv2.line(blush_mask, _pt(landmarks, 280, w, h), _pt(landmarks, 446, w, h), 255, max(12, int(r_cheek * 1.1)))
    else:  # douyin
        for idx in [118, 347]:
            cv2.circle(blush_mask, _pt(landmarks, idx, w, h), r_cheek, 255, -1)
        cv2.circle(blush_mask, _pt(landmarks, 4, w, h), max(6, int(r_cheek * 0.5)), 220, -1)
        cv2.circle(blush_mask, _pt(landmarks, 152, w, h), max(6, int(r_cheek * 0.45)), 160, -1)

    canvas = _blend_soft_layer(canvas, blush_mask, cfg["blush"], cfg["blush_op"], blur_large)

    # 3. Soft Eyeshadow Wash
    if cfg["shadow"] is not None:
        shadow_mask = np.zeros((h, w), dtype=np.uint8)
        l_lid = np.array([_pt(landmarks, i, w, h) for i in [33, 246, 161, 160, 159, 158, 157, 173, 133]], dtype=np.int32)
        r_lid = np.array([_pt(landmarks, i, w, h) for i in [263, 466, 388, 387, 386, 385, 384, 398, 362]], dtype=np.int32)
        cv2.polylines(shadow_mask, [l_lid], False, 255, max(6, int(face_scale * 0.045)))
        cv2.polylines(shadow_mask, [r_lid], False, 255, max(6, int(face_scale * 0.045)))
        canvas = _blend_soft_layer(canvas, shadow_mask, cfg["shadow"], cfg["shadow_op"], max(11, int(face_scale * 0.07)))

    # 4. Lip Tint & Gradient
    lip_mask = np.zeros((h, w), dtype=np.uint8)
    outer_pts = np.array([_pt(landmarks, i, w, h) for i in OUTER_LIPS], dtype=np.int32)
    cv2.fillPoly(lip_mask, [outer_pts], 255)
    canvas = _blend_soft_layer(canvas, lip_mask, cfg["lip"], cfg["lip_op"], blur_lip)

    if cfg["inner_lip"] is not None:
        inner_mask = np.zeros((h, w), dtype=np.uint8)
        inner_pts = np.array([_pt(landmarks, i, w, h) for i in INNER_LIPS], dtype=np.int32)
        cv2.fillPoly(inner_mask, [inner_pts], 255)
        canvas = _blend_soft_layer(canvas, inner_mask, cfg["inner_lip"], 0.35, blur_lip)

    # 5. Nose Bridge, Tip & Inner-Corner Highlight
    glow_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.line(glow_mask, _pt(landmarks, 6, w, h), _pt(landmarks, 195, w, h), 255, max(3, int(face_scale * 0.02)))
    cv2.circle(glow_mask, _pt(landmarks, 4, w, h), max(4, int(face_scale * 0.025)), 255, -1)
    if look_key in ["douyin", "strawberry", "clean_girl"]:
        cv2.circle(glow_mask, _pt(landmarks, 133, w, h), max(3, int(face_scale * 0.02)), 255, -1)
        cv2.circle(glow_mask, _pt(landmarks, 362, w, h), max(3, int(face_scale * 0.02)), 255, -1)
    canvas = _blend_soft_layer(canvas, glow_mask, cfg["highlight"], cfg["high_op"], max(9, int(face_scale * 0.06)))

    # 6. Tailored Eyeliner Geometry
    if cfg["liner"] is not None:
        liner_mask = np.zeros((h, w), dtype=np.uint8)
        thickness = max(2, int(face_scale * 0.012))
        l_outer, l_mid, l_inner = _pt(landmarks, 33, w, h), _pt(landmarks, 160, w, h), _pt(landmarks, 133, w, h)
        r_outer, r_mid, r_inner = _pt(landmarks, 263, w, h), _pt(landmarks, 387, w, h), _pt(landmarks, 362, w, h)

        if cfg["liner"] == "foxy":
            l_wing = (int(l_outer[0] - face_scale * 0.065), int(l_outer[1] - face_scale * 0.035))
            r_wing = (int(r_outer[0] + face_scale * 0.065), int(r_outer[1] - face_scale * 0.035))
            l_fox = (int(l_inner[0] + face_scale * 0.022), int(l_inner[1] + face_scale * 0.012))
            r_fox = (int(r_inner[0] - face_scale * 0.022), int(r_inner[1] + face_scale * 0.012))
            cv2.line(liner_mask, l_inner, l_fox, 255, thickness)
            cv2.line(liner_mask, r_inner, r_fox, 255, thickness)
        elif cfg["liner"] == "classic":
            l_wing = (int(l_outer[0] - face_scale * 0.052), int(l_outer[1] - face_scale * 0.026))
            r_wing = (int(r_outer[0] + face_scale * 0.052), int(r_outer[1] - face_scale * 0.026))
        elif cfg["liner"] == "lifted":
            l_wing = (int(l_outer[0] - face_scale * 0.048), int(l_outer[1] - face_scale * 0.022))
            r_wing = (int(r_outer[0] + face_scale * 0.048), int(r_outer[1] - face_scale * 0.022))
        else:  # puppy
            l_wing = (int(l_outer[0] - face_scale * 0.045), int(l_outer[1] - face_scale * 0.008))
            r_wing = (int(r_outer[0] + face_scale * 0.045), int(r_outer[1] - face_scale * 0.008))

        cv2.line(liner_mask, l_mid, l_outer, 255, thickness)
        cv2.line(liner_mask, l_outer, l_wing, 255, thickness)
        cv2.line(liner_mask, r_mid, r_outer, 255, thickness)
        cv2.line(liner_mask, r_outer, r_wing, 255, thickness)

        liner_color = (42, 34, 38) if cfg["liner"] == "lifted" else (24, 20, 22)
        canvas = _blend_soft_layer(canvas, liner_mask, liner_color, 0.72, 3)

    return canvas


@app.get("/")
def health_check():
    return {"status": "LUMIÈRE.AI backend is running"}


@app.post("/analyze-face")
async def analyze_face(file: UploadFile = File(...)):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        return {"error": "Invalid image file"}

    h, w, _ = img.shape
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
    results = detector.detect(mp_image)

    if not results.face_landmarks:
        return {"error": "No face detected. Make sure your face is clearly visible."}

    landmarks = results.face_landmarks[0]
    shape_analysis = classify_face_shape(landmarks, w, h)
    color_analysis = analyze_skin_undertone(img, landmarks, w, h)
    recommendation = recommend_makeup_for_face(
        shape_analysis["face_shape"],
        color_analysis["undertone"]
    )

    return {
        "geometry": shape_analysis,
        "color_profile": color_analysis,
        "makeup_recommendation": recommendation
    }


@app.post("/apply-makeup")
async def apply_makeup(
    file: UploadFile = File(...),
    look: str = Query(
        "clean_girl",
        enum=["clean_girl", "douyin", "soft_glam", "latte", "strawberry", "siren", "classic_glam"]
    )
):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        return {"error": "Invalid image file"}

    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
    results = detector.detect(mp_image)

    if not results.face_landmarks:
        return {"error": "No face detected. Make sure your face is clearly visible."}

    landmarks = results.face_landmarks[0]
    rendered = render_makeup_look(img, landmarks, look)

    success, encoded_png = cv2.imencode(".png", rendered)
    if not success:
        return {"error": "Failed to encode output image"}

    return Response(content=encoded_png.tobytes(), media_type="image/png")