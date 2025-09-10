from ultralytics import YOLO
import os
import cv2
import numpy as np
import easyocr
import json

test_image_dir = "/Users/wonjin-choi/yolo-detection-train/test"
trained_model_path = "/Users/wonjin-choi/yolo-detection-train/runs/segment/train-30epoch-edit/best.pt"
output_dir = "outputs/deskewed"
os.makedirs(output_dir, exist_ok=True)

SAVE_BOTH_COLOR_AND_PROC = True  # 색상 원본(warped)과 가독성 향상본(proc)을 모두 저장
ENHANCE_MODE = "gray"            # "auto" | "binary" | "gray" | "none"
CLAHE_CLIP = 3.0                  # CLAHE contrast limit
CLAHE_TILE = (8, 8)               # CLAHE 타일 크기
UNSHARP_K = 0.8                   # 선명도(언샵 마스크) 강도 (0~1 권장)
BILATERAL_D = 7                   # 노이즈 감소(엣지 보존) 필터 직경
BILATERAL_SIGMA = 50              # 노이즈 감소 sigma
MORPH_OPEN = True                 # 소점/잡티 제거용 열기 연산 사용 여부
MORPH_KERNEL = (3, 3)             # 열기 연산 커널 크기
BIN_METHOD = "otsu"              # "otsu" | "adaptive"
ADAPTIVE_BLOCK = 31               # adaptiveThreshold 블록 크기(홀수)
ADAPTIVE_C = 10                   # adaptiveThreshold 상수 C
FIX_RATIO_ENABLE = True          # 여권 등 고정 비율 보정 활성화
FIX_RATIO = (14, 10)             # (width : height)
RATIO_LONG_EDGE = 1400           # 보정 출력의 긴 변 픽셀 길이

# detection
detection_model = "/Users/wonjin-choi/yolo-detection-train/runs/detect/train-30epoch/best.pt"
trained_model = YOLO(detection_model)

# OCR (EasyOCR) settings
OCR_LANGS = ["en"]
OCR_GPU = True              # GPU 사용 시 True
_ocr_reader = None          # lazy-init

def get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        _ocr_reader = easyocr.Reader(OCR_LANGS, gpu=OCR_GPU)
    return _ocr_reader

# ---------------------- Utils ----------------------
def order_points(pts: np.ndarray) -> np.ndarray:
    # pts: (4,2)
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)

    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    rect[1] = pts[np.argmin(diff)]   # top-right
    rect[3] = pts[np.argmax(diff)]   # bottom-left
    return rect

def ensure_odd(x: int) -> int:
    return x if x % 2 == 1 else x + 1


def to_grayscale(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def apply_clahe(gray: np.ndarray, clip=CLAHE_CLIP, tile=CLAHE_TILE) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
    return clahe.apply(gray)


def bilateral_denoise(gray: np.ndarray, d=BILATERAL_D, sigma=BILATERAL_SIGMA) -> np.ndarray:
    # 엣지 보존형 노이즈 제거
    return cv2.bilateralFilter(gray, d, sigma, sigma)


def unsharp_mask(gray: np.ndarray, k=UNSHARP_K) -> np.ndarray:
    # 선명도 강화: 가우시안 블러와 가중 합성
    blur = cv2.GaussianBlur(gray, (ensure_odd(3), ensure_odd(3)), 0)
    sharp = cv2.addWeighted(gray, 1 + k, blur, -k, 0)
    return sharp


def binarize(gray: np.ndarray, method=BIN_METHOD) -> np.ndarray:
    if method == "adaptive":
        blk = ensure_odd(ADAPTIVE_BLOCK)
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, blk, ADAPTIVE_C)
    # default: Otsu
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def morph_open(img: np.ndarray, ksize=MORPH_KERNEL) -> np.ndarray:
    if not MORPH_OPEN:
        return img
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, ksize)
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel, iterations=1)


def enhance_readability(warped_bgr: np.ndarray, mode: str = ENHANCE_MODE) -> np.ndarray:
    """
    mode:
      - "auto": grayscale + CLAHE + bilateral + unsharp (enhanced grayscale, no full binarization)
      - "binary": auto에서 이진화/모폴로지까지 적용 (흑백 스캔 스타일)
      - "gray": grayscale + CLAHE + denoise + unsharp만 적용 (그레이 톤 유지)
      - "none": 원본 반환
    반환: 단일 채널(uint8) 또는 3채널 BGR(uint8)
    """
    if mode == "none":
        return warped_bgr

    gray = to_grayscale(warped_bgr)
    gray = apply_clahe(gray)
    gray = bilateral_denoise(gray)
    gray = unsharp_mask(gray)

    if mode == "gray" or mode == "auto":
        return gray

    if mode == "binary":
        # binary or auto -> binarization
        binimg = binarize(gray)
        binimg = morph_open(binimg)
        return binimg

def four_point_warp(image: np.ndarray, pts: np.ndarray, dst_size=None) -> np.ndarray:
    rect = order_points(pts.astype("float32"))
    (tl, tr, br, bl) = rect

    # 원본에서 목표 폭/높이 추정
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)

    maxWidth = int(max(widthA, widthB))
    maxHeight = int(max(heightA, heightB))

    if dst_size is not None:
        maxWidth, maxHeight = dst_size

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped

def polygon_to_quad(poly: np.ndarray, epsilon_ratio: float = 0.02):
    """
    poly: (N,2) float32 array
    1) approxPolyDP로 4점 근사 시도
    2) 실패 시 minAreaRect 박스로 폴백
    """
    peri = cv2.arcLength(poly.astype(np.float32), True)
    approx = cv2.approxPolyDP(poly.astype(np.float32), epsilon_ratio * peri, True)

    if len(approx) == 4:
        return approx.reshape(4, 2).astype(np.float32), "approx"

    # 폴백: minAreaRect
    rect = cv2.minAreaRect(poly.astype(np.float32))
    box = cv2.boxPoints(rect)  # (4,2)
    return box.astype(np.float32), "minAreaRect"

def mask_polygon_from_results(res, j: int):
    """
    Ultralytics Results -> j번째 인스턴스의 다각형 좌표를 픽셀 좌표로 반환
    우선 masks.xy를 사용 (원본 이미지 좌표로 제공)
    """
    if res.masks is None:
        return None
    # masks.xy[j] : (N,2) polygon in image coords
    poly = np.array(res.masks.xy[j], dtype=np.float32)
    if poly.ndim != 2 or poly.shape[1] != 2:
        return None
    return poly

def extract_yolo_boxes(res, target_class_names=None, conf_thres=0.0):
    """
    Ultralytics Results -> list of dicts with xyxy, conf, cls_id, cls_name
    target_class_names: set/list of class names to keep (or None for all)
    """
    if res is None or res.boxes is None or len(res.boxes) == 0:
        return []

    # map id -> name
    names = res.names if hasattr(res, 'names') and res.names else None
    if names is None:
        names = getattr(res, 'model', None)
    if isinstance(names, dict):
        id_to_name = names
    else:
        # fallback: sequential names
        id_to_name = {i: str(i) for i in range(int(res.boxes.cls.max().item()) + 1)}

    out = []
    for i in range(len(res.boxes)):
        conf = float(res.boxes.conf[i].item()) if hasattr(res.boxes, 'conf') else 1.0
        if conf < conf_thres:
            continue
        cls_id = int(res.boxes.cls[i].item())
        cls_name = id_to_name.get(cls_id, str(cls_id))
        if target_class_names and cls_name not in target_class_names:
            continue
        x1, y1, x2, y2 = res.boxes.xyxy[i].cpu().numpy().astype(np.float32)
        out.append({
            "xyxy": [float(x1), float(y1), float(x2), float(y2)],
            "conf": conf,
            "cls_id": cls_id,
            "cls_name": cls_name,
        })
    return out


def run_easyocr_on_crops(image_bgr: np.ndarray, boxes_xyxy):
    """
    Crop each xyxy box from image_bgr and run EasyOCR. Returns list of dicts.
    boxes_xyxy: list of dicts from extract_yolo_boxes (expects key "xyxy").
    """
    reader = get_ocr_reader()
    results = []
    for b in boxes_xyxy:
        x1, y1, x2, y2 = map(int, b["xyxy"])
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(image_bgr.shape[1], x2); y2 = min(image_bgr.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = image_bgr[y1:y2, x1:x2]
        # EasyOCR expects RGB or grayscale; convert to RGB
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if crop.ndim == 3 else crop
        ocr = reader.readtext(crop_rgb, detail=1)  # [(bbox, text, conf), ...]
        ocr_items = []
        for item in ocr:
            # item: (bbox, text, conf)
            try:
                bbox_pts, text, conf = item
            except Exception:
                # Some versions return 4-tuple; normalize
                if len(item) >= 3:
                    bbox_pts, text, conf = item[0], item[1], item[2]
                else:
                    continue
            ocr_items.append({
                "bbox": np.asarray(bbox_pts, dtype=float).tolist(),
                "text": text,
                "conf": float(conf),
            })
        results.append({
            "det_box": b,
            "ocr": ocr_items,
        })
    return results

# ------------------- Main Processing -------------------
def process_image_with_model(model: YOLO, image_path: str, doc_class_name="doc", conf=0.5, a4_mode=False, use_fix_ratio: bool = FIX_RATIO_ENABLE, fix_ratio: tuple = FIX_RATIO):
    """
    a4_mode=True면 결과를 A4 비율(1:√2)로 리샘플해서 깔끔한 문서 형태로 맞춤.
    use_fix_ratio=True면 지정된 fix_ratio (w:h) 비율에 맞춰 long edge를 RATIO_LONG_EDGE로 강제 맞춤.
    orientation은 quad의 가로/세로 길이 비교로 자동 판단.
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"[WARN] Cannot read image: {image_path}")
        return []

    res = model.predict(image_path, conf=conf, verbose=False)[0]

    # 클래스 이름 맵
    names = res.names if hasattr(res, 'names') else model.names
    if isinstance(names, dict):
        id_to_name = names
    else:
        id_to_name = {i: n for i, n in enumerate(names)}

    outputs = []
    draw_quads = []
    draw_img = img.copy()

    if res.masks is None or res.boxes is None or len(res.boxes) == 0:
        print(f"[INFO] No detections in {os.path.basename(image_path)}")
        return outputs

    for j in range(len(res.boxes)):
        cls_id = int(res.boxes.cls[j].item())
        cls_name = id_to_name.get(cls_id, str(cls_id))

        if cls_name != doc_class_name:
            continue

        poly = mask_polygon_from_results(res, j)
        if poly is None or len(poly) < 4:
            # 마스크 폴리곤이 비정상이면, box로 폴백
            box = res.boxes.xyxy[j].cpu().numpy().astype(np.float32)  # [x1,y1,x2,y2]
            x1, y1, x2, y2 = box
            poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)

        quad, how = polygon_to_quad(poly, epsilon_ratio=0.02)
        draw_quads.append(quad.copy())

        # Fixed aspect-ratio (e.g., passport 14:10)
        if use_fix_ratio:
            # estimate current orientation from quad
            w_est = int(max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3])))
            h_est = int(max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1])))
            rw, rh = fix_ratio
            if w_est >= h_est:
                W = RATIO_LONG_EDGE
                H = int(round(W * rh / rw))
            else:
                H = RATIO_LONG_EDGE
                W = int(round(H * rw / rh))
            warped = four_point_warp(img, quad, dst_size=(W, H))
        elif a4_mode:
            # 기존 A4 모드 유지
            w = int(max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3])))
            h = int(max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1])))
            long_edge = 1400
            a4_ratio = np.sqrt(2)
            if h > w:
                H = long_edge
                W = int(H / a4_ratio)
            else:
                W = long_edge
                H = int(W / a4_ratio)
            warped = four_point_warp(img, quad, dst_size=(W, H))
        else:
            warped = four_point_warp(img, quad)

        # 가독성 향상 후처리
        proc = enhance_readability(warped, ENHANCE_MODE)
        outputs.append((warped, proc, how))

    # Draw all quads on the original image and save
    if draw_quads:
        for quad in draw_quads:
            pts = quad.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(draw_img, [pts], isClosed=True, color=(0, 255, 0), thickness=2, lineType=cv2.LINE_AA)
        base = os.path.splitext(os.path.basename(image_path))[0]
        detected_path = os.path.join(output_dir, f"{base}_detected.png")
        cv2.imwrite(detected_path, draw_img)
        print(f"[OK] Saved: {detected_path}")

    # 저장
    base = os.path.splitext(os.path.basename(image_path))[0]
    saved_paths = []
    for idx, (color_img, proc_img, how) in enumerate(outputs):
        # 색상 결과 저장
        save_color = os.path.join(output_dir, f"{base}_doc{idx+1}_{how}_color.png")
        cv2.imwrite(save_color, color_img)
        saved_paths.append(save_color)
        print(f"[OK] Saved: {save_color}")

        # 가독성 향상 결과 저장
        if proc_img.ndim == 2:
            save_proc = os.path.join(output_dir, f"{base}_doc{idx+1}_{how}_proc.png")
            cv2.imwrite(save_proc, proc_img)
        else:
            save_proc = os.path.join(output_dir, f"{base}_doc{idx+1}_{how}_proc.png")
            cv2.imwrite(save_proc, proc_img)
        saved_paths.append(save_proc)
        print(f"[OK] Saved: {save_proc}")

        # 레이아웃 디텍션 + OCR (디텍션된 영역만 OCR)
        # YOLO는 3채널 입력을 기대하므로, 단일 채널이면 BGR로 변환
        if proc_img.ndim == 2:
            det_input_bgr = cv2.cvtColor(proc_img, cv2.COLOR_GRAY2BGR)
        else:
            det_input_bgr = proc_img

        det_res = trained_model.predict(source=det_input_bgr, save=True, project='outputs', name='deskewed', exist_ok=True,
                                        conf=0.6, verbose=False)[0]

        # YOLO annotated visualization (디텍션 결과 이미지도 저장)
        try:
            det_vis = det_res.plot()  # BGR numpy image with boxes/labels
            det_vis_path = os.path.join(output_dir, f"{base}_doc{idx+1}_{how}_detvis.jpg")
            cv2.imwrite(det_vis_path, det_vis)
            print(f"[OK] Saved detection vis: {det_vis_path}")
            saved_paths.append(det_vis_path)
        except Exception as e:
            print(f"[WARN] Failed to save detection visualization: {e}")

        # 필요한 클래스만 읽고 싶다면 여기서 필터링
        # 예: target_classes = {"name", "date", "id_number"}
        target_classes = {"doc_id", "first_name", "last_name", "date_of_birth","gender","issue_date", "expiry_date", "country_code"}
        boxes = extract_yolo_boxes(det_res, target_class_names=target_classes, conf_thres=0.6)

        # EasyOCR 실행 (디텍션된 박스 기준으로만 OCR)
        # EasyOCR은 RGB/그레이스케일 선호, 이 단계의 proc_img는 그레이 또는 이진일 수 있음
        # proc_img가 단일 채널이면 BGR로 변환하여 통일
        if proc_img.ndim == 2:
            proc_for_ocr = cv2.cvtColor(proc_img, cv2.COLOR_GRAY2BGR)
        else:
            proc_for_ocr = proc_img.copy()

        ocr_results = run_easyocr_on_crops(proc_for_ocr, boxes)

        # 결과 저장(JSON)
        ocr_out = {
            "image": os.path.basename(save_proc),
            "detector": {
                "model": os.path.basename(detection_model),
                "conf_threshold": 0.6,
            },
            "ocr": {
                "langs": OCR_LANGS,
                "gpu": OCR_GPU,
            },
            "items": ocr_results,
        }
        json_path = os.path.join(output_dir, f"{base}_doc{idx+1}_{how}_ocr.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(ocr_out, f, ensure_ascii=False, indent=2)
        print(f"[OK] Saved OCR JSON: {json_path}")

    if draw_quads:
        saved_paths.append(detected_path)

    return saved_paths

# ------------------- Runner -------------------
def main():
    # 테스트 이미지 수집
    image_files = []
    if os.path.exists(test_image_dir):
        image_files = [os.path.join(test_image_dir, f)
                       for f in os.listdir(test_image_dir)
                       if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        image_files = sorted(image_files)[:20]

    if not image_files:
        print(f"No images found in {test_image_dir}. Please add some test images.")
        return

    print("Running prediction with your trained model...")
    model = YOLO(trained_model_path)

    for p in image_files:
        process_image_with_model(model, p, doc_class_name="doc", conf=0.5, a4_mode=False)


if __name__ == "__main__":
    main()