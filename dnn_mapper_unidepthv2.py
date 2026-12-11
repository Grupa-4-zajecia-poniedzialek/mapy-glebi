import os
import glob
from typing import Tuple, Dict

import cv2
import numpy as np
import onnxruntime as ort

# ==========================================
# 1. KONFIGURACJA ŚCIEŻEK I PARAMETRÓW
# ==========================================
MODEL_DEPTH_PATH = r"C:\semestr7\przetwarzanie_i_analiza_danych\Kolecki\02_neural_models\uni_depth\unidepthv2.onnx"
INPUT_IMAGES_DIR = r"c:\semestr7\przetwarzanie_i_analiza_danych\Kolecki\01_dataset\01_images\2026_04_07-14_05_46"
OUTPUT_DEPTH_DIR = r"C:\semestr7\przetwarzanie_i_analiza_danych\Kolecki\output\unidepth"

# Opcjonalne przycięcie czarnych ramek (None = pełny obraz)
ROI_ROWS = None
ROI_COLS = None

# Parametry kamery z pliku YAML (używane TYLKO jeśli ten eksport ONNX wymaga wejścia 'intrinsics')
# Możesz tu wpisać wartości fx, fy, cx, cy ze swojego pliku YAML z Teamsa:
FX = 561.36641
FY = 561.54266
CX = None  # None = automatycznie W / 2
CY = None  # None = automatycznie H / 2


def get_target_hw(onnx_session: ort.InferenceSession, orig_h: int, orig_w: int) -> Tuple[int, int]:
    """Odczytuje rozmiar wejściowy z modelu ONNX lub dopasowuje wymiary do wielokrotności 14."""
    input_shape = onnx_session.get_inputs()[0].shape  # zazwyczaj [1, 3, H, W]
    target_h = input_shape[2] if isinstance(input_shape[2], int) else None
    target_w = input_shape[3] if isinstance(input_shape[3], int) else None

    if target_h is not None and target_w is not None:
        return target_h, target_w

    # Jeśli model ma dynamiczny rozmiar wejścia, przeskaluj dłuższy bok do ~616 px
    # i zaokrąglij oba boki do wielokrotności 14 (wymagane przez backbone ViT w UniDepth)
    scale = 616.0 / max(orig_h, orig_w)
    new_h = max(14, int(round((orig_h * scale) / 14.0)) * 14)
    new_w = max(14, int(round((orig_w * scale) / 14.0)) * 14)
    return new_h, new_w


def prepare_unidepth_input(
    rgb_image: np.ndarray,
    onnx_session: ort.InferenceSession,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> Dict[str, np.ndarray]:
    orig_h, orig_w = rgb_image.shape[:2]
    target_h, target_w = get_target_hw(onnx_session, orig_h, orig_w)

    # 1. Skalowanie obrazu do rozmiaru wejściowego sieci
    rgb_resized = cv2.resize(rgb_image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    # 2. Normalizacja ImageNet (skala 0..1 -> odjęcie mean -> podział przez std)
    img_float = rgb_resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_norm = (img_float - mean) / std

    # 3. Transpozycja HWC -> NCHW (1, 3, H, W)
    rgbs_tensor = np.ascontiguousarray(np.transpose(img_norm, (2, 0, 1))[None], dtype=np.float32)

    onnx_input = {"rgbs": rgbs_tensor}

    # 4. Sprawdzenie, czy model wymaga drugiego wejścia (np. macierzy kamery 'intrinsics' / 'K')
    input_names = [inp.name for inp in onnx_session.get_inputs()]
    if len(input_names) > 1:
        sx = target_w / float(orig_w)
        sy = target_h / float(orig_h)
        k_matrix = np.array(
            [
                [fx * sx, 0.0, cx * sx],
                [0.0, fy * sy, cy * sy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )[None]  # kształt (1, 3, 3)

        for name in input_names:
            if name != "rgbs":
                onnx_input[name] = k_matrix

    return onnx_input


def main():
    if not os.path.isfile(MODEL_DEPTH_PATH):
        raise FileNotFoundError(f"Nie znaleziono pliku modelu: {MODEL_DEPTH_PATH}")
    if not os.path.exists(INPUT_IMAGES_DIR):
        raise FileNotFoundError(f"Nie znaleziono folderu ze zdjęciami: {INPUT_IMAGES_DIR}")

    os.makedirs(OUTPUT_DEPTH_DIR, exist_ok=True)

    onnx_session = ort.InferenceSession(MODEL_DEPTH_PATH, providers=["CPUExecutionProvider"])
    print(f"Aktywny provider ONNX: {onnx_session.get_providers()[0]}")
    print("Wejścia modelu:", [(i.name, i.shape, i.type) for i in onnx_session.get_inputs()])
    print("Wyjścia modelu:", [(o.name, o.shape, o.type) for o in onnx_session.get_outputs()])

    image_extensions = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff")
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(INPUT_IMAGES_DIR, ext)))
    image_paths = sorted(set(image_paths))

    if not image_paths:
        print("Brak zdjęć w podanym folderze!")
        return

    print(f"Znaleziono {len(image_paths)} zdjęć do przetworzenia.")

    for idx, img_path in enumerate(image_paths, start=1):
        image_bgr = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if image_bgr is None:
            print(f"[POMINIĘTO] Nie udało się wczytać: {img_path}")
            continue

        if image_bgr.ndim == 2:
            image_rgb = np.stack((image_bgr, image_bgr, image_bgr), axis=-1)
        else:
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        h_img, w_img = image_rgb.shape[:2]
        if idx == 1:
            print(f"Rozdzielczość pierwszego zdjęcia: {w_img}x{h_img} px")

        if ROI_ROWS is not None and ROI_COLS is not None:
            r0, r1 = max(0, ROI_ROWS[0]), min(h_img, ROI_ROWS[1])
            c0, c1 = max(0, ROI_COLS[0]), min(w_img, ROI_COLS[1])
        else:
            r0, r1 = 0, h_img
            c0, c1 = 0, w_img

        image_roi = image_rgb[r0:r1, c0:c1, :]

        cx_val = CX if CX is not None else (image_roi.shape[1] / 2.0)
        cy_val = CY if CY is not None else (image_roi.shape[0] / 2.0)

        # Inferencja UniDepth V2
        onnx_input = prepare_unidepth_input(image_roi, onnx_session, FX, FY, cx_val, cy_val)
        onnx_outputs = onnx_session.run(None, onnx_input)

        # Wybór wyjścia z mapą głębi (jeśli model zwraca więcej tensorów, np. depth + confidence/points)
        output_names = [o.name.lower() for o in onnx_session.get_outputs()]
        depth_idx = 0
        for i, name in enumerate(output_names):
            if "depth" in name:
                depth_idx = i
                break

        depth_map_result = np.squeeze(onnx_outputs[depth_idx])
        # Jeśli tensor ma kształt (3, H, W) (np. chmura punktów XYZ zamiast samej głębi), bierzemy składową Z
        if depth_map_result.ndim == 3 and depth_map_result.shape[0] == 3:
            depth_map_result = depth_map_result[2]

        # Przeskalowanie z powrotem do rozmiaru wycinka ROI
        depth_map_result = cv2.resize(
            depth_map_result,
            (image_roi.shape[1], image_roi.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

        depth_map = np.zeros((h_img, w_img), dtype=np.float32)
        depth_map[r0:r1, c0:c1] = depth_map_result.astype(np.float32)

        base_name = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(OUTPUT_DEPTH_DIR, f"{base_name}_depth.tif")
        cv2.imwrite(out_path, depth_map)

        print(f"[{idx}/{len(image_paths)}] Zapisano: {out_path}")

    print("Zakończono generowanie map głębi UniDepth!")


if __name__ == "__main__":
    main()