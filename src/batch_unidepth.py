import os
import glob
import cv2
import numpy as np
import onnxruntime as ort


def preprocess_unidepth(img_rgb: np.ndarray, input_h: int = 462, input_w: int = 616) -> np.ndarray:
    resized = cv2.resize(img_rgb, (input_w, input_h), interpolation=cv2.INTER_CUBIC)
    x = resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (x - mean) / std
    x = np.transpose(x, (2, 0, 1))
    return np.expand_dims(x, axis=0).astype(np.float32)


############################### PARAMETRY WEJŚCIOWE ###############################
SEQ_NAME = "2026_04_07-14_24_22"
base_dir = r"C:/mapy_glebi/NDE-main"

dir_images = os.path.join(base_dir, "01_dataset", "01_images", SEQ_NAME)
dir_output = os.path.join(base_dir, "output_depth_maps", SEQ_NAME)
path_model = os.path.join(base_dir, "02_neural_models", "uni_depth", "unidepthv2.onnx")

roi_rows = (34, 918)
roi_cols = (88, 1270)

################################### PRZETWARZANIE ##################################
os.makedirs(dir_output, exist_ok=True)
image_files = sorted(glob.glob(os.path.join(dir_images, "left_*.png")))
print(f"Znaleziono {len(image_files)} zdjęć do przetworzenia.")

# Sesję ONNX tworzymy TYLKO RAZ przed pętlą (zgodnie ze wskazówką w kodzie)
onnx_session = ort.InferenceSession(path_model, providers=["CPUExecutionProvider"])
input_name = onnx_session.get_inputs()[0].name

for idx, img_path in enumerate(image_files, start=1):
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    out_tif_path = os.path.join(dir_output, f"{base_name}.tif")

    # Pomijamy, jeśli plik już istnieje
    if os.path.exists(out_tif_path):
        continue

    image_bgr = cv2.imread(img_path)
    if image_bgr is None:
        continue

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    roi_rgb = image_rgb[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1], :]
    roi_h, roi_w = roi_rgb.shape[:2]

    onnx_input = preprocess_unidepth(roi_rgb)
    onnx_output = onnx_session.run(None, {input_name: onnx_input})
    depth_roi = onnx_output[0][0, 2, :, :]

    depth_roi_resized = cv2.resize(depth_roi, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
    depth_map = np.zeros(image_rgb.shape[:2], dtype=np.float32)
    depth_map[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1]] = depth_roi_resized

    cv2.imwrite(out_tif_path, depth_map)
    if idx % 10 == 0 or idx == len(image_files):
        print(f"Przetworzono {idx}/{len(image_files)}: {base_name}.tif")

print("Zakończono generowanie map głębi.")