import os
import glob
import cv2
import numpy as np
import onnxruntime as ort
from sklearn.linear_model import RANSACRegressor, LinearRegression


def preprocess_da(img_rgb: np.ndarray, input_h: int = 518, input_w: int = 518) -> np.ndarray:
    resized = cv2.resize(img_rgb, (input_w, input_h), interpolation=cv2.INTER_CUBIC)
    x = resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (x - mean) / std
    x = np.transpose(x, (2, 0, 1))
    return np.expand_dims(x, axis=0).astype(np.float32)


def linear_scale_correction(depth_mde: np.ndarray, depth_ref_sgbm: np.ndarray, min_depth: float = 0.4, max_depth: float = 8.0) -> np.ndarray:
    valid_both = (
        np.isfinite(depth_mde) & np.isfinite(depth_ref_sgbm)
        & (depth_mde > 0.0)
        & (depth_ref_sgbm >= min_depth) & (depth_ref_sgbm <= max_depth)
    )
    x_mde = depth_mde[valid_both].reshape(-1, 1)
    y_ref = depth_ref_sgbm[valid_both]

    if len(y_ref) < 50:
        return np.zeros_like(depth_mde, dtype=np.float32)

    model = RANSACRegressor(estimator=LinearRegression(), residual_threshold=0.15, random_state=42)
    model.fit(x_mde, y_ref)
    slope = float(model.estimator_.coef_[0])
    intercept = float(model.estimator_.intercept_)

    depth_corrected = np.zeros_like(depth_mde, dtype=np.float32)
    valid_mde = np.isfinite(depth_mde) & (depth_mde > 0.0)
    depth_corrected[valid_mde] = slope * depth_mde[valid_mde] + intercept
    depth_corrected[depth_corrected < 0.0] = 0.0
    return depth_corrected


############################### PARAMETRY WEJŚCIOWE ###############################
SEQ_NAME = "2026_04_07-14_05_46"  # <-- upewnij się, że to ta sama sekwencja co w 1A i 1B
base_dir = r"C:\Studia\7.PiACDPiBMSI\p5\pythonProject\20261121_ADP_depth_map_dataset"

dir_images = os.path.join(base_dir, "01_dataset", "01_images", SEQ_NAME)
dir_sgbm = r"C:\Studia\7.PiACDPiBMSI\p5\pythonProject\results\sgbm"
dir_output = r"C:\Studia\7.PiACDPiBMSI\p5\pythonProject\results\da_corrected"

# Rekomendowany model indoor ze slajdu 27 (jeśli wolisz szybszy, zmień 'vitl' na 'vits')
path_model = os.path.join(base_dir, "02_neural_models", "depth_anything", "depth_anything_v2_vitl_indoor_dynamic.onnx")

roi_rows = (34, 918)
roi_cols = (88, 1270)

################################### PRZETWARZANIE ##################################
os.makedirs(dir_output, exist_ok=True)
image_files = sorted(glob.glob(os.path.join(dir_images, "left_*.png")))
print(f"Znaleziono {len(image_files)} zdjęć do przetworzenia przez Depth Anything v2.")

providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
sess = ort.InferenceSession(path_model, providers=providers)
input_name = sess.get_inputs()[0].name

for idx, img_path in enumerate(image_files, start=1):
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    out_tif_path = os.path.join(dir_output, f"{base_name}.tif")
    sgbm_path = os.path.join(dir_sgbm, f"{base_name}.tif")

    if os.path.exists(out_tif_path) or not os.path.exists(sgbm_path):
        continue

    image_bgr = cv2.imread(img_path)
    depth_sgbm = cv2.imread(sgbm_path, cv2.IMREAD_UNCHANGED)
    if image_bgr is None or depth_sgbm is None:
        continue

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    roi_rgb = image_rgb[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1], :]
    roi_h, roi_w = roi_rgb.shape[:2]

    onnx_input = preprocess_da(roi_rgb)
    raw_pred = sess.run(None, {input_name: onnx_input})[0]
    if raw_pred.ndim == 4:
        raw_pred = raw_pred[0]
    if raw_pred.ndim == 3:
        raw_pred = raw_pred[0]

    depth_roi = cv2.resize(raw_pred.astype(np.float32), (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
    depth_raw = np.zeros(image_rgb.shape[:2], dtype=np.float32)
    depth_raw[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1]] = depth_roi

    # Korekcja skali do metrów względem SGBM
    depth_corrected = linear_scale_correction(depth_raw, depth_sgbm)
    cv2.imwrite(out_tif_path, depth_corrected)

    if idx % 10 == 0 or idx == len(image_files):
        print(f"Depth Anything v2: {idx}/{len(image_files)} -> {base_name}.tif")

print("Zakończono generowanie i skalowanie map Depth Anything v2.")