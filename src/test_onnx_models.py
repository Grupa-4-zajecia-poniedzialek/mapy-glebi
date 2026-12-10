import os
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


############################### INPUT PARAMETERS ###############################
path_file_image = r"C:/mapy_glebi/NDE-main/01_dataset/01_images/2026_04_07-14_24_22/left_1775564666_944626366.png"
roi_rows = (34, 918)
roi_cols = (88, 1270)
path_depth_prediction_model = r"C:/mapy_glebi/NDE-main/02_neural_models/uni_depth/unidepthv2.onnx"
path_file_output = r"C:/mapy_glebi/NDE-main/depth_map.tif"

################################### PROCESSING ##################################
print("loading image...")
image_bgr = cv2.imread(path_file_image)
if image_bgr is None:
    raise FileNotFoundError(f"Nie można wczytać obrazu: {path_file_image}")

print(f"loaded image of size: {image_bgr.shape}")

print("preparing onnx input...")
if image_bgr.ndim == 2:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
else:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

image_input_depth_detection = image_rgb[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1], :]
roi_h, roi_w = image_input_depth_detection.shape[:2]

print("running depth prediction...")
onnx_session = ort.InferenceSession(path_depth_prediction_model, providers=["CPUExecutionProvider"])
onnx_input = preprocess_unidepth(image_input_depth_detection)
input_name = onnx_session.get_inputs()[0].name
onnx_output = onnx_session.run(None, {input_name: onnx_input})

depth_map_result = onnx_output[0][0, 2, :, :]
print(f"shape of the output depth map: {depth_map_result.shape}")

print("preparing the output...")
depth_map_result = cv2.resize(depth_map_result, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
depth_map = np.zeros(image_rgb.shape[:2], dtype=np.float32)
depth_map[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1]] = depth_map_result

# Upewnij się, że katalog docelowy istnieje i zapisz 32-bitowy TIFF w metrach
os.makedirs(os.path.dirname(path_file_output), exist_ok=True)
cv2.imwrite(path_file_output, depth_map)
print(f"Saved depth map to: {path_file_output}")