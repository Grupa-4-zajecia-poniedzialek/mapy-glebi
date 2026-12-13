import os
import glob
import cv2
import numpy as np


def compute_sgbm_depth(
    img_left_gray: np.ndarray,
    img_right_gray: np.ndarray,
    focal_length_px: float,
    baseline_m: float,
    num_disparities: int = 128,
    block_size: int = 5,
    min_depth_m: float = 0.4,
    max_depth_m: float = 10.0,
) -> np.ndarray:
    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * 1 * (block_size ** 2),
        P2=32 * 1 * (block_size ** 2),
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disparity = stereo.compute(img_left_gray, img_right_gray).astype(np.float32) / 16.0
    depth_map = np.zeros_like(disparity, dtype=np.float32)
    valid_disp = disparity > 0.0
    depth_map[valid_disp] = (focal_length_px * baseline_m) / disparity[valid_disp]

    invalid_depth = (depth_map < min_depth_m) | (depth_map > max_depth_m)
    depth_map[invalid_depth] = 0.0
    return depth_map


############################### PARAMETRY WEJŚCIOWE ###############################
SEQ_NAME = "2026_04_07-14_05_46"
base_dir = r"C:\Studia\7.PiACDPiBMSI\p5\pythonProject\20261121_ADP_depth_map_dataset"

dir_images = os.path.join(base_dir, "01_dataset", "01_images", SEQ_NAME)
dir_output = r"C:\Studia\7.PiACDPiBMSI\p5\pythonProject\results\sgbm"

roi_rows = (34, 918)
roi_cols = (88, 1270)

# Dokładne parametry z pliku 03_camera_data_for_stereorectified_images.yaml
FOCAL_LENGTH_PX = 556.254285
BASELINE_M = 0.3040628

################################### PRZETWARZANIE ##################################
os.makedirs(dir_output, exist_ok=True)
left_files = sorted(glob.glob(os.path.join(dir_images, "left_*.png")))
print(f"Znaleziono {len(left_files)} par stereo do przetworzenia metodą SGBM.")

for idx, path_left in enumerate(left_files, start=1):
    base_name = os.path.splitext(os.path.basename(path_left))[0]  # np. left_1775563548_891492685
    right_name = base_name.replace("left_", "right_", 1) + ".png"
    path_right = os.path.join(dir_images, right_name)
    out_tif_path = os.path.join(dir_output, f"{base_name}.tif")

    if os.path.exists(out_tif_path) or not os.path.exists(path_right):
        continue

    img_left = cv2.imread(path_left, cv2.IMREAD_GRAYSCALE)
    img_right = cv2.imread(path_right, cv2.IMREAD_GRAYSCALE)
    if img_left is None or img_right is None:
        continue

    left_roi = img_left[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1]]
    right_roi = img_right[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1]]

    depth_roi = compute_sgbm_depth(left_roi, right_roi, FOCAL_LENGTH_PX, BASELINE_M)

    depth_map_sgbm = np.zeros(img_left.shape, dtype=np.float32)
    depth_map_sgbm[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1]] = depth_roi
    cv2.imwrite(out_tif_path, depth_map_sgbm)

    if idx % 10 == 0 or idx == len(left_files):
        print(f"SGBM: {idx}/{len(left_files)} -> {base_name}.tif")

print("Zakończono SGBM dla całej sekwencji.")