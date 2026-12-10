import os
import cv2
import numpy as np


def compute_sgbm_depth(
    img_left_gray: np.ndarray,
    img_right_gray: np.ndarray,
    focal_length_px: float,
    baseline_m: float,
    num_disparities: int = 128,  # Musi być wielokrotnością 16 (np. 64, 128, 160, 192)
    block_size: int = 5,         # Nieparzysta liczba z zakresu 3–11
    min_depth_m: float = 0.4,
    max_depth_m: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Oblicza mapę paralaksy (dysparycji) metodą StereoSGBM oraz przelicza ją na mapę głębi w metrach.
    """
    # Konfiguracja detektora StereoSGBM (OpenCV)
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

    # OpenCV zwraca dysparycję jako int16 przemnożoną przez 16 -> dzielimy przez 16.0
    disparity = stereo.compute(img_left_gray, img_right_gray).astype(np.float32) / 16.0

    # Przeliczenie paralaksy na głębię: d = (f * B) / p (slajd 11)
    depth_map = np.zeros_like(disparity, dtype=np.float32)
    valid_disp = disparity > 0.0
    depth_map[valid_disp] = (focal_length_px * baseline_m) / disparity[valid_disp]

    # Odfiltrowanie szumu spoza sensownego zakresu odległości
    invalid_depth = (depth_map < min_depth_m) | (depth_map > max_depth_m)
    depth_map[invalid_depth] = 0.0

    return disparity, depth_map


############################### PARAMETRY WEJŚCIOWE ###############################
path_left = r"C:/mapy_glebi/NDE-main/01_dataset/01_images/2026_04_07-14_24_22/left_1775564666_944626366.png"
path_right = r"C:/mapy_glebi/NDE-main/01_dataset/01_images/2026_04_07-14_24_22/right_1775564666_944626366.png"

roi_rows = (34, 918)
roi_cols = (88, 1270)

output_dir = r"C:/mapy_glebi/NDE-main"

# Parametry kamery stereo z pliku YAML (uzupełnij dokładnymi wartościami z zestawu danych!)
FOCAL_LENGTH_PX = 700.0  # <-- PODMIEŃ na 'fx' z pliku YAML
BASELINE_M = 0.12        # <-- PODMIEŃ na bazę B [m] z pliku YAML (np. 0.12 lub |Tx| / fx)

################################### PRZETWARZANIE ##################################
img_left = cv2.imread(path_left, cv2.IMREAD_GRAYSCALE)
img_right = cv2.imread(path_right, cv2.IMREAD_GRAYSCALE)

if img_left is None or img_right is None:
    raise FileNotFoundError("Nie można wczytać pary obrazów left/right. Sprawdź nazwy plików.")

# Wycięcie wspólnego ROI (tak jak w modelu UniDepth)
left_roi = img_left[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1]]
right_roi = img_right[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1]]

print("Obliczanie mapy paralaksy i głębi metodą StereoSGBM...")
disparity_roi, depth_roi = compute_sgbm_depth(
    img_left_gray=left_roi,
    img_right_gray=right_roi,
    focal_length_px=FOCAL_LENGTH_PX,
    baseline_m=BASELINE_M,
    num_disparities=128,
    block_size=5,
)

# Osadzenie wyniku w pełnej rozdzielczości obrazu (poza ROI = 0.0)
depth_map_sgbm = np.zeros(img_left.shape, dtype=np.float32)
depth_map_sgbm[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1]] = depth_roi

# Zapis mapy głębi SGBM do formatu .tif (do wykorzystania w korekcji liniowej MDE)
os.makedirs(output_dir, exist_ok=True)
path_tif = os.path.join(output_dir, "depth_map_sgbm.tif")
cv2.imwrite(path_tif, depth_map_sgbm)

valid_ratio = np.mean(depth_roi > 0) * 100.0
print(f"Zapisano: {path_tif}")
print(f"Pokrycie poprawnych pikseli w ROI: {valid_ratio:.1f}%")