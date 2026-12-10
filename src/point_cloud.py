import os
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def depth_to_point_cloud(
    depth_map: np.ndarray,
    rgb_image: np.ndarray,
    focal_length: float,
    cx: float = None,
    cy: float = None,
    min_depth: float = 0.2,
    max_depth: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Przelicza mapę głębi na chmurę punktów w układzie kamery zgodnie ze slajdem 10.
    """
    H, W = depth_map.shape

    # Środek zdjęcia (zgodnie ze slajdem 10: W/2 - 0.5, H/2 - 0.5, jeśli brak cx, cy z YAML)
    if cx is None:
        cx = W / 2.0 - 0.5
    if cy is None:
        cy = H / 2.0 - 0.5

    # Siatka współrzędnych pikselowych (c - kolumny, r - wiersze)
    cols, rows = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))

    # Maska poprawnych wartości głębi (pomijamy tło poza ROI = 0 oraz wartości skrajne)
    valid = np.isfinite(depth_map) & (depth_map >= min_depth) & (depth_map <= max_depth)

    d = depth_map[valid]
    x = cols[valid] - cx
    y = rows[valid] - cy

    # Wzory ze slajdu 10: X = (x/f)*d, Y = (y/f)*d, Z = d
    X = (x / focal_length) * d
    Y = (y / focal_length) * d
    Z = d

    points_cam = np.stack((X, Y, Z), axis=-1)
    colors = rgb_image[valid]

    return points_cam, colors


def transform_to_world(points_cam: np.ndarray, T_w_c: np.ndarray) -> np.ndarray:
    """
    Transformuje punkty z układu kamery (C) do układu zewnętrznego (W):
    X_w = R * X_c + t (slajd 13-14).
    """
    R = T_w_c[:3, :3]
    t = T_w_c[:3, 3]
    return (points_cam @ R.T) + t


def pose_quat_to_matrix(tx: float, ty: float, tz: float, qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """
    Buduje macierz transformacji 4x4 SE(3) z translacji i kwaternionu [qx, qy, qz, qw] (slajd 15).
    """
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    T[:3, 3] = [tx, ty, tz]
    return T


def save_ply(filename: str, points: np.ndarray, colors: np.ndarray) -> None:
    """
    Zapisuje chmurę punktów (N, 3) z kolorami RGB (N, 3) do formatu PLY (dla CloudCompare).
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    num_points = points.shape[0]
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {num_points}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    data = np.hstack([points, colors])
    with open(filename, "w") as f:
        f.write(header)
        np.savetxt(f, data, fmt="%.5f %.5f %.5f %d %d %d")


############################### PARAMETRY WEJŚCIOWE ###############################
path_depth_map = r"C:/mapy_glebi/NDE-main/depth_map.tif"
path_image = r"C:/mapy_glebi/NDE-main/01_dataset/01_images/2026_04_07-14_24_22/left_1775564666_944626366.png"
path_output_ply = r"C:/mapy_glebi/NDE-main/point_cloud.ply"

# Parametry kamery z pliku YAML (odległość obrazowa f w pikselach)
# Uzupełnij wartością 'fx' (lub 'f') z pliku kalibracyjnego YAML!
FOCAL_LENGTH_PX = 700.0  # <-- PODMIEŃ na dokładną wartość f z pliku YAML

################################### PRZETWARZANIE ##################################
depth_map = cv2.imread(path_depth_map, cv2.IMREAD_UNCHANGED)
image_bgr = cv2.imread(path_image)

if depth_map is None or image_bgr is None:
    raise FileNotFoundError("Sprawdź ścieżki do mapy głębi lub obrazu RGB.")

image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# 1. Obliczenie chmury punktów w układzie kamery (Kamień milowy A1)
points_cam, colors = depth_to_point_cloud(
    depth_map=depth_map,
    rgb_image=image_rgb,
    focal_length=FOCAL_LENGTH_PX,
    min_depth=0.4,
    max_depth=7.0,
)

# 2. (Opcjonalnie) Transformacja do układu World (Kamień milowy A2)
# Gdy wczytasz pozę kamery z pliku ground truth poses (tx, ty, tz, qx, qy, qz, qw):
# T_w_c = pose_quat_to_matrix(tx, ty, tz, qx, qy, qz, qw)
# points_world = transform_to_world(points_cam, T_w_c)

# 3. Zapis do pliku .ply (np. do weryfikacji w CloudCompare)
save_ply(path_output_ply, points_cam, colors)
print(f"Zapisano chmurę punktów ({len(points_cam)} pkt) do: {path_output_ply}")