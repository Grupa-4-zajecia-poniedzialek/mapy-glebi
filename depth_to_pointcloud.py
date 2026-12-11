import cv2
import numpy as np
import open3d as o3d

# ==========================================
# 1. KONFIGURACJA (ZMIEŃ ŚCIEŻKI I OGNISKOWĄ Z PLIKU YAML)
# ==========================================
DEPTH_MAP_PATH = r"C:\semestr7\przetwarzanie_i_analiza_danych\Kolecki\output\unidepth\left_1775563548_891492685_depth.tif"
IMAGE_PATH = r"C:\semestr7\przetwarzanie_i_analiza_danych\Kolecki\01_dataset\01_images\2026_04_07-14_05_46\left_1775563548_891492685.png"
OUTPUT_PLY_PATH = r"C:\semestr7\przetwarzanie_i_analiza_danych\Kolecki\output\unidepth\left_1775563548_891492685.ply"

# Ogniskowe kamery (odczytaj fx i fy z pliku 03_camera_data_for_stereorectified_images.yaml)
FX = 561.36641
FY = 561.54266
MAX_DEPTH = 7.0  # odrzucenie zbyt dalekich błędnych punktów [m]


def depth_to_pointcloud(depth_map: np.ndarray, image: np.ndarray, fx: float, fy: float, max_depth: float):
    H, W = depth_map.shape[:2]

    # Siatka współrzędnych wiersz (r) i kolumna (c)
    c, r = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))

    # Wzory ze slajdu 11: przejście do układu środka zdjęcia
    x = c - (W / 2.0) + 0.5
    y = r - (H / 2.0) + 0.5

    # Maska poprawnych pikseli głębi
    valid = np.isfinite(depth_map) & (depth_map > 0.1) & (depth_map <= max_depth)

    d = depth_map[valid]
    X = (x[valid] / fx) * d
    Y = (y[valid] / fy) * d
    Z = d

    points = np.stack((X, Y, Z), axis=-1)

    # Pobranie kolorów (RGB w zakresie 0.0 - 1.0)
    if image.ndim == 2:
        gray = image[valid].astype(np.float32) / 255.0
        colors = np.stack((gray, gray, gray), axis=-1)
    else:
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        colors = img_rgb[valid].astype(np.float32) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def main():
    depth_map = cv2.imread(DEPTH_MAP_PATH, cv2.IMREAD_UNCHANGED)
    image = cv2.imread(IMAGE_PATH, cv2.IMREAD_UNCHANGED)

    if depth_map is None or image is None:
        raise FileNotFoundError("Nie udało się wczytać mapy głębi lub zdjęcia!")

    pcd = depth_to_pointcloud(depth_map, image, FX, FY, MAX_DEPTH)
    o3d.io.write_point_cloud(OUTPUT_PLY_PATH, pcd)
    print(f"Zapisano chmurę zawierającą {len(pcd.points)} punktów do: {OUTPUT_PLY_PATH}")

    # Opcjonalny podgląd bezpośrednio w Pythonie (możesz też przeciągnąć plik .ply do CloudCompare)
    o3d.visualization.draw_geometries([pcd])


if __name__ == "__main__":
    main()