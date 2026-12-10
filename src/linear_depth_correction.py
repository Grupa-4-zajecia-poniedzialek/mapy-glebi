import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import RANSACRegressor, LinearRegression


def linear_scale_correction(
    depth_mde: np.ndarray,
    depth_ref_sgbm: np.ndarray,
    min_depth: float = 0.4,
    max_depth: float = 8.0,
    use_ransac: bool = True,
) -> tuple[np.ndarray, float, float, dict]:
    """
    Dopasowuje model regresji liniowej: depth_ref = slope * depth_mde + intercept
    i koryguje gęstą mapę głębi z modelu MDE (slajd 18).
    """
    # 1. Wspólne piksele poprawne w obu mapach (MDE oraz semi-sparse SGBM)
    valid_both = (
        np.isfinite(depth_mde)
        & np.isfinite(depth_ref_sgbm)
        & (depth_mde >= min_depth)
        & (depth_mde <= max_depth)
        & (depth_ref_sgbm >= min_depth)
        & (depth_ref_sgbm <= max_depth)
    )

    x_mde = depth_mde[valid_both].reshape(-1, 1)
    y_ref = depth_ref_sgbm[valid_both]

    if len(y_ref) < 50:
        raise ValueError(f"Za mało wspólnych punktów do regresji ({len(y_ref)}). Sprawdź parametry SGBM.")

    # 2. Wpasowanie modelu regresji liniowej (RANSAC odrzuca szum z SGBM)
    if use_ransac:
        model = RANSACRegressor(
            estimator=LinearRegression(),
            residual_threshold=0.15,  # Maksymalny błąd 15 cm dla inlierów
            random_state=42,
        )
        model.fit(x_mde, y_ref)
        slope = float(model.estimator_.coef_[0])
        intercept = float(model.estimator_.intercept_)
        inlier_mask = model.inlier_mask_
    else:
        model = LinearRegression()
        model.fit(x_mde, y_ref)
        slope = float(model.coef_[0])
        intercept = float(model.intercept_)
        inlier_mask = np.ones(len(y_ref), dtype=bool)

    # 3. Zastosowanie korekcji liniowej do wszystkich pikseli MDE (poza tłem 0.0)
    depth_corrected = np.zeros_like(depth_mde, dtype=np.float32)
    valid_mde_only = np.isfinite(depth_mde) & (depth_mde > 0.0)
    depth_corrected[valid_mde_only] = slope * depth_mde[valid_mde_only] + intercept

    # Zabezpieczenie przed ujemnymi wartościami po korekcji
    depth_corrected[depth_corrected < 0.0] = 0.0

    stats = {
        "x_mde": x_mde.flatten(),
        "y_ref": y_ref,
        "inliers": inlier_mask,
        "num_points": len(y_ref),
        "inlier_ratio": float(np.mean(inlier_mask)) * 100.0,
    }
    return depth_corrected, slope, intercept, stats


############################### PARAMETRY WEJŚCIOWE ###############################
path_mde_tif = r"C:/mapy_glebi/NDE-main/depth_map.tif"
path_sgbm_tif = r"C:/mapy_glebi/NDE-main/depth_map_sgbm.tif"
output_dir = r"C:/mapy_glebi/NDE-main"

################################### PRZETWARZANIE ##################################
depth_mde = cv2.imread(path_mde_tif, cv2.IMREAD_UNCHANGED)
depth_sgbm = cv2.imread(path_sgbm_tif, cv2.IMREAD_UNCHANGED)

if depth_mde is None or depth_sgbm is None:
    raise FileNotFoundError("Nie można wczytać plików depth_map.tif lub depth_map_sgbm.tif.")

depth_corrected, slope, intercept, stats = linear_scale_correction(
    depth_mde=depth_mde,
    depth_ref_sgbm=depth_sgbm,
    min_depth=0.4,
    max_depth=8.0,
    use_ransac=True,
)

print(f"Liczba wspólnych punktów: {stats['num_points']} (inliery RANSAC: {stats['inlier_ratio']:.1f}%)")
print(f"Wyznaczone parametry regresji: slope = {slope:.4f}, intercept = {intercept:.4f} m")

# Zapis skorygowanej mapy głębi (Corrected Depth na slajdzie 30)
path_corrected_tif = os.path.join(output_dir, "depth_map_corrected.tif")
cv2.imwrite(path_corrected_tif, depth_corrected)
print(f"Zapisano skorygowaną mapę głębi: {path_corrected_tif}")

################################### WIZUALIZACJA ##################################
# Wykres regresji liniowej (jak na slajdzie 18)
plt.figure(figsize=(7, 6))
# Próbkowanie max 5000 punktów dla czytelności wykresu
idx = np.random.choice(len(stats["x_mde"]), size=min(5000, len(stats["x_mde"])), replace=False)
x_sample = stats["x_mde"][idx]
y_sample = stats["y_ref"][idx]
inl_sample = stats["inliers"][idx]

plt.scatter(x_sample[~inl_sample], y_sample[~inl_sample], c="lightgray", s=4, alpha=0.5, label="Outliers (SGBM)")
plt.scatter(x_sample[inl_sample], y_sample[inl_sample], c="steelblue", s=4, alpha=0.5, label="Inliers")

x_line = np.linspace(x_sample.min(), x_sample.max(), 100)
plt.plot(x_line, slope * x_line + intercept, color="crimson", linewidth=2, label=f"y = {slope:.3f}x + {intercept:.3f}")

plt.xlabel("Głębia z MDE (UniDepth) [m]")
plt.ylabel("Głębia referencyjna (SGBM) [m]")
plt.title("Liniowa korekcja skali MDE poprzez SGBM")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()