import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# 1. KONFIGURACJA ŚCIEŻEK (SPRAWDŹ ŚCIEŻKĘ DO GROUND TRUTH)
# ==============================================================================
SEQ_NAME = "2026_04_07-14_05_46"  # <-- upewnij się, że to ta sama sekwencja

DIR_GT = rf"C:\Studia\7.PiACDPiBMSI\p5\pythonProject\20261121_ADP_depth_map_dataset\08_ground_truth_depth_maps\{SEQ_NAME}"

DIRS_MODELS = {
    "UniDepth v2": r"C:\Studia\7.PiACDPiBMSI\p5\pythonProject\results\unidepth",
    "Depth Anything v2 (skorygowany)": r"C:\Studia\7.PiACDPiBMSI\p5\pythonProject\results\da_corrected",
    "Stereo SGBM (referencja)": r"C:\Studia\7.PiACDPiBMSI\p5\pythonProject\results\sgbm",
}

MIN_DEPTH = 0.4
MAX_DEPTH = 8.0


# ==============================================================================
# 2. FUNKCJA EWALUACJI MODELI I GENEROWANIA WYKRESÓW ECDF
# ==============================================================================
def load_depth_tif(path: str) -> np.ndarray | None:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    return img.astype(np.float32)


def evaluate_models(dir_gt: str, dirs_models: dict[str, str], min_depth: float = 0.4, max_depth: float = 8.0):
    gt_files = sorted(glob.glob(os.path.join(dir_gt, "*.tif")))
    if not gt_files:
        raise FileNotFoundError(f"Nie znaleziono plików .tif Ground Truth w folderze:\n{dir_gt}")

    print(f"Znaleziono {len(gt_files)} map Ground Truth. Rozpoczynam obliczanie metryk...\n")
    print(f"{'Model':<32} | {'AbsRel':<8} | {'RMSE [m]':<9} | {'d < 1.25 [%]':<12} | {'d < 1.25^2 [%]'}")
    print("-" * 88)

    plt.figure(figsize=(9, 5.5))

    for model_name, model_dir in dirs_models.items():
        all_abs_err = []
        all_rel_err = []
        all_sq_err = []
        all_thresh = []
        matched_frames = 0

        for gt_path in gt_files:
            gt = load_depth_tif(gt_path)
            if gt is None:
                continue

            # Dopasowanie nazwy pliku predykcji (np. 1775563548_891492685.tif -> left_1775563548_891492685.tif)
            stem = os.path.splitext(os.path.basename(gt_path))[0]
            if not stem.startswith("left_"):
                stem = f"left_{stem}"
            pred_path = os.path.join(model_dir, f"{stem}.tif")

            if not os.path.exists(pred_path):
                continue
                
            pred = load_depth_tif(pred_path)
            if pred is None:
                continue

            # Wyrównanie rozdzielczości, gdyby się różniły
            if pred.shape != gt.shape:
                pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)

            # Maska poprawnych pikseli (pomija czarne tło 0.0 poza ROI i wartości spoza zakresu)
            valid = (
                np.isfinite(gt) & np.isfinite(pred)
                & (gt >= min_depth) & (gt <= max_depth)
                & (pred > 0.0)
            )
            if np.sum(valid) == 0:
                continue

            gt_v = gt[valid]
            pred_v = pred[valid]

            abs_err = np.abs(pred_v - gt_v)
            all_abs_err.append(abs_err)
            all_rel_err.append(abs_err / gt_v)
            all_sq_err.append((pred_v - gt_v) ** 2)
            all_thresh.append(np.maximum(gt_v / pred_v, pred_v / gt_v))
            matched_frames += 1

        if matched_frames == 0:
            print(f"{model_name:<32} | Brak dopasowanych plików w: {model_dir}")
            continue

        # Agregacja błędów ze wszystkich klatek sekwencji
        abs_err_cat = np.concatenate(all_abs_err)
        abs_rel = float(np.mean(np.concatenate(all_rel_err)))
        rmse = float(np.sqrt(np.mean(np.concatenate(all_sq_err))))
        thresh_cat = np.concatenate(all_thresh)
        d1 = float(np.mean(thresh_cat < 1.25)) * 100.0
        d2 = float(np.mean(thresh_cat < 1.25 ** 2)) * 100.0

        print(f"{model_name:<32} | {abs_rel:<8.4f} | {rmse:<9.4f} | {d1:<12.2f} | {d2:.2f}  (klatek: {matched_frames})")

        # Obliczenie i rysowanie dystrybuanty empirycznej ECDF
        errors_sorted = np.sort(abs_err_cat)
        ecdf = np.arange(1, len(errors_sorted) + 1) / len(errors_sorted)
        step = max(1, len(errors_sorted) // 25000)  # Próbkowanie dla szybkiego i gładkiego wykresu
        plt.plot(errors_sorted[::step], ecdf[::step], linewidth=2.2, label=f"{model_name} (RMSE={rmse:.3f} m)")

    plt.xlim(0, 1.0)  # Zakres osi X (błąd do 1 metra)
    plt.ylim(0, 1.02)
    plt.xlabel("Błąd bezwzględny głębi |Pred - GT| [m]")
    plt.ylabel("ECDF (skumulowany odsetek pikseli)")
    plt.title(f"Porównanie dokładności map głębi względem Ground Truth ({SEQ_NAME})")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()

    output_plot = r"C:\Studia\7.PiACDPiBMSI\p5\pythonProject\ecdf_depth_maps.png"
    plt.savefig(output_plot, dpi=200)
    print(f"\nZapisano wykres ECDF do pliku: {output_plot}")
    plt.show()


if __name__ == "__main__":
    evaluate_models(DIR_GT, DIRS_MODELS, MIN_DEPTH, MAX_DEPTH)