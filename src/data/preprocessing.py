import cv2
import numpy as np


def crop_black_borders(image: np.ndarray, tol: int = 7) -> np.ndarray:
    """Uklanja crne rubove oko okrugle fundus slike."""
    if image.ndim == 2:
        mask = image > tol
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        mask = gray > tol

    if not np.any(mask):
        return image

    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1

    # Sigurnosna provjera da ne izreže skoro cijelu sliku ako je pretamna
    if (y1 - y0) < 50 or (x1 - x0) < 50:
        return image

    return image[y0:y1, x0:x1]


def apply_ben_graham(image: np.ndarray, sigma_ratio: float = 0.033) -> np.ndarray:
    """Ben Graham predobrada: lokalno izjednačavanje osvjetljenja i kontrasta."""
    sigma = max(1, int(round(image.shape[1] * sigma_ratio)))
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(image, 4, blurred, -4, 128)


def apply_clahe(
    image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)
) -> np.ndarray:
    """CLAHE na L (lightness) kanalu u LAB prostoru boja."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def apply_preprocessing(
    image: np.ndarray,
    method: str = "none",
    crop_borders: bool = False,
    target_size: int = None,
) -> np.ndarray:
    """Objedinjena predobrada: opcionalni crop -> resize -> metoda ('none', 'ben_graham', 'clahe')."""
    if crop_borders:
        image = crop_black_borders(image)

    if target_size is not None and (
        image.shape[0] != target_size or image.shape[1] != target_size
    ):
        image = cv2.resize(
            image, (target_size, target_size), interpolation=cv2.INTER_AREA
        )

    method = (method or "none").lower()
    if method == "none":
        return image
    elif method == "ben_graham":
        return apply_ben_graham(image)
    elif method == "clahe":
        return apply_clahe(image)
    else:
        raise ValueError(
            f"Nepoznata metoda predobrade: '{method}'. Dozvoljeno: none, ben_graham, clahe."
        )