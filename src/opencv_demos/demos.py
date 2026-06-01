from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

from opencv_demos.assets import asset_path
from opencv_demos.paths import resolve_project_path

logger = logging.getLogger(__name__)


def _figures_dir(cfg: dict[str, Any]) -> Path:
    out = cfg.get("output") or {}
    path = resolve_project_path(out.get("figures_dir", "outputs/figures"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _figure_settings(cfg: dict[str, Any]) -> tuple[int, str]:
    out = cfg.get("output") or {}
    return int(out.get("figure_dpi", 120)), str(out.get("figure_format", "png"))


def _present_figure(fig: plt.Figure, cfg: dict[str, Any], name: str) -> Path | None:
    out = cfg.get("output") or {}
    save = bool(out.get("save_figures", True))
    show = bool(out.get("show_figures", True))
    saved: Path | None = None
    if save:
        dpi, fmt = _figure_settings(cfg)
        saved = _figures_dir(cfg) / f"{name}.{fmt}"
        fig.savefig(saved, dpi=dpi, format=fmt, bbox_inches="tight")
        logger.info("Saved %s", saved)

    if show:
        plt.show()
    plt.close(fig)
    return saved


def _show_bgr(
    image: np.ndarray, cfg: dict[str, Any], name: str, title: str | None = None
) -> Path | None:
    fig, ax = plt.subplots()
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if title:
        ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    return _present_figure(fig, cfg, name)


def cascade_face_detection(cfg: dict[str, Any]) -> None:
    det = (cfg.get("detection") or {}).get("cascade") or {}
    img = cv2.imread(str(asset_path(cfg, "ChildFace1.jpg")))
    if img is None:
        raise FileNotFoundError("Could not load ChildFace1.jpg")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    axs[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axs[0].set_title("Original Image")
    axs[1].imshow(gray, cmap="gray")
    axs[1].set_title("Gray Image")
    for ax in axs.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    _present_figure(fig, cfg, "cascade_grayscale")
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=float(det.get("scale_factor", 1.1)),
        minNeighbors=int(det.get("min_neighbors", 5)),
    )
    for x, y, w, h in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    _show_bgr(img, cfg, "cascade_faces", title=f"Detected {len(faces)} face(s)")


def hog_pedestrian_detection(cfg: dict[str, Any]) -> None:
    det = (cfg.get("detection") or {}).get("hog") or {}
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    img = cv2.imread(str(asset_path(cfg, "Pedestrian_1.jpg")))
    if img is None:
        raise FileNotFoundError("Could not load Pedestrian_1.jpg")

    _show_bgr(img, cfg, "hog_input", title="Input image")
    win_stride = tuple(det.get("win_stride", [8, 8]))
    padding = tuple(det.get("padding", [32, 32]))
    pedestrians, _weights = hog.detectMultiScale(
        img,
        winStride=win_stride,
        padding=padding,
        scale=float(det.get("scale", 1.05)),
    )
    for x, y, w, h in pedestrians:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    _show_bgr(
        img,
        cfg,
        "hog_pedestrians",
        title=f"Detected {len(pedestrians)} pedestrian region(s)",
    )


def harris_corner_detection(cfg: dict[str, Any]) -> None:
    det = (cfg.get("detection") or {}).get("harris") or {}
    img = cv2.imread(str(asset_path(cfg, "ChessBrown.jpg")))
    if img is None:
        raise FileNotFoundError("Could not load ChessBrown.jpg")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = np.float32(gray)
    dest = cv2.cornerHarris(
        gray,
        int(det.get("block_size", 2)),
        int(det.get("ksize", 5)),
        float(det.get("k", 0.07)),
    )
    dest = cv2.dilate(dest, None)
    ratio = float(det.get("threshold_ratio", 0.01))
    img[dest > ratio * dest.max()] = [0, 0, 255]
    _show_bgr(img, cfg, "harris_corners", title="Harris corners")


def sift_keypoints(cfg: dict[str, Any]) -> None:
    img = cv2.imread(str(asset_path(cfg, "Pedestrian_3.jpg")))
    if img is None:
        raise FileNotFoundError("Could not load Pedestrian_3.jpg")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if not hasattr(cv2, "SIFT_create"):
        logger.warning("SIFT is not available in this OpenCV build; skipping.")
        return

    sift = cv2.SIFT_create()
    keypoints, _descriptors = sift.detectAndCompute(gray, None)
    img_keypoints = cv2.drawKeypoints(
        img,
        keypoints,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    _show_bgr(
        img_keypoints, cfg, "sift_keypoints", title=f"SIFT keypoints ({len(keypoints)})"
    )


def orb_keypoints(cfg: dict[str, Any]) -> None:
    img = cv2.imread(str(asset_path(cfg, "Pedestrian_3.jpg")))
    if img is None:
        raise FileNotFoundError("Could not load Pedestrian_3.jpg")

    orb = cv2.ORB_create()
    keypoints, _descriptors = orb.detectAndCompute(img, None)
    img_keypoints = cv2.drawKeypoints(
        img,
        keypoints,
        None,
        color=(0, 255, 0),
        flags=0,
    )
    _show_bgr(
        img_keypoints, cfg, "orb_keypoints", title=f"ORB keypoints ({len(keypoints)})"
    )


def orb_feature_matching(cfg: dict[str, Any]) -> None:
    det = (cfg.get("detection") or {}).get("orb_match") or {}
    query_img = cv2.imread(str(asset_path(cfg, "box.png")), cv2.IMREAD_GRAYSCALE)
    train_img = cv2.imread(
        str(asset_path(cfg, "box_in_scene.png")), cv2.IMREAD_GRAYSCALE
    )
    if query_img is None or train_img is None:
        raise FileNotFoundError("Could not load box.png or box_in_scene.png")

    orb = cv2.ORB_create()
    query_keypoints, query_descriptors = orb.detectAndCompute(query_img, None)
    train_keypoints, train_descriptors = orb.detectAndCompute(train_img, None)
    if query_descriptors is None or train_descriptors is None:
        logger.warning("No ORB descriptors found; skipping matching demo.")
        return

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(query_descriptors, train_descriptors)
    matches = sorted(matches, key=lambda match: match.distance)
    max_matches = int(det.get("max_matches", 30))
    query_bgr = cv2.cvtColor(query_img, cv2.COLOR_GRAY2BGR)
    train_bgr = cv2.cvtColor(train_img, cv2.COLOR_GRAY2BGR)
    final_img = cv2.drawMatches(
        query_bgr,
        query_keypoints,
        train_bgr,
        train_keypoints,
        matches[:max_matches],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    resize = det.get("resize", [1500, 1000])
    final_img = cv2.resize(final_img, tuple(resize))
    _show_bgr(final_img, cfg, "orb_matches", title="ORB feature matches")


DEMOS = {
    "cascade": cascade_face_detection,
    "hog": hog_pedestrian_detection,
    "harris": harris_corner_detection,
    "sift": sift_keypoints,
    "orb": orb_keypoints,
    "match": orb_feature_matching,
}
