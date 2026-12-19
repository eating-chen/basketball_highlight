"""Find a stable hoop in three reference frames from a fixed camera."""

from statistics import median


def center_regions(width, height):
    """Try original image, then 0.8x steps; never go below 30% per axis."""
    ratio = 1.0
    while ratio >= 0.3:
        w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
        left, top = (width - w) // 2, (height - h) // 2
        yield ratio, [left, top, left + w, top + h]
        ratio *= 0.8


def box_iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0


def validate_hoop(box: list[int], width: int, height: int) -> list[int]:
    """Check the bounding box against the original frame dimensions."""
    if (
        len(box) != 4
        or any(type(n) is not int for n in box)
        or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)
    ):
        raise ValueError("Hoop must be [left, top, right, bottom] inside the video")
    return box


def find_hoop(model, frames: list, device: str) -> list[int] | None:
    """Require overlapping hoop detections in all three equally sized frames."""
    if len(frames) != 3 or any(f.shape != frames[0].shape for f in frames):
        raise ValueError("Automatic hoop search needs three same-size frames")
    height, width = frames[0].shape[:2]
    for ratio, (left, top, right, bottom) in center_regions(width, height):
        candidates = []
        for frame in frames:
            result = model.predict(
                frame[top:bottom, left:right].copy(),
                conf=0.5,
                device=device,
                verbose=False,
            )[0]
            boxes = sorted(
                result.boxes.data.cpu().tolist(), key=lambda row: row[4], reverse=True
            )
            candidates.append(
                [
                    [b[0] + left, b[1] + top, b[2] + left, b[3] + top]
                    for b in boxes
                    if int(b[5]) == 1 and b[4] >= 0.5
                ]
            )
        print(
            f"Hoop search: center {ratio:.1%}, detections {[len(c) for c in candidates]}",
            flush=True,
        )
        # Require a matching detection in every frame; do not lock a single flash.
        for first in candidates[0]:
            second = next((b for b in candidates[1] if box_iou(first, b) >= 0.5), None)
            if second is None:
                continue
            third = next(
                (
                    b
                    for b in candidates[2]
                    if box_iou(first, b) >= 0.5 and box_iou(second, b) >= 0.5
                ),
                None,
            )
            if third is None:
                continue
            hoop = [
                round(median(values))
                for values in zip(first, second, third, strict=True)
            ]
            validate_hoop(hoop, width, height)
            return hoop
    return None
