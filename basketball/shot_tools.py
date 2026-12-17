"""Region geometry, automatic hoop search, and diagnostic drawing."""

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
    """Manual coordinates are [left, rim_y, right, net_bottom] in source pixels."""
    if (
        len(box) != 4
        or any(type(n) is not int for n in box)
        or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)
    ):
        raise ValueError("Hoop must be [left, top, right, bottom] inside the video")
    return box


def validate_crop(
    box: list[int], width: int, height: int, hoop: list[int] | None = None
) -> list[int]:
    """Crop and hoop both use original-video coordinates."""
    validate_hoop(box, width, height)
    if hoop is not None and not (
        box[0] <= hoop[0] < hoop[2] <= box[2] and box[1] <= hoop[1] < hoop[3] <= box[3]
    ):
        raise ValueError("Detection crop must contain the entire manual hoop and net")
    return box


def crop_around_hoop(
    hoop: list[int], width: int, height: int, scale: tuple[float, float] = (1.0, 1.0)
) -> list[int]:
    """Expand a fixed hoop to include the incoming ball and space below the net."""
    left, top, right, bottom = validate_hoop(hoop, width, height)
    hoop_width = right - left
    center_x = (left + right) / 2
    scale_x, scale_y = scale
    half_width = 7 * hoop_width * scale_x
    return [
        int(max(0, min(left, center_x - half_width))),
        round(max(0, top - 8 * hoop_width * scale_y)),
        int(min(width, max(right, center_x + half_width))),
        round(min(height, max(bottom, top + 6 * hoop_width * scale_y))),
    ]


def find_hoop(self, frames):
    """Find a stable hoop in three frames, returning original coordinates.

    Each attempt crops original frames directly. Failure leaves settings
    unchanged; a stable detection is a heuristic, not proof of a real hoop.
    """
    if len(frames) != 3 or any(f.shape != frames[0].shape for f in frames):
        raise ValueError("Automatic hoop search needs three same-size frames")
    height, width = frames[0].shape[:2]
    for ratio, (left, top, right, bottom) in center_regions(width, height):
        candidates = []
        for frame in frames:
            result = self.model.predict(
                frame[top:bottom, left:right].copy(),
                conf=0.5,
                device=self.device,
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
            hoop = [round(median(values)) for values in zip(first, second, third)]
            validate_hoop(hoop, width, height)
            if self.crop is not None:
                validate_crop(self.crop, width, height, hoop)
            self.manual_hoop = hoop
            self.hoop_origin = "AUTO HOOP"
            self.reset()
            return hoop
    return None


def annotate(self, frame, seconds):
    """Return a diagnostic BGR frame after predict(); no extra inference."""
    import cv2

    image = frame.copy()
    if self.crop is not None:
        left, top, right, bottom = self.crop
        cv2.rectangle(image, (left, top), (right, bottom), (255, 255, 0), 2)
        cv2.putText(
            image,
            "MODEL INPUT REGION",
            (left, max(18, top - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
        )
    selected = set()
    for x1, y1, x2, y2, confidence, cls in self.debug_boxes:
        cls = int(cls)
        active = (
            (self.selected_ball == [x1, y1, x2, y2])
            if cls == 0
            else cls not in selected
        )
        selected.add(cls)
        color = (0, 255, 0) if cls == 0 else (0, 200, 255)
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2 if active else 1)
        label = f"{'ball' if cls == 0 else 'hoop'} {confidence:.2f}" + (
            " SELECTED" if active else ""
        )
        if cls == 1 and self.manual_hoop is not None:
            label = self.hoop_origin
        cv2.putText(
            image, label, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
        )
        if cls == 1 and active:
            width = x2 - x1
            cv2.line(
                image,
                (int(x1 + width * 0.1), y1),
                (int(x2 - width * 0.1), y1),
                (255, 0, 255),
                3,
            )
    # Keep the diagnostic text readable even on bright footage.
    for i, text in enumerate((f"Source time: {seconds:.2f}s", self.debug_status)):
        cv2.putText(
            image, text, (10, 28 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4
        )
        cv2.putText(
            image,
            text,
            (10, 28 + i * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
        )
    return image
