"""Single source of truth for VisionDraw's 50 geometric shape presets, templates, and gallery UI."""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

PRESET_CATEGORIES: List[Tuple[str, List[str]]] = [
    ("Circles", ["circle", "ellipse", "semicircle", "quarter_circle", "ring"]),
    ("Triangles", ["triangle", "right_triangle", "inverted_triangle", "equilateral_triangle", "isosceles_triangle"]),
    ("Quads", ["square", "rectangle", "rounded_rectangle", "parallelogram", "rhombus", "trapezoid", "kite"]),
    ("Polygons", ["pentagon", "hexagon", "heptagon", "octagon", "nonagon", "decagon"]),
    ("3D & Misc", ["gear", "cube", "cylinder", "cone", "pyramid", "hexagram", "bowtie", "hourglass", "teardrop", "clover"]),
    ("Stars", ["4_point_star", "5_point_star", "6_point_star", "7_point_star", "8_point_star", "10_point_star", "12_point_star"]),
    ("Symbols", ["cross", "x_shape", "chevron", "arrow_up", "arrow_down", "arrow_left", "arrow_right", "double_arrow", "crescent", "heart"]),
]

ALL_PRESETS: List[str] = [
    shape
    for _, shapes in PRESET_CATEGORIES
    for shape in shapes
]

SHAPE_TO_CATEGORY: Dict[str, str] = {
    shape: category
    for category, shapes in PRESET_CATEGORIES
    for shape in shapes
}

ASPECT_LOCKED_SHAPES = {
    "circle",
    "ring",
    "square",
    "pentagon",
    "hexagon",
    "heptagon",
    "octagon",
    "nonagon",
    "decagon",
    "gear",
    "hexagram",
    "clover",
    "4_point_star",
    "5_point_star",
    "6_point_star",
    "7_point_star",
    "8_point_star",
    "10_point_star",
    "12_point_star",
    "cross",
    "x_shape",
}


def format_shape_label(name: str) -> str:
    """Convert an internal preset key like '5_point_star' into '5-Point Star'."""
    key = str(name).strip().lower()
    if key == "x_shape":
        return "X Shape"
    if key.endswith("_point_star"):
        count = key.split("_")[0]
        return f"{count}-Point Star"
    return " ".join(part.capitalize() for part in key.split("_"))


def get_shape_template(name: str) -> List[np.ndarray]:
    """Canonical closed contours in a 200x200 coordinate system."""
    key = str(name).strip().lower()
    cx = cy = 100

    def circle(rx=72, ry=None, offset=(0, 0)):
        ry = rx if ry is None else ry
        a = np.linspace(0, 2 * np.pi, 100, endpoint=False)
        return np.column_stack((cx + offset[0] + rx * np.cos(a), cy + offset[1] + ry * np.sin(a))).astype(np.float32)

    def poly(p):
        return np.asarray(p, dtype=np.float32)

    def regular(n, rx=75, ry=75):
        a = np.linspace(-np.pi / 2, 3 * np.pi / 2, n, endpoint=False)
        return np.column_stack((cx + rx * np.cos(a), cy + ry * np.sin(a))).astype(np.float32)

    def star(n, inner=0.43):
        p = []
        for i in range(2 * n):
            r = 78 if i % 2 == 0 else 78 * inner
            a = -np.pi / 2 + i * np.pi / n
            p.append([cx + r * np.cos(a), cy + r * np.sin(a)])
        return poly(p)

    if key in ("circle", "ring"):
        return [circle(), circle(37)] if key == "ring" else [circle()]
    if key == "ellipse":
        return [circle(82, 52)]
    if key == "semicircle":
        return [
            np.vstack((
                np.column_stack((100 + 72 * np.cos(np.linspace(np.pi, 2 * np.pi, 50)), 100 + 72 * np.sin(np.linspace(np.pi, 2 * np.pi, 50)))),
                [[172, 100], [28, 100]],
            )).astype(np.float32)
        ]
    if key == "quarter_circle":
        return [
            np.vstack((
                np.column_stack((100 + 72 * np.cos(np.linspace(-np.pi / 2, 0, 40)), 100 + 72 * np.sin(np.linspace(-np.pi / 2, 0, 40)))),
                [[100, 100], [100, 28]],
            )).astype(np.float32)
        ]
    if key == "triangle":
        return [poly([[100, 22], [178, 168], [28, 145]])]
    if key == "equilateral_triangle":
        return [poly([[100, 22], [177.9, 157], [22.1, 157]])]
    if key == "isosceles_triangle":
        return [poly([[100, 15], [168, 178], [32, 178]])]
    if key == "right_triangle":
        return [poly([[28, 28], [28, 172], [172, 172]])]
    if key == "inverted_triangle":
        return [poly([[22, 32], [178, 32], [100, 178]])]
    if key == "square":
        return [poly([[30, 30], [170, 30], [170, 170], [30, 170]])]
    if key == "rectangle":
        return [poly([[18, 55], [182, 55], [182, 145], [18, 145]])]
    if key == "rounded_rectangle":
        pts = []
        for x, y, a0 in [(145, 55, -90), (145, 145, 0), (55, 145, 90), (55, 55, 180)]:
            a = np.radians(np.linspace(a0, a0 + 90, 15))
            pts.extend([[x + 20 * np.cos(t), y + 20 * np.sin(t)] for t in a])
        return [poly(pts)]
    if key == "parallelogram":
        return [poly([[55, 30], [180, 30], [145, 170], [20, 170]])]
    if key == "rhombus":
        return [poly([[100, 20], [180, 100], [100, 180], [20, 100]])]
    if key == "trapezoid":
        return [poly([[55, 30], [145, 30], [180, 170], [20, 170]])]
    if key == "kite":
        return [poly([[100, 20], [172, 82], [100, 180], [28, 82]])]
    sides = {"pentagon": 5, "hexagon": 6, "heptagon": 7, "octagon": 8, "nonagon": 9, "decagon": 10}
    if key in sides:
        return [regular(sides[key])]
    if key == "gear":
        p = []
        for i in range(48):
            a = -np.pi / 2 + 2 * np.pi * i / 48
            r = 77 if i % 4 < 2 else 61
            p.append([100 + r * np.cos(a), 100 + r * np.sin(a)])
        return [poly(p)]
    if key == "cube":
        return [poly([[45, 65], [100, 35], [160, 65], [105, 98], [45, 65], [45, 145], [105, 178], [160, 145], [160, 65], [105, 98], [105, 178]])]
    if key == "cylinder":
        return [poly([[35, 65], [35, 140], [100, 165], [165, 140], [165, 65], [100, 40]]), circle(65, 20, (0, -35))]
    if key == "cone":
        return [poly([[100, 25], [25, 165], [175, 165]]), circle(75, 18, (0, 65))]
    if key == "pyramid":
        return [poly([[100, 25], [25, 165], [175, 165], [100, 25], [100, 105], [25, 165], [100, 105], [175, 165]])]
    if key == "hexagram":
        return [
            poly([[100, 18], [178, 153], [22, 153]]),
            poly([[100, 182], [22, 47], [178, 47]]),
        ]
    if key == "bowtie":
        return [poly([[25, 40], [100, 100], [175, 40], [175, 160], [100, 100], [25, 160]])]
    if key == "hourglass":
        return [poly([[25, 25], [175, 25], [100, 100], [175, 175], [25, 175], [100, 100]])]
    if key == "teardrop":
        def bezier(p0, p1, p2, p3, count=35):
            t = np.linspace(0.0, 1.0, count, endpoint=False)
            omt = 1.0 - t
            return (
                (omt ** 3)[:, None] * np.asarray(p0)
                + (3 * omt ** 2 * t)[:, None] * np.asarray(p1)
                + (3 * omt * t ** 2)[:, None] * np.asarray(p2)
                + (t ** 3)[:, None] * np.asarray(p3)
            )

        segments = [
            bezier((100, 18), (150, 38), (180, 92), (165, 125)),
            bezier((165, 125), (150, 165), (125, 180), (100, 180)),
            bezier((100, 180), (75, 180), (50, 165), (35, 125)),
            bezier((35, 125), (20, 92), (50, 38), (100, 18), count=36),
        ]
        return [poly(np.vstack(segments))]
    if key == "clover":
        a = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        r = 48 + 25 * (1 + np.cos(4 * a)) / 2
        return [poly(np.column_stack((100 + r * np.cos(a), 100 + r * np.sin(a))))]
    if key.endswith("_point_star"):
        return [star(int(key.split("_")[0]))]
    if key == "cross":
        return [poly([[75, 20], [125, 20], [125, 75], [180, 75], [180, 125], [125, 125], [125, 180], [75, 180], [75, 125], [20, 125], [20, 75], [75, 75]])]
    if key == "x_shape":
        return [poly([[30, 20], [100, 75], [170, 20], [180, 30], [115, 100], [180, 170], [170, 180], [100, 115], [30, 180], [20, 170], [85, 100], [20, 30]])]
    if key == "chevron":
        return [poly([[20, 55], [100, 105], [180, 55], [180, 95], [100, 145], [20, 95]])]
    if key.startswith("arrow_"):
        p = poly([[100, 15], [175, 90], [130, 90], [130, 180], [70, 180], [70, 90], [25, 90]])
        d = key.split("_")[1]
        if d == "down":
            p[:, 1] = 200 - p[:, 1]
        elif d == "left":
            p = np.column_stack((p[:, 1], 200 - p[:, 0]))
        elif d == "right":
            p = np.column_stack((200 - p[:, 1], p[:, 0]))
        return [p]
    if key == "double_arrow":
        return [poly([[100, 15], [165, 75], [130, 75], [130, 125], [165, 125], [100, 185], [35, 125], [70, 125], [70, 75], [35, 75]])]
    if key == "crescent":
        outer_a = np.linspace(np.radians(55), np.radians(305), 90)
        inner_a = np.linspace(np.radians(300), np.radians(60), 90)
        outer = np.column_stack((100 + 76 * np.cos(outer_a), 100 + 80 * np.sin(outer_a)))
        inner = np.column_stack((125 + 66 * np.cos(inner_a), 100 + 69 * np.sin(inner_a)))
        return [poly(np.vstack((outer, inner)))]
    if key == "heart":
        t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        x_h = 16 * np.sin(t) ** 3
        y_h = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
        return [poly(np.column_stack((100 + x_h * 4.7, 100 - y_h * 4.7)))]
    return [regular(6)]


def render_shape_in_bbox(
    shape_name: str, x: int, y: int, w: int, h: int
) -> Tuple[str, List[np.ndarray]]:
    """Normalize a preset's combined contours into (x, y, w, h) without offset drift."""
    key = str(shape_name).strip().lower()
    templates = get_shape_template(key)
    all_pts = np.vstack([np.asarray(t, dtype=np.float32) for t in templates])
    tx_min, ty_min = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    tx_max, ty_max = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
    tx_span = max(tx_max - tx_min, 1e-6)
    ty_span = max(ty_max - ty_min, 1e-6)

    target_x = float(x)
    target_y = float(y)
    target_w = float(max(w, 1))
    target_h = float(max(h, 1))

    if key in ASPECT_LOCKED_SHAPES:
        side = min(target_w, target_h)
        target_x += (target_w - side) / 2.0
        target_y += (target_h - side) / 2.0
        target_w = side
        target_h = side

    contours = []
    for template in templates:
        q = np.asarray(template, dtype=np.float32).copy()
        q[:, 0] = target_x + ((q[:, 0] - tx_min) / tx_span) * target_w
        q[:, 1] = target_y + ((q[:, 1] - ty_min) / ty_span) * target_h
        contours.append(np.round(q).astype(np.int32))
    return ("MULTI", contours)


def draw_trace_guide(
    frame_bgr: np.ndarray, shape_name: str, toolbar_height: int = 85
) -> np.ndarray:
    """Overlay a translucent trace guide for the selected preset without touching canvas."""
    if not shape_name:
        return frame_bgr

    height, width = frame_bgr.shape[:2]
    draw_h = max(60, height - toolbar_height - 20)
    side = int(min(width * 0.52, draw_h * 0.62))
    x = max(10, (width - side) // 2)
    y = toolbar_height + max(18, (draw_h - side) // 2)

    _, contours = render_shape_in_bbox(shape_name, x, y, side, side)
    overlay = frame_bgr.copy()
    for contour in contours:
        cv2.polylines(
            overlay,
            [contour.reshape(-1, 1, 2)],
            True,
            (255, 230, 80),
            3,
            cv2.LINE_AA,
        )

    blended = cv2.addWeighted(overlay, 0.38, frame_bgr, 0.62, 0.0)
    banner = f"Trace Guide: {format_shape_label(shape_name)} (Esc to hide)"
    (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    bx1 = max(10, (width - tw - 20) // 2)
    by1 = toolbar_height + 8
    cv2.rectangle(blended, (bx1, by1), (bx1 + tw + 20, by1 + th + 12), (20, 40, 55), -1)
    cv2.rectangle(blended, (bx1, by1), (bx1 + tw + 20, by1 + th + 12), (255, 220, 80), 1)
    cv2.putText(
        blended,
        banner,
        (bx1 + 10, by1 + th + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 240, 140),
        1,
        cv2.LINE_AA,
    )
    return blended


def render_presets_gallery(
    active_category: str = "All",
    selected_shape: Optional[str] = None,
    width: int = 860,
    height: int = 600,
) -> Tuple[np.ndarray, List[Dict], List[Dict]]:
    """Render a dark-themed categorized gallery of all 50 shape presets."""
    panel = np.full((height, width, 3), 24, dtype=np.uint8)
    tab_rects: List[Dict] = []
    tile_rects: List[Dict] = []

    cv2.rectangle(panel, (0, 0), (width, 42), (34, 38, 46), -1)
    cv2.putText(
        panel,
        "VisionDraw Shape Presets (50 Classes)",
        (14, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (240, 248, 255),
        1,
        cv2.LINE_AA,
    )

    # Category tabs
    tabs = ["All"] + [cat for cat, _ in PRESET_CATEGORIES]
    tab_y1, tab_y2 = 50, 78
    tab_gap = 6
    usable_w = width - 24
    tab_w = (usable_w - tab_gap * (len(tabs) - 1)) // len(tabs)
    for idx, tab in enumerate(tabs):
        x1 = 12 + idx * (tab_w + tab_gap)
        x2 = x1 + tab_w
        is_active = tab == active_category
        bg = (190, 140, 35) if is_active else (46, 52, 64)
        fg = (15, 18, 24) if is_active else (225, 232, 240)
        cv2.rectangle(panel, (x1, tab_y1), (x2, tab_y2), bg, -1)
        cv2.rectangle(panel, (x1, tab_y1), (x2, tab_y2), (80, 92, 112), 1)
        cv2.putText(
            panel,
            tab,
            (x1 + 6, tab_y1 + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            fg,
            1,
            cv2.LINE_AA,
        )
        tab_rects.append({"label": tab, "x1": x1, "y1": tab_y1, "x2": x2, "y2": tab_y2})

    # Visible shapes for active category
    if active_category == "All":
        shapes = ALL_PRESETS
    else:
        shapes = next(
            (items for cat, items in PRESET_CATEGORIES if cat == active_category),
            ALL_PRESETS,
        )

    grid_top = 88
    footer_h = 34
    grid_h = height - grid_top - footer_h - 8
    cols = 10 if len(shapes) > 12 else 5
    rows = max(1, int(np.ceil(len(shapes) / cols)))
    gap = 6
    cell_w = max(40, (width - 24 - gap * (cols - 1)) // cols)
    cell_h = max(46, (grid_h - gap * (rows - 1)) // rows)

    for idx, shape_name in enumerate(shapes):
        row = idx // cols
        col = idx % cols
        x1 = 12 + col * (cell_w + gap)
        y1 = grid_top + row * (cell_h + gap)
        x2 = x1 + cell_w
        y2 = y1 + cell_h
        is_sel = shape_name == selected_shape

        card_bg = (52, 68, 86) if is_sel else (34, 38, 46)
        border = (255, 220, 80) if is_sel else (62, 70, 84)
        cv2.rectangle(panel, (x1, y1), (x2, y2), card_bg, -1)
        cv2.rectangle(panel, (x1, y1), (x2, y2), border, 2 if is_sel else 1)

        pad_x = max(8, cell_w // 6)
        icon_top = y1 + 8
        icon_h = max(20, cell_h - 28)
        icon_w = max(20, cell_w - 2 * pad_x)
        icon_side = min(icon_w, icon_h)
        ix = x1 + (cell_w - icon_side) // 2
        iy = icon_top + (icon_h - icon_side) // 2

        _, contours = render_shape_in_bbox(shape_name, ix, iy, icon_side, icon_side)
        stroke_col = (255, 230, 100) if is_sel else (225, 238, 250)
        for contour in contours:
            cv2.polylines(
                panel,
                [contour.reshape(-1, 1, 2)],
                True,
                stroke_col,
                1,
                cv2.LINE_AA,
            )

        label = format_shape_label(shape_name)
        if len(label) > 12 and cols >= 8:
            label = label.replace("Triangle", "Tri").replace("Rectangle", "Rect").replace("Point Star", "Pt Star")
        cv2.putText(
            panel,
            label[:13],
            (x1 + 4, y2 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.31 if cols >= 8 else 0.38,
            (255, 240, 160) if is_sel else (210, 218, 230),
            1,
            cv2.LINE_AA,
        )
        if is_sel:
            cv2.putText(
                panel,
                "ACTIVE",
                (x1 + 4, y1 + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.28,
                (255, 220, 80),
                1,
                cv2.LINE_AA,
            )

        tile_rects.append({"label": shape_name, "x1": x1, "y1": y1, "x2": x2, "y2": y2})

    # Footer
    cv2.rectangle(panel, (0, height - footer_h), (width, height), (30, 34, 42), -1)
    cv2.putText(
        panel,
        "Click a preset to toggle Trace Guide on canvas | Esc: Clear guide | G: Close",
        (14, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (180, 195, 210),
        1,
        cv2.LINE_AA,
    )
    return panel, tab_rects, tile_rects


def export_svg_polylines(viewbox: int = 24) -> Dict[str, List[List[List[float]]]]:
    """Export normalized [0..viewbox] polylines for all 50 shapes for web SVG rendering."""
    pad = 3.0
    span = float(viewbox) - 2.0 * pad
    out: Dict[str, List[List[List[float]]]] = {}
    for name in ALL_PRESETS:
        _, contours = render_shape_in_bbox(name, 0, 0, 100, 100)
        poly_list = []
        for c in contours:
            pts = np.asarray(c, dtype=np.float32)
            # Decimate dense curves slightly for compact HTML embedding
            if len(pts) > 36:
                idx = np.linspace(0, len(pts) - 1, 36, dtype=int)
                pts = pts[idx]
            scaled = [
                [round(pad + float(px) / 100.0 * span, 1), round(pad + float(py) / 100.0 * span, 1)]
                for px, py in pts
            ]
            poly_list.append(scaled)
        out[name] = poly_list
    return out
