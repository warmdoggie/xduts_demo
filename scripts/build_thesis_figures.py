import json
import math
import os
import re
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont


ROOT = Path("/data1/duanzhibo/riLght")
FIG_DIR = ROOT / "xduts_demo" / "figures"
OUT_01 = ROOT / "Refinement_project" / "outputs" / "refinement_insert1_motion_edge_roi_align_event_v13" / "01c_full_best_edit_20260420"
OUT_02 = ROOT / "Refinement_project" / "outputs" / "refinement_insert1_motion_edge_roi_align_event_v13" / "02c_subset480_best_edit_20260420"
LOG_V13 = ROOT / "Refinement_project" / "checkpoints" / "refinement_insert1_motion_edge_roi_align_event_v13" / "train.log"
SEVFI_FIG = ROOT / "sevfi" / "SEVFI" / "figs" / "fig1.png"

FIG_DIR.mkdir(parents=True, exist_ok=True)

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
if os.path.exists(FONT_PATH):
    FONT = ImageFont.truetype(FONT_PATH, 18)
    FONT_SM = ImageFont.truetype(FONT_PATH, 15)
    FONT_MD = ImageFont.truetype(FONT_PATH, 22)
    FONT_LG = ImageFont.truetype(FONT_PATH, 28)
else:
    FONT = ImageFont.load_default()
    FONT_SM = ImageFont.load_default()
    FONT_MD = ImageFont.load_default()
    FONT_LG = ImageFont.load_default()

BG = (255, 255, 255)
FG = (0, 0, 0)
SOFT_BG = (245, 245, 245)
BORDER = (220, 220, 220)
BOX_COLOR = (220, 45, 45)
BLUE = (39, 92, 170)
ORANGE = (201, 107, 35)

PANEL_W = 220
PANEL_H = 165
LABEL_H = 26
CELL_TITLE_H = 36
PAD = 16

CASE_OVERRIDES = {
    ("02", 1): (0, 165, 155, 78),
    ("01", 320): (20, 296, 236, 144),
    ("01", 380): (232, 22, 250, 82),
    ("01", 435): (36, 22, 300, 86),
}


def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def grayscale_error(a: Image.Image, b: Image.Image) -> Image.Image:
    return ImageChops.difference(a, b).convert("L")


def integral_from_image(img: Image.Image):
    w, h = img.size
    pix = list(img.getdata())
    rows = [pix[i * w : (i + 1) * w] for i in range(h)]
    ii = [[0] * (w + 1) for _ in range(h + 1)]
    for y in range(h):
        running = 0
        for x in range(w):
            running += rows[y][x]
            ii[y + 1][x + 1] = ii[y][x + 1] + running
    return ii


def rect_sum(ii, x, y, w, h):
    x2, y2 = x + w, y + h
    return ii[y2][x2] - ii[y][x2] - ii[y2][x] + ii[y][x]


def auto_box(pred: Image.Image, ref: Image.Image, gt: Image.Image):
    err_pred = grayscale_error(pred, gt)
    err_ref = grayscale_error(ref, gt)
    improve = ImageChops.subtract(err_pred, err_ref).filter(ImageFilter.GaussianBlur(radius=8))
    w, h = improve.size
    sizes = [(128, 96), (160, 120), (192, 128), (224, 144)]
    ii = integral_from_image(improve)
    best = None
    for bw, bh in sizes:
        if bw >= w or bh >= h:
            continue
        for y in range(0, h - bh + 1, 4):
            for x in range(0, w - bw + 1, 4):
                score = rect_sum(ii, x, y, bw, bh) / ((bw * bh) ** 0.55)
                if best is None or score > best[0]:
                    best = (score, x, y, bw, bh)
    if best is None:
        return (w // 3, h // 3, w // 4, h // 4)
    _, x, y, bw, bh = best
    pad_x = max(8, bw // 10)
    pad_y = max(8, bh // 10)
    x = max(0, x - pad_x)
    y = max(0, y - pad_y)
    bw = min(w - x, bw + 2 * pad_x)
    bh = min(h - y, bh + 2 * pad_y)
    return (int(x), int(y), int(bw), int(bh))


def draw_single_box(img: Image.Image, box):
    out = img.copy()
    x, y, w, h = box
    draw = ImageDraw.Draw(out)
    draw.rectangle((x, y, x + w, y + h), outline=BOX_COLOR, width=4)
    return out


def crop_box(img: Image.Image, box, out_size):
    x, y, w, h = box
    pad_x = max(8, w // 8)
    pad_y = max(8, h // 8)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(img.size[0], x + w + pad_x)
    y1 = min(img.size[1], y + h + pad_y)
    return img.crop((x0, y0, x1, y1)).resize(out_size, Image.LANCZOS)


def labeled_tile(img: Image.Image, label: str, size):
    canvas = Image.new("RGB", (size[0], size[1] + LABEL_H), BG)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, size[0] - 1, LABEL_H - 1), fill=SOFT_BG, outline=BORDER)
    bb = draw.textbbox((0, 0), label, font=FONT_SM)
    draw.text(((size[0] - (bb[2] - bb[0])) // 2, (LABEL_H - (bb[3] - bb[1])) // 2 - 1), label, fill=FG, font=FONT_SM)
    canvas.paste(img, (0, LABEL_H))
    draw.rectangle((0, LABEL_H, size[0] - 1, size[1] + LABEL_H - 1), outline=BORDER)
    return canvas


def make_case_cell(sample_dir: Path, title: str | None, box, show_title: bool = True):
    pred = load_rgb(sample_dir / "I_pred.png")
    ref = load_rgb(sample_dir / "I_ref.png")
    gt = load_rgb(sample_dir / "I_gt.png")
    with open(sample_dir / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)

    full_pred = labeled_tile(draw_single_box(pred, box).resize((PANEL_W, PANEL_H), Image.LANCZOS), "I_pred", (PANEL_W, PANEL_H))
    full_ref = labeled_tile(draw_single_box(ref, box).resize((PANEL_W, PANEL_H), Image.LANCZOS), "I_ref", (PANEL_W, PANEL_H))
    full_gt = labeled_tile(draw_single_box(gt, box).resize((PANEL_W, PANEL_H), Image.LANCZOS), "I_gt", (PANEL_W, PANEL_H))
    zoom_pred = labeled_tile(crop_box(pred, box, (PANEL_W, PANEL_H)), "Zoom pred", (PANEL_W, PANEL_H))
    zoom_ref = labeled_tile(crop_box(ref, box, (PANEL_W, PANEL_H)), "Zoom ref", (PANEL_W, PANEL_H))
    zoom_gt = labeled_tile(crop_box(gt, box, (PANEL_W, PANEL_H)), "Zoom gt", (PANEL_W, PANEL_H))

    tiles = [full_pred, full_ref, full_gt, zoom_pred, zoom_ref, zoom_gt]
    tile_h = PANEL_H + LABEL_H
    cell_w = 3 * PANEL_W + 4 * PAD
    header_h = CELL_TITLE_H if show_title else 0
    cell_h = header_h + 2 * tile_h + 3 * PAD
    canvas = Image.new("RGB", (cell_w, cell_h), BG)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, cell_w - 1, cell_h - 1), outline=BORDER)
    if show_title and title:
        draw.rectangle((0, 0, cell_w - 1, CELL_TITLE_H - 1), fill=SOFT_BG, outline=BORDER)
        title_text = f"{title}  edit_gain={metrics['edit_gain']:.4f}"
        bb = draw.textbbox((0, 0), title_text, font=FONT)
        draw.text(((cell_w - (bb[2] - bb[0])) // 2, (CELL_TITLE_H - (bb[3] - bb[1])) // 2 - 1), title_text, fill=FG, font=FONT)
    for idx, tile in enumerate(tiles):
        row = idx // 3
        col = idx % 3
        x = PAD + col * (PANEL_W + PAD)
        y = header_h + PAD + row * (tile_h + PAD)
        canvas.paste(tile, (x, y))
    return canvas


def save_single_case(sample_dir: Path, title: str, dataset_name: str, sample_id: int, output_name: str):
    pred = load_rgb(sample_dir / "I_pred.png")
    ref = load_rgb(sample_dir / "I_ref.png")
    gt = load_rgb(sample_dir / "I_gt.png")
    box = CASE_OVERRIDES.get((dataset_name, sample_id)) or auto_box(pred, ref, gt)
    canvas = make_case_cell(sample_dir, title, box, show_title=False)
    canvas.save(FIG_DIR / output_name)


def make_failure_case(sample_dir: Path, title: str, box, output_name: str):
    pred = load_rgb(sample_dir / "I_pred.png")
    ref = load_rgb(sample_dir / "I_ref.png")
    gt = load_rgb(sample_dir / "I_gt.png")
    roi = load_rgb(sample_dir / "roi_mask.png")
    target = load_rgb(sample_dir / "edit_target.png")
    delta = load_rgb(sample_dir / "delta_abs.png")

    tiles = [
        labeled_tile(draw_single_box(pred, box).resize((PANEL_W, PANEL_H), Image.LANCZOS), "I_pred", (PANEL_W, PANEL_H)),
        labeled_tile(draw_single_box(ref, box).resize((PANEL_W, PANEL_H), Image.LANCZOS), "I_ref", (PANEL_W, PANEL_H)),
        labeled_tile(draw_single_box(gt, box).resize((PANEL_W, PANEL_H), Image.LANCZOS), "I_gt", (PANEL_W, PANEL_H)),
        labeled_tile(draw_single_box(roi, box).resize((PANEL_W, PANEL_H), Image.LANCZOS), "roi_mask", (PANEL_W, PANEL_H)),
        labeled_tile(crop_box(pred, box, (PANEL_W, PANEL_H)), "Zoom pred", (PANEL_W, PANEL_H)),
        labeled_tile(crop_box(ref, box, (PANEL_W, PANEL_H)), "Zoom ref", (PANEL_W, PANEL_H)),
        labeled_tile(draw_single_box(target, box).resize((PANEL_W, PANEL_H), Image.LANCZOS), "edit_target", (PANEL_W, PANEL_H)),
        labeled_tile(draw_single_box(delta, box).resize((PANEL_W, PANEL_H), Image.LANCZOS), "delta_abs", (PANEL_W, PANEL_H)),
    ]
    cell_w = 4 * PANEL_W + 5 * PAD
    tile_h = PANEL_H + LABEL_H
    cell_h = CELL_TITLE_H + 2 * tile_h + 3 * PAD
    canvas = Image.new("RGB", (cell_w, cell_h), BG)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, cell_w - 1, cell_h - 1), outline=BORDER)
    draw.rectangle((0, 0, cell_w - 1, CELL_TITLE_H - 1), fill=SOFT_BG, outline=BORDER)
    bb = draw.textbbox((0, 0), title, font=FONT)
    draw.text(((cell_w - (bb[2] - bb[0])) // 2, (CELL_TITLE_H - (bb[3] - bb[1])) // 2 - 1), title, fill=FG, font=FONT)
    for idx, tile in enumerate(tiles):
        row = idx // 4
        col = idx % 4
        x = PAD + col * (PANEL_W + PAD)
        y = CELL_TITLE_H + PAD + row * (tile_h + PAD)
        canvas.paste(tile, (x, y))
    canvas.save(FIG_DIR / output_name)


def make_sheet(title: str | None, dataset_name: str, entries, output_name: str, cols: int, show_sheet_title: bool = True, show_case_title: bool = True):
    cells = []
    for example_title, sample_dir, sample_id in entries:
        pred = load_rgb(sample_dir / "I_pred.png")
        ref = load_rgb(sample_dir / "I_ref.png")
        gt = load_rgb(sample_dir / "I_gt.png")
        box = CASE_OVERRIDES.get((dataset_name, sample_id)) or auto_box(pred, ref, gt)
        cells.append(make_case_cell(sample_dir, example_title, box, show_title=show_case_title))
    cell_w = max(c.size[0] for c in cells)
    cell_h = max(c.size[1] for c in cells)
    rows = math.ceil(len(cells) / cols)
    title_h = 56 if show_sheet_title and title else 0
    canvas = Image.new("RGB", (cols * cell_w + (cols + 1) * PAD, rows * cell_h + (rows + 1) * PAD + title_h), BG)
    draw = ImageDraw.Draw(canvas)
    if show_sheet_title and title:
        bb = draw.textbbox((0, 0), title, font=FONT_LG)
        draw.text(((canvas.size[0] - (bb[2] - bb[0])) // 2, 18), title, fill=FG, font=FONT_LG)
    y0 = title_h
    for idx, cell in enumerate(cells):
        row = idx // cols
        col = idx % cols
        x = PAD + col * (cell_w + PAD)
        y = y0 + PAD + row * (cell_h + PAD)
        canvas.paste(cell, (x, y))
    canvas.save(FIG_DIR / output_name)


def make_simple_grid(sample_dir: Path, items, labels, output_name: str, cols: int, title: str | None = None):
    panels = [labeled_tile(load_rgb(sample_dir / item).resize((PANEL_W, PANEL_H), Image.LANCZOS), label, (PANEL_W, PANEL_H)) for item, label in zip(items, labels)]
    cell_w = PANEL_W
    cell_h = PANEL_H + LABEL_H
    rows = math.ceil(len(panels) / cols)
    title_h = 52 if title else 0
    canvas = Image.new("RGB", (cols * cell_w + (cols + 1) * PAD, rows * cell_h + (rows + 1) * PAD + title_h), BG)
    draw = ImageDraw.Draw(canvas)
    if title:
        bb = draw.textbbox((0, 0), title, font=FONT_LG)
        draw.text(((canvas.size[0] - (bb[2] - bb[0])) // 2, 16), title, fill=FG, font=FONT_LG)
    for idx, panel in enumerate(panels):
        row = idx // cols
        col = idx % cols
        x = PAD + col * (cell_w + PAD)
        y = title_h + PAD + row * (cell_h + PAD)
        canvas.paste(panel, (x, y))
    canvas.save(FIG_DIR / output_name)


def make_error_case():
    sample_dir = OUT_01 / "sample_000342"
    pred = load_rgb(sample_dir / "I_pred.png")
    gt = load_rgb(sample_dir / "I_gt.png")
    ref = load_rgb(sample_dir / "I_ref.png")
    box = auto_box(pred, ref, gt)
    items = [
        draw_single_box(pred, box).resize((PANEL_W, PANEL_H), Image.LANCZOS),
        draw_single_box(gt, box).resize((PANEL_W, PANEL_H), Image.LANCZOS),
        load_rgb(sample_dir / "delta_abs.png").resize((PANEL_W, PANEL_H), Image.LANCZOS),
        load_rgb(sample_dir / "edit_target.png").resize((PANEL_W, PANEL_H), Image.LANCZOS),
    ]
    labels = ["I_pred", "I_gt", "delta_abs", "edit_target"]
    panels = [labeled_tile(item, label, (PANEL_W, PANEL_H)) for item, label in zip(items, labels)]
    title_h = 0
    cols = 2
    rows = 2
    cell_h = PANEL_H + LABEL_H
    canvas = Image.new("RGB", (cols * PANEL_W + (cols + 1) * PAD, rows * cell_h + (rows + 1) * PAD + title_h), BG)
    draw = ImageDraw.Draw(canvas)
    for idx, panel in enumerate(panels):
        row = idx // cols
        col = idx % cols
        x = PAD + col * (PANEL_W + PAD)
        y = title_h + PAD + row * (cell_h + PAD)
        canvas.paste(panel, (x, y))
    canvas.save(FIG_DIR / "sample272_error_case.png")


def make_pipeline_fig():
    width, height = 1800, 430
    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)
    title = "Local detail compensation pipeline"
    bb = draw.textbbox((0, 0), title, font=FONT_LG)
    draw.text(((width - (bb[2] - bb[0])) // 2, 24), title, fill=FG, font=FONT_LG)

    boxes = [
        (60, 120, 320, 300, ["Input data", "boundary frames", "disparity + events"]),
        (380, 120, 670, 300, ["Global priors", "line / motion / road", "event response"]),
        (730, 120, 1010, 300, ["ROI scoring", "proposal generation", "region selection"]),
        (1070, 120, 1360, 300, ["Local alignment", "ROI-Align patches", "residual refinement"]),
        (1420, 120, 1740, 300, ["Paste back", "coverage alpha", "final I_ref"]),
    ]

    def rounded_box(box, lines, color):
        x1, y1, x2, y2 = box
        draw.rounded_rectangle((x1, y1, x2, y2), radius=18, fill=(246, 249, 253), outline=color, width=3)
        total_h = 0
        dims = []
        for line in lines:
            bb = draw.textbbox((0, 0), line, font=FONT_MD)
            dims.append(bb)
            total_h += bb[3] - bb[1]
        total_h += 8 * (len(lines) - 1)
        y = y1 + (y2 - y1 - total_h) // 2
        for line, bb in zip(lines, dims):
            w = bb[2] - bb[0]
            h = bb[3] - bb[1]
            draw.text((x1 + (x2 - x1 - w) // 2, y), line, fill=FG, font=FONT_MD)
            y += h + 8

    for box in boxes:
        rounded_box(box[:4], box[4], BLUE)
    for left, right in zip(boxes[:-1], boxes[1:]):
        x1 = left[2] + 10
        y = (left[1] + left[3]) // 2
        x2 = right[0] - 10
        draw.line((x1, y, x2, y), fill=BLUE, width=6)
        draw.polygon([(x2, y), (x2 - 16, y - 10), (x2 - 16, y + 10)], fill=BLUE)
    canvas.save(FIG_DIR / "refinement_pipeline.png")


def make_train_infer_fig():
    width, height = 1800, 760
    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)
    title = "Training and inference workflow"
    bb = draw.textbbox((0, 0), title, font=FONT_LG)
    draw.text(((width - (bb[2] - bb[0])) // 2, 20), title, fill=FG, font=FONT_LG)

    def draw_box(x1, y1, x2, y2, lines, color):
        draw.rounded_rectangle((x1, y1, x2, y2), radius=16, fill=(250, 248, 244), outline=color, width=3)
        total_h = 0
        dims = []
        for line in lines:
            bb = draw.textbbox((0, 0), line, font=FONT_MD)
            dims.append(bb)
            total_h += bb[3] - bb[1]
        total_h += 8 * (len(lines) - 1)
        y = y1 + (y2 - y1 - total_h) // 2
        for line, bb in zip(lines, dims):
            w = bb[2] - bb[0]
            h = bb[3] - bb[1]
            draw.text((x1 + (x2 - x1 - w) // 2, y), line, fill=FG, font=FONT_MD)
            y += h + 8

    draw.text((120, 92), "Training stage", fill=ORANGE, font=FONT_MD)
    train_boxes = [
        (80, 130, 310, 250, ["Data loading", "01 dataset", "cached features"]),
        (360, 130, 620, 250, ["Preprocess", "align / crop", "flip"]),
        (670, 130, 930, 250, ["Forward pass", "ROI proposal", "patch refinement"]),
        (980, 130, 1230, 250, ["Multi-loss", "reconstruction / ROI", "improvement terms"]),
        (1280, 130, 1570, 250, ["Parameter update", "backpropagation", "checkpoint save"]),
    ]
    for box in train_boxes:
        draw_box(*box[:4], box[4], ORANGE)
    for left, right in zip(train_boxes[:-1], train_boxes[1:]):
        x1 = left[2] + 8
        y = (left[1] + left[3]) // 2
        x2 = right[0] - 8
        draw.line((x1, y, x2, y), fill=ORANGE, width=5)
        draw.polygon([(x2, y), (x2 - 14, y - 9), (x2 - 14, y + 9)], fill=ORANGE)

    draw.text((120, 402), "Inference stage", fill=BLUE, font=FONT_MD)
    infer_boxes = [
        (80, 440, 310, 560, ["Load checkpoint", "model.eval()"]),
        (360, 440, 620, 560, ["Whole-image priors", "ROI prediction"]),
        (670, 440, 930, 560, ["Local patch stage", "alignment / fusion", "residual compensation"]),
        (980, 440, 1230, 560, ["Output results", "I_ref and maps"]),
        (1280, 440, 1570, 560, ["Summary", "CSV metrics", "visual cases"]),
    ]
    for box in infer_boxes:
        draw_box(*box[:4], box[4], BLUE)
    for left, right in zip(infer_boxes[:-1], infer_boxes[1:]):
        x1 = left[2] + 8
        y = (left[1] + left[3]) // 2
        x2 = right[0] - 8
        draw.line((x1, y, x2, y), fill=BLUE, width=5)
        draw.polygon([(x2, y), (x2 - 14, y - 9), (x2 - 14, y + 9)], fill=BLUE)
    canvas.save(FIG_DIR / "train_infer_workflow.png")


def make_curve_fig():
    pattern = re.compile(r"Epoch\s+(\d+)\s+val_loss=([0-9.]+)\s+val_gain=([+\-0-9.eE]+)\s+val_edit_gain=([+\-0-9.eE]+)\s+val_delta_edit=([+\-0-9.eE]+)\s+val_roi_recall=([+\-0-9.eE]+)")
    epochs, edit_vals, roi_vals = [], [], []
    for line in LOG_V13.read_text(encoding="utf-8").splitlines():
        match = pattern.search(line)
        if not match:
            continue
        epochs.append(int(match.group(1)))
        edit_vals.append(float(match.group(4)))
        roi_vals.append(float(match.group(6)))

    width, height = 1600, 900
    left, right, top, bottom = 140, 140, 100, 120
    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)
    title = "Validation curves of v13"
    bb = draw.textbbox((0, 0), title, font=FONT_LG)
    draw.text(((width - (bb[2] - bb[0])) // 2, 26), title, fill=FG, font=FONT_LG)
    x0, y0 = left, height - bottom
    x1, y1 = width - right, top
    draw.line((x0, y0, x1, y0), fill=FG, width=3)
    draw.line((x0, y0, x0, y1), fill=FG, width=3)
    draw.line((x1, y0, x1, y1), fill=FG, width=3)

    e_min, e_max = min(edit_vals), max(edit_vals)
    r_min, r_max = min(roi_vals), max(roi_vals)
    e_pad = (e_max - e_min) * 0.08
    r_pad = (r_max - r_min) * 0.08
    e_min -= e_pad
    e_max += e_pad
    r_min -= r_pad
    r_max += r_pad

    def px(epoch):
        return x0 + (epoch - epochs[0]) * (x1 - x0) / (epochs[-1] - epochs[0])

    def py_left(val):
        return y0 - (val - e_min) * (y0 - y1) / (e_max - e_min)

    def py_right(val):
        return y0 - (val - r_min) * (y0 - y1) / (r_max - r_min)

    for epoch in range(0, 111, 10):
        x = px(epoch)
        draw.line((x, y0, x, y1), fill=(232, 232, 232), width=1)
        text = str(epoch)
        bb = draw.textbbox((0, 0), text, font=FONT_SM)
        draw.text((x - (bb[2] - bb[0]) // 2, y0 + 18), text, fill=FG, font=FONT_SM)

    for idx in range(6):
        e_val = e_min + idx * (e_max - e_min) / 5
        y = py_left(e_val)
        draw.line((x0, y, x1, y), fill=(236, 236, 236), width=1)
        text = f"{e_val:.4f}"
        bb = draw.textbbox((0, 0), text, font=FONT_SM)
        draw.text((x0 - 18 - (bb[2] - bb[0]), y - (bb[3] - bb[1]) // 2), text, fill=ORANGE, font=FONT_SM)
        r_val = r_min + idx * (r_max - r_min) / 5
        text_r = f"{r_val:.3f}"
        bb_r = draw.textbbox((0, 0), text_r, font=FONT_SM)
        draw.text((x1 + 18, y - (bb_r[3] - bb_r[1]) // 2), text_r, fill=BLUE, font=FONT_SM)

    edit_points = [(px(e), py_left(v)) for e, v in zip(epochs, edit_vals)]
    roi_points = [(px(e), py_right(v)) for e, v in zip(epochs, roi_vals)]
    draw.line(edit_points, fill=ORANGE, width=4)
    draw.line(roi_points, fill=BLUE, width=4)
    for point in edit_points[::10]:
        draw.ellipse((point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3), fill=ORANGE)
    for point in roi_points[::10]:
        draw.ellipse((point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3), fill=BLUE)

    legend_x, legend_y = width - 520, 42
    draw.rounded_rectangle((legend_x, legend_y, legend_x + 420, legend_y + 74), radius=12, fill=(248, 248, 248), outline=BORDER)
    draw.line((legend_x + 24, legend_y + 24, legend_x + 84, legend_y + 24), fill=ORANGE, width=4)
    draw.text((legend_x + 100, legend_y + 12), "val_edit_gain", fill=FG, font=FONT_SM)
    draw.line((legend_x + 24, legend_y + 50, legend_x + 84, legend_y + 50), fill=BLUE, width=4)
    draw.text((legend_x + 100, legend_y + 38), "val_roi_recall", fill=FG, font=FONT_SM)
    draw.text((x0 + (x1 - x0) // 2 - 18, height - 72), "Epoch", fill=FG, font=FONT_MD)
    draw.text((26, y1 - 20), "edit_gain", fill=ORANGE, font=FONT_SM)
    draw.text((width - 92, y1 - 20), "roi_recall", fill=BLUE, font=FONT_SM)
    canvas.save(FIG_DIR / "v13_validation_curve.png")


def make_counterexample():
    sample_dir = OUT_01 / "sample_000312"
    pred = load_rgb(sample_dir / "I_pred.png")
    ref = load_rgb(sample_dir / "I_ref.png")
    gt = load_rgb(sample_dir / "I_gt.png")
    box = auto_box(pred, ref, gt)
    canvas = make_case_cell(sample_dir, None, box, show_title=False)
    canvas.save(FIG_DIR / "counterexample_case.png")


def make_failure_cases():
    weak_hit_dir = OUT_01 / "sample_000435"
    weak_hit_box = CASE_OVERRIDES[("01", 435)]
    make_failure_case(
        weak_hit_dir,
        "Case A: Antenna structure is still not repaired",
        weak_hit_box,
        "failure_case_hit.png",
    )

    miss_dir = OUT_01 / "sample_000380"
    miss_box = CASE_OVERRIDES[("01", 380)]
    make_failure_case(
        miss_dir,
        "Case B: Antenna structure remains blurred after refinement",
        miss_box,
        "failure_case_miss.png",
    )


def copy_sevfi_backbone():
    load_rgb(SEVFI_FIG).save(FIG_DIR / "sevfi_backbone.png")


def build_all():
    make_error_case()
    make_simple_grid(
        OUT_01 / "sample_000342",
        ["roi_score.png", "roi_select_score.png", "roi_detail_score.png", "roi_mask.png"],
        ["roi_score", "roi_select_score", "roi_detail_score", "roi_mask"],
        "sample272_roi_case.png",
        cols=2,
    )
    make_simple_grid(
        OUT_01 / "sample_000342",
        ["align_flow0.png", "align_flow1.png", "align_warp0_weight.png", "align_warp1_weight.png", "align_pred_weight.png", "align_syn_weight.png"],
        ["align_flow0", "align_flow1", "warp0_weight", "warp1_weight", "pred_weight", "syn_weight"],
        "sample272_align_case.png",
        cols=3,
    )
    make_curve_fig()
    make_counterexample()
    make_failure_cases()
    save_single_case(OUT_01 / "sample_000021", "Example 1", "01", 21, "case01_example1.png")
    save_single_case(OUT_01 / "sample_000031", "Example 2", "01", 31, "case01_example2.png")
    save_single_case(OUT_01 / "sample_000320", "Example 3", "01", 320, "case01_example3.png")
    save_single_case(OUT_01 / "sample_000342", "Example 4", "01", 342, "case01_example4.png")
    save_single_case(OUT_01 / "sample_000345", "Example 5", "01", 345, "case01_example5.png")
    save_single_case(OUT_01 / "sample_000481", "Example 6", "01", 481, "case01_example6.png")
    save_single_case(OUT_02 / "sample_000001", "Example 7", "02", 1, "case02_example7.png")
    save_single_case(OUT_02 / "sample_000039", "Example 8", "02", 39, "case02_example8.png")
    make_sheet(
        None,
        "01",
        [
            ("Example 1", OUT_01 / "sample_000021", 21),
            ("Example 2", OUT_01 / "sample_000031", 31),
            ("Example 3", OUT_01 / "sample_000320", 320),
            ("Example 4", OUT_01 / "sample_000342", 342),
            ("Example 5", OUT_01 / "sample_000345", 345),
            ("Example 6", OUT_01 / "sample_000481", 481),
        ],
        "selected_cases_01.png",
        cols=2,
        show_sheet_title=False,
        show_case_title=False,
    )
    make_sheet(
        None,
        "02",
        [
            ("Example 7", OUT_02 / "sample_000001", 1),
            ("Example 8", OUT_02 / "sample_000039", 39),
        ],
        "selected_cases_02.png",
        cols=2,
        show_sheet_title=False,
        show_case_title=False,
    )


if __name__ == "__main__":
    build_all()
