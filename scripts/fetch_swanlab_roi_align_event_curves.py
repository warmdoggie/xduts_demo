import csv
import io
import math
import os
import sys
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
GEN_DIR = ROOT / "generated"

PROJECT_PATH = "wangxinyuexlin/SEVFI-Refinement"
PRE_RUN_PATH = f"{PROJECT_PATH}/4mbz9qtzvyo62vueb5qem"
PRE_RUN_NAME = "roi_align_event_v13"
CONTINUE_RUN_PATH = f"{PROJECT_PATH}/6lo2sdexi4yz13pe15wwl"
CONTINUE_RUN_NAME = "roi_align_event_v13_continue110"
METRICS = ["val/loss", "val/gain"]
PRE_RUN_POINTS = 10
CONTINUE_START_EPOCH = 11
DISPLAY_NAMES = {
    "val/loss": "train/loss",
    "val/gain": "train/gain",
}


def load_font(size):
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/times.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_SM = load_font(20)
FONT = load_font(24)
FONT_MD = load_font(30)
FONT_LG = load_font(38)

BG = (255, 255, 255)
FG = (20, 20, 20)
GRID = (226, 226, 226)
BLUE = (39, 92, 170)
ORANGE = (201, 107, 35)


def get_swanlab_api():
    api_key = os.environ.get("SWANLAB_API_KEY")
    if not api_key:
        raise RuntimeError("Set SWANLAB_API_KEY before running this script.")

    old_stderr = sys.stderr
    try:
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            sys.stderr = devnull
            import swanlab
    finally:
        sys.stderr = old_stderr

    api = swanlab.Api(api_key=api_key)
    return api


def metric_csv_url(run, key):
    resp = run._client.get(f"/experiment/{run.id}/column/csv", params={"key": key})
    payload = resp[0] if isinstance(resp, tuple) else resp
    url = payload[0].get("url", "") if isinstance(payload, list) else payload.get("url", "")
    if not url:
        raise RuntimeError(f"Failed to get CSV URL for metric {key}")
    return url


def read_metric_csv(url, key):
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    rows = list(csv.DictReader(io.StringIO(response.text)))
    if not rows:
        return []

    value_columns = [name for name in rows[0].keys() if name not in {"step"} and not name.endswith("_timestamp")]
    if not value_columns:
        raise RuntimeError(f"No value column found for metric {key}")
    value_column = value_columns[0]

    points = []
    for row in rows:
        step = row.get("step")
        value = row.get(value_column)
        if step in (None, "") or value in (None, ""):
            continue
        points.append((int(float(step)), float(value)))
    return points


def write_merged_csv(metric_points):
    epoch_values = {}
    for key, points in metric_points.items():
        for epoch, step, value in points:
            epoch_values.setdefault(epoch, {"step": step})[key] = value
    epochs = sorted(epoch_values)
    output = GEN_DIR / "swanlab_roi_align_event_v13_continue110_train_metrics.csv"
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "step", "train_loss", "train_gain"])
        for epoch in epochs:
            row = epoch_values[epoch]
            writer.writerow([epoch, row.get("step", ""), row.get("val/loss", ""), row.get("val/gain", "")])
    return output


def nice_ticks(v_min, v_max, count=6):
    if math.isclose(v_min, v_max):
        pad = abs(v_min) * 0.1 or 1.0
        v_min -= pad
        v_max += pad
    span = v_max - v_min
    raw = span / max(1, count - 1)
    exponent = math.floor(math.log10(raw))
    base = raw / (10**exponent)
    if base <= 1:
        nice_base = 1
    elif base <= 2:
        nice_base = 2
    elif base <= 5:
        nice_base = 5
    else:
        nice_base = 10
    step = nice_base * (10**exponent)
    start = math.floor(v_min / step) * step
    ticks = []
    value = start
    while value <= v_max + step * 0.5:
        if value >= v_min - step * 0.5:
            ticks.append(value)
        value += step
    return ticks


def draw_curve(points, metric_key, output_name, color):
    width, height = 1500, 860
    left, right, top, bottom = 150, 70, 110, 130
    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)

    display_name = DISPLAY_NAMES.get(metric_key, metric_key)
    title = f"v13 {display_name}"
    title_box = draw.textbbox((0, 0), title, font=FONT_LG)
    draw.text(((width - (title_box[2] - title_box[0])) // 2, 32), title, fill=FG, font=FONT_LG)

    epoch_points = [(epoch, value) for epoch, _, value in points]
    xs = [p[0] for p in epoch_points]
    ys = [p[1] for p in epoch_points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    y_pad = (y_max - y_min) * 0.08 or abs(y_min) * 0.08 or 1.0
    y_min -= y_pad
    y_max += y_pad

    x0, y0 = left, height - bottom
    x1, y1 = width - right, top
    draw.line((x0, y0, x1, y0), fill=FG, width=3)
    draw.line((x0, y0, x0, y1), fill=FG, width=3)

    def px(epoch):
        return x0 + (epoch - x_min) * (x1 - x0) / (x_max - x_min)

    def py(value):
        return y0 - (value - y_min) * (y0 - y1) / (y_max - y_min)

    x_ticks = [x_min + i * (x_max - x_min) / 5 for i in range(6)]
    for tick in x_ticks:
        x = px(tick)
        draw.line((x, y0, x, y1), fill=GRID, width=1)
        label = f"{int(round(tick))}"
        box = draw.textbbox((0, 0), label, font=FONT_SM)
        draw.text((x - (box[2] - box[0]) / 2, y0 + 20), label, fill=FG, font=FONT_SM)

    for tick in nice_ticks(y_min, y_max):
        y = py(tick)
        draw.line((x0, y, x1, y), fill=GRID, width=1)
        label = f"{tick:.6f}" if abs(tick) < 0.01 else f"{tick:.4f}"
        box = draw.textbbox((0, 0), label, font=FONT_SM)
        draw.text((x0 - 18 - (box[2] - box[0]), y - (box[3] - box[1]) / 2), label, fill=FG, font=FONT_SM)

    curve = [(px(epoch), py(value)) for epoch, value in epoch_points]
    draw.line(curve, fill=color, width=5)
    for x, y in curve:
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)

    best_idx = min(range(len(points)), key=lambda i: points[i][2]) if metric_key == "val/loss" else max(range(len(points)), key=lambda i: points[i][2])
    best_epoch, _, best_value = points[best_idx]
    bx, by = px(best_epoch), py(best_value)
    draw.ellipse((bx - 8, by - 8, bx + 8, by + 8), outline=FG, width=3)
    annotation = f"best epoch={best_epoch}, value={best_value:.6f}"
    draw.text((x0 + 20, y1 + 20), annotation, fill=color, font=FONT)

    axis = "epoch"
    box = draw.textbbox((0, 0), axis, font=FONT_MD)
    draw.text((x0 + (x1 - x0 - (box[2] - box[0])) / 2, height - 76), axis, fill=FG, font=FONT_MD)
    draw.text((28, y1 - 50), display_name, fill=color, font=FONT)

    canvas.save(FIG_DIR / output_name)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    GEN_DIR.mkdir(parents=True, exist_ok=True)

    api = get_swanlab_api()
    pre_run = api.run(path=PRE_RUN_PATH)
    continue_run = api.run(path=CONTINUE_RUN_PATH)
    if pre_run.name != PRE_RUN_NAME:
        raise RuntimeError(f"Unexpected pre-run name: {pre_run.name}")
    if continue_run.name != CONTINUE_RUN_NAME:
        raise RuntimeError(f"Unexpected continue-run name: {continue_run.name}")

    metric_points = {}
    for key in METRICS:
        pre_url = metric_csv_url(pre_run, key)
        continue_url = metric_csv_url(continue_run, key)
        pre_points = read_metric_csv(pre_url, key)[:PRE_RUN_POINTS]
        continue_points = read_metric_csv(continue_url, key)
        points = []
        points.extend((epoch, step, value) for epoch, (step, value) in enumerate(pre_points))
        points.extend((epoch, step, value) for epoch, (step, value) in enumerate(continue_points, start=CONTINUE_START_EPOCH))
        if not points:
            raise RuntimeError(f"No data points found for metric {key}")
        metric_points[key] = points

    csv_path = write_merged_csv(metric_points)
    draw_curve(metric_points["val/loss"], "val/loss", "swanlab_roi_align_event_v13_continue110_train_loss.png", BLUE)
    draw_curve(metric_points["val/gain"], "val/gain", "swanlab_roi_align_event_v13_continue110_train_gain.png", ORANGE)

    print(f"pre-run: {pre_run.name} ({pre_run.id})")
    print(f"continue-run: {continue_run.name} ({continue_run.id})")
    print(f"csv: {csv_path}")
    print(f"train/loss points: {len(metric_points['val/loss'])}")
    print(f"train/gain points: {len(metric_points['val/gain'])}")
    print(f"figures: {FIG_DIR / 'swanlab_roi_align_event_v13_continue110_train_loss.png'}")
    print(f"figures: {FIG_DIR / 'swanlab_roi_align_event_v13_continue110_train_gain.png'}")


if __name__ == "__main__":
    main()
