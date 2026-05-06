#!/usr/bin/env python3
import argparse
import csv
import json
import math
import multiprocessing as mp
from array import array
from pathlib import Path

from PIL import Image


C1 = 0.01 ** 2
C2 = 0.03 ** 2


def load_rgb_bytes(path: Path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        return image.size, image.tobytes()


def mae_mse_psnr(pred_bytes: bytes, gt_bytes: bytes):
    abs_sum = 0
    sq_sum = 0
    count = len(pred_bytes)
    for pred_value, gt_value in zip(pred_bytes, gt_bytes):
        diff = pred_value - gt_value
        if diff < 0:
            diff = -diff
        abs_sum += diff
        sq_sum += diff * diff

    mae = abs_sum / (count * 255.0)
    mse = sq_sum / (count * 255.0 * 255.0)
    psnr = 100.0 if mse == 0 else 20.0 * math.log10(1.0 / math.sqrt(mse))
    return mae, psnr


def build_integrals(pred_bytes: bytes, gt_bytes: bytes, width: int, height: int, channel: int):
    stride = width + 1
    size = (height + 1) * stride
    integral_pred = array("d", [0.0]) * size
    integral_gt = array("d", [0.0]) * size
    integral_pred2 = array("d", [0.0]) * size
    integral_gt2 = array("d", [0.0]) * size
    integral_cross = array("d", [0.0]) * size

    for row in range(height):
        row_prev = row * stride
        row_curr = (row + 1) * stride
        pixel_offset = row * width * 3 + channel
        for col in range(width):
            pred_value = pred_bytes[pixel_offset] / 255.0
            gt_value = gt_bytes[pixel_offset] / 255.0

            idx = row_curr + col + 1
            left = idx - 1
            up = row_prev + col + 1
            up_left = row_prev + col

            integral_pred[idx] = integral_pred[left] + integral_pred[up] - integral_pred[up_left] + pred_value
            integral_gt[idx] = integral_gt[left] + integral_gt[up] - integral_gt[up_left] + gt_value

            pred_sq = pred_value * pred_value
            gt_sq = gt_value * gt_value
            cross = pred_value * gt_value

            integral_pred2[idx] = integral_pred2[left] + integral_pred2[up] - integral_pred2[up_left] + pred_sq
            integral_gt2[idx] = integral_gt2[left] + integral_gt2[up] - integral_gt2[up_left] + gt_sq
            integral_cross[idx] = integral_cross[left] + integral_cross[up] - integral_cross[up_left] + cross

            pixel_offset += 3

    return integral_pred, integral_gt, integral_pred2, integral_gt2, integral_cross


def rect_sum(integral: array, stride: int, x0: int, y0: int, x1: int, y1: int):
    a = y0 * stride + x0
    b = y0 * stride + x1
    c = y1 * stride + x0
    d = y1 * stride + x1
    return integral[d] - integral[b] - integral[c] + integral[a]


def ssim_rgb(pred_bytes: bytes, gt_bytes: bytes, width: int, height: int):
    stride = width + 1
    total = 0.0
    area = 9.0
    valid_count = (width - 2) * (height - 2) * 3

    for channel in range(3):
        integral_pred, integral_gt, integral_pred2, integral_gt2, integral_cross = build_integrals(
            pred_bytes, gt_bytes, width, height, channel
        )

        for y in range(height - 2):
            y1 = y + 3
            for x in range(width - 2):
                x1 = x + 3

                sum_pred = rect_sum(integral_pred, stride, x, y, x1, y1)
                sum_gt = rect_sum(integral_gt, stride, x, y, x1, y1)
                sum_pred2 = rect_sum(integral_pred2, stride, x, y, x1, y1)
                sum_gt2 = rect_sum(integral_gt2, stride, x, y, x1, y1)
                sum_cross = rect_sum(integral_cross, stride, x, y, x1, y1)

                mu_pred = sum_pred / area
                mu_gt = sum_gt / area
                sigma_pred = sum_pred2 / area - mu_pred * mu_pred
                sigma_gt = sum_gt2 / area - mu_gt * mu_gt
                sigma_cross = sum_cross / area - mu_pred * mu_gt

                numerator = (2.0 * mu_pred * mu_gt + C1) * (2.0 * sigma_cross + C2)
                denominator = (mu_pred * mu_pred + mu_gt * mu_gt + C1) * (sigma_pred + sigma_gt + C2) + 1e-8
                total += numerator / denominator

    return total / valid_count


def compute_sample(sample_dir: Path):
    sample_idx = int(sample_dir.name.split("_")[-1])
    gt_size, gt_bytes = load_rgb_bytes(sample_dir / "I_gt.png")
    pred_size, pred_bytes = load_rgb_bytes(sample_dir / "I_pred.png")
    ref_size, ref_bytes = load_rgb_bytes(sample_dir / "I_ref.png")

    if gt_size != pred_size or gt_size != ref_size:
        raise ValueError(f"Image size mismatch in {sample_dir}")

    width, height = gt_size
    mae_pred, psnr_pred = mae_mse_psnr(pred_bytes, gt_bytes)
    mae_ref, psnr_ref = mae_mse_psnr(ref_bytes, gt_bytes)
    ssim_pred = ssim_rgb(pred_bytes, gt_bytes, width, height)
    ssim_ref = ssim_rgb(ref_bytes, gt_bytes, width, height)

    return {
        "sample_idx": sample_idx,
        "mae_pred": mae_pred,
        "mae_ref": mae_ref,
        "mae_gain": mae_pred - mae_ref,
        "psnr_pred": psnr_pred,
        "psnr_ref": psnr_ref,
        "psnr_gain": psnr_ref - psnr_pred,
        "ssim_pred": ssim_pred,
        "ssim_ref": ssim_ref,
        "ssim_gain": ssim_ref - ssim_pred,
    }


def mean(rows, key: str):
    return sum(row[key] for row in rows) / len(rows)


def main():
    parser = argparse.ArgumentParser(description="Compute full-image MAE, PSNR, and SSIM for saved refinement outputs.")
    parser.add_argument("--root", type=Path, required=True, help="Output directory that contains sample_xxxxxx folders.")
    parser.add_argument("--start-idx", type=int, required=True, help="Inclusive start sample index.")
    parser.add_argument("--end-idx", type=int, required=True, help="Inclusive end sample index.")
    parser.add_argument("--workers", type=int, default=max(1, min(8, mp.cpu_count() or 1)))
    parser.add_argument("--csv-out", type=Path, help="Optional per-sample CSV output path.")
    parser.add_argument("--json-out", type=Path, help="Optional summary JSON output path.")
    args = parser.parse_args()

    sample_dirs = [
        path for path in sorted(args.root.glob("sample_*"))
        if path.is_dir() and args.start_idx <= int(path.name.split("_")[-1]) <= args.end_idx
    ]
    if not sample_dirs:
        raise SystemExit("No sample directories matched the requested index range.")

    with mp.Pool(processes=args.workers) as pool:
        rows = sorted(pool.map(compute_sample, sample_dirs), key=lambda row: row["sample_idx"])

    summary = {
        "sample_count": len(rows),
        "sample_start": rows[0]["sample_idx"],
        "sample_end": rows[-1]["sample_idx"],
        "mae_pred": mean(rows, "mae_pred"),
        "mae_ref": mean(rows, "mae_ref"),
        "mae_gain": mean(rows, "mae_gain"),
        "psnr_pred": mean(rows, "psnr_pred"),
        "psnr_ref": mean(rows, "psnr_ref"),
        "psnr_gain": mean(rows, "psnr_gain"),
        "ssim_pred": mean(rows, "ssim_pred"),
        "ssim_ref": mean(rows, "ssim_ref"),
        "ssim_gain": mean(rows, "ssim_gain"),
    }

    if args.csv_out:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with args.json_out.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
