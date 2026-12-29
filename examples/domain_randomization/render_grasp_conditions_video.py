"""Render visual grasping condition movie sequences for HSR gripper verification.

Runs all 12 key grasping conditions (combining ``verify_grasp_dr.py`` ablations
and Issue #22 / ``test_gripper_controller.py`` gripper torque-limit tests) in
parallel with ``split_envs=True`` isolated camera rendering, streaming directly
to H.264 MP4 encoders via ``ffmpeg``:

- ``grasp_conditions_grid.mp4``: 4x3 synchronized grid (1920x1152) with live HUD
- ``grasp_conditions_sequence.mp4``: sequential dual-view clips (1280x640,
  Wide View + Gripper Close-Up) for all 12 conditions
- ``grasp_conditions_summary.png``: final frozen 4x3 grid frame
- ``grasp_conditions_sequence_sample.png``: 2x2 montage of 4 representative
  dual-view final frames
- ``grasp_conditions_report.json``: structured per-condition metrics and metadata

Example:
    PYTHONPATH=src .venv/bin/python examples/domain_randomization/render_grasp_conditions_video.py \
        --output-dir results/grasp_conditions
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import genesis as gs

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

URDF_PATH = REPO_ROOT / "data" / "urdf" / "hsrb4s.urdf"
MODELS_DIR = REPO_ROOT / "data" / "tmc_wrs_gazebo" / "tmc_wrs_gazebo_worlds" / "models"

PRE_GRASP_HEIGHT = 0.15
GRASP_OFFSET_Z = 0.02
LIFT_HEIGHT = 0.30
LIFT_THRESHOLD = 0.05
HAND_QUAT = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

GRID_COLS = 4
GRID_ROWS = 3
TILE_W = 480
TILE_H = 360
GRID_BANNER_H = 72
GRID_W = GRID_COLS * TILE_W  # 1920
GRID_H = GRID_BANNER_H + GRID_ROWS * TILE_H  # 1152

SEQ_PANEL_W = 640
SEQ_PANEL_H = 480
SEQ_HEADER_H = 80
SEQ_FOOTER_H = 80
SEQ_W = SEQ_PANEL_W * 2  # 1280
SEQ_H = SEQ_HEADER_H + SEQ_PANEL_H + SEQ_FOOTER_H  # 640

GRID_FREEZE_FRAMES = 30
SEQ_FREEZE_FRAMES = 25

FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)

# Palette (RGB)
COL_BG = (18, 22, 30)
COL_PANEL_DIV = (58, 66, 82)
COL_TEXT = (242, 245, 250)
COL_MUTED = (182, 192, 208)
COL_LIFTED = (46, 204, 113)
COL_DROPPED = (231, 76, 60)
COL_SAT = (245, 166, 35)
COL_PROGRESS_BG = (42, 49, 64)
COL_PROGRESS_FG = (88, 166, 255)
COL_RUNNING = (74, 96, 128)

PHASE_COLORS = {
    "APPROACH": (59, 130, 246),
    "DESCEND": (99, 102, 241),
    "GRASP": (234, 179, 8),
    "LIFT": (16, 185, 129),
    "HOLD": (20, 184, 166),
}


@dataclass(frozen=True)
class GraspCondition:
    cid: str
    short_label: str
    subtitle: str
    mass_kg: float
    obj_fric: float
    finger_fric: float
    arm_kp_scale: float
    effort_n: float
    motor_flim_scale: float
    spring_flim_scale: float
    expected_lifted: bool


CONDITIONS: tuple[GraspCondition, ...] = (
    GraspCondition("01_nominal", "Nominal (0.10kg)", "m=0.10kg f=1/1 eff=8N", 0.10, 1.0, 1.0, 1.0, 8.0, 1.0, 1.0, True),
    GraspCondition("02_light", "Light (0.05kg)", "m=0.05kg f=1/1 eff=8N", 0.05, 1.0, 1.0, 1.0, 8.0, 1.0, 1.0, True),
    GraspCondition("03_heavy", "Heavy (1.50kg)", "m=1.50kg f=1/1 eff=8N", 1.50, 1.0, 1.0, 1.0, 8.0, 1.0, 1.0, True),
    GraspCondition("04_coupled_high_f", "High Friction (2.0x)", "m=0.50kg f=2.0/2.0 eff=8N", 0.50, 2.0, 2.0, 1.0, 8.0, 1.0, 1.0, True),
    GraspCondition("05_obj_only_low_f", "Obj-Only Low Fric", "m=0.30kg f=0.02/1.0 eff=8N", 0.30, 0.02, 1.0, 1.0, 8.0, 1.0, 1.0, True),
    GraspCondition("06_coupled_low_f", "Coupled Low Fric", "m=0.30kg f=0.02/0.02 eff=8N", 0.30, 0.02, 0.02, 1.0, 8.0, 1.0, 1.0, False),
    GraspCondition("07_weak_arm_kp", "Weak Arm Kp (0.1x)", "m=1.00kg kp=0.10x eff=8N", 1.00, 1.0, 1.0, 0.10, 8.0, 1.0, 1.0, False),
    GraspCondition("08_low_effort_3N", "Low Effort (3.0N)", "m=0.20kg f=1/1 eff=3N", 0.20, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0, True),
    GraspCondition("09_nominal_0.8kg", "Nominal 0.8kg (Base)", "m=0.80kg mlim=2.0 slim=7.0", 0.80, 1.0, 1.0, 1.0, 8.0, 1.0, 1.0, True),
    GraspCondition("10_weak_motor_0.20x", "Weak Motor (0.20x)", "m=0.80kg mlim=0.40Nm", 0.80, 1.0, 1.0, 1.0, 8.0, 0.20, 1.0, False),
    GraspCondition("11_weak_motor_0.02x", "Weak Motor (0.02x)", "m=0.80kg mlim=0.04Nm", 0.80, 1.0, 1.0, 1.0, 8.0, 0.02, 1.0, False),
    GraspCondition("12_weak_spring_0.02x", "Weak Spring (0.02x)", "m=0.80kg slim=0.14Nm", 0.80, 1.0, 1.0, 1.0, 8.0, 1.0, 0.02, False),
)

SAMPLE_IDS = (
    "09_nominal_0.8kg",
    "10_weak_motor_0.20x",
    "12_weak_spring_0.02x",
    "06_coupled_low_f",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render visual movie sequences for 12 HSR grasp conditions.")
    parser.add_argument("--output-dir", type=str, default="results/grasp_conditions")
    parser.add_argument("--object", type=str, default="ycb_061_foam_brick")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--only-grid", action="store_true", help="Only render the 4x3 grid video.")
    parser.add_argument("--only-sequence", action="store_true", help="Only render the sequential dual-view video.")
    return parser.parse_args()


def _dof_idx(entity, name: str) -> int:
    dofs = entity.get_joint(name).dofs_idx_local
    return int(dofs[0]) if isinstance(dofs, (list, tuple)) else int(dofs)


def _link_idx(entity, name: str) -> int:
    return int(entity.get_link(name).idx_local)


def _load_fonts() -> dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    sizes = (24, 20, 18, 15, 13, 12, 11)
    font_path = next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
    fonts: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
    for s in sizes:
        if font_path is not None:
            try:
                fonts[s] = ImageFont.truetype(font_path, s)
                continue
            except OSError:
                pass
        fonts[s] = ImageFont.load_default()
    return fonts


class _FFmpegWriter:
    """Streams raw uint8 RGB frames into an H.264 yuv420p MP4 via ffmpeg stdin."""

    def __init__(self, path: Path, width: int, height: int, fps: int, crf: int = 20) -> None:
        self.path = path
        self.width = width
        self.height = height
        self.fps = fps
        self.frames = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{width}x{height}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(crf),
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            str(path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame_rgb: np.ndarray) -> None:
        if frame_rgb.shape != (self.height, self.width, 3) or frame_rgb.dtype != np.uint8:
            raise ValueError(
                f"Expected frame {(self.height, self.width, 3)} uint8, got {frame_rgb.shape} {frame_rgb.dtype}"
            )
        assert self._proc.stdin is not None
        self._proc.stdin.write(np.ascontiguousarray(frame_rgb).tobytes())
        self.frames += 1

    def close(self) -> None:
        if self._proc.stdin is not None:
            self._proc.stdin.close()
        stderr = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
        rc = self._proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (exit {rc}) for {self.path}:\n{stderr}")


def _to_rgb_batch(render_out) -> np.ndarray:
    arr = render_out[0]
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 3:
        arr = arr[None]
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr)


def _draw_pill(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font, bg_color, fg_color=(255, 255, 255), pad_x: int = 10, pad_y: int = 4) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x0, y0 = xy
    x1 = x0 + tw + 2 * pad_x
    y1 = y0 + th + 2 * pad_y
    draw.rounded_rectangle([x0, y0, x1, y1], radius=6, fill=bg_color)
    draw.text((x0 + pad_x - bbox[0], y0 + pad_y - bbox[1]), text, font=font, fill=fg_color)
    return x1


def _text_w(draw: ImageDraw.ImageDraw, text: str, font) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0]


def _compose_grid_frame(
    wide_batch: np.ndarray,
    dz: np.ndarray,
    m_cf: np.ndarray,
    s_pos: np.ndarray,
    s_cf: np.ndarray,
    meas_f: np.ndarray,
    motor_lim: np.ndarray,
    spring_lim: np.ndarray,
    phase: str,
    sim_time: float,
    progress: float,
    fonts: dict,
    obj_name: str,
) -> np.ndarray:
    canvas = Image.new("RGB", (GRID_W, GRID_H), COL_BG)
    draw = ImageDraw.Draw(canvas)

    # Top global banner
    title = f"HSR Grasping Conditions Ablation ({obj_name} — {len(CONDITIONS)} Conditions)"
    draw.text((20, 14), title, font=fonts[24], fill=COL_TEXT)

    # Right side: phase pill + sim time
    t_str = f"t = {sim_time:5.2f} s"
    tw = _text_w(draw, t_str, fonts[20])
    draw.text((GRID_W - tw - 24, 16), t_str, font=fonts[20], fill=COL_TEXT)

    phase_color = PHASE_COLORS.get(phase, COL_RUNNING)
    pw = _text_w(draw, phase, fonts[18]) + 24
    _draw_pill(draw, (GRID_W - tw - 44 - pw, 14), phase, fonts[18], phase_color, pad_x=12, pad_y=4)

    # Progress bar along bottom of banner
    bar_x0, bar_y0, bar_x1, bar_y1 = 20, 56, GRID_W - 20, 64
    draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=4, fill=COL_PROGRESS_BG)
    frac = float(np.clip(progress, 0.0, 1.0))
    if frac > 0.0:
        draw.rounded_rectangle(
            [bar_x0, bar_y0, bar_x0 + max(8, int((bar_x1 - bar_x0) * frac)), bar_y1],
            radius=4,
            fill=COL_PROGRESS_FG,
        )

    is_hold = phase == "HOLD"

    for i, cond in enumerate(CONDITIONS):
        r, c = divmod(i, GRID_COLS)
        tx = c * TILE_W
        ty = GRID_BANNER_H + r * TILE_H

        tile_rgb = cv2.resize(wide_batch[i], (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
        tile_img = Image.fromarray(tile_rgb).convert("RGBA")
        overlay = Image.new("RGBA", (TILE_W, TILE_H), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)

        # Semi-transparent top & bottom bars
        od.rectangle([0, 0, TILE_W, 38], fill=(12, 16, 24, 210))
        od.rectangle([0, TILE_H - 34, TILE_W, TILE_H], fill=(12, 16, 24, 215))

        # Top text: index + label + subtitle
        od.text((8, 2), f"{i + 1:02d}. {cond.short_label}", font=fonts[13], fill=(255, 255, 255, 255))
        od.text((8, 20), cond.subtitle, font=fonts[11], fill=(195, 205, 220, 255))

        # Top-right status badge during HOLD
        lifted = bool(dz[i] > LIFT_THRESHOLD)
        if is_hold:
            b_txt = "LIFTED" if lifted else "DROPPED"
            b_col = (*COL_LIFTED, 245) if lifted else (*COL_DROPPED, 245)
            bw = _text_w(od, b_txt, fonts[12]) + 16
            od.rounded_rectangle([TILE_W - bw - 8, 7, TILE_W - 8, 30], radius=5, fill=b_col)
            od.text((TILE_W - bw, 10), b_txt, font=fonts[12], fill=(255, 255, 255, 255))

        # Bottom telemetry row with color highlight on saturation
        m_val = float(m_cf[i])
        s_avg = float(0.5 * (s_cf[i, 0] + s_cf[i, 1]))
        s_min_abs = float(max(abs(s_cf[i, 0]), abs(s_cf[i, 1])))
        m_sat = abs(m_val) >= 0.95 * float(motor_lim[i])
        s_sat = s_min_abs >= 0.95 * float(spring_lim[i])

        x_cur = 8
        y_bot = TILE_H - 25
        seg1 = f"dz={dz[i]:+.2f}m  |  F={meas_f[i]:.1f}/{cond.effort_n:.0f}N  |  "
        od.text((x_cur, y_bot), seg1, font=fonts[12], fill=(232, 238, 246, 255))
        x_cur += _text_w(od, seg1, fonts[12])

        m_txt = f"m={m_val:+.2f}Nm"
        od.text((x_cur, y_bot), m_txt, font=fonts[12], fill=(*COL_SAT, 255) if m_sat else (232, 238, 246, 255))
        x_cur += _text_w(od, m_txt, fonts[12])

        sep = "  |  "
        od.text((x_cur, y_bot), sep, font=fonts[12], fill=(180, 190, 205, 255))
        x_cur += _text_w(od, sep, fonts[12])

        s_txt = f"s={s_avg:+.2f}Nm"
        od.text((x_cur, y_bot), s_txt, font=fonts[12], fill=(*COL_SAT, 255) if s_sat else (232, 238, 246, 255))

        comp = Image.alpha_composite(tile_img, overlay).convert("RGB")
        cd = ImageDraw.Draw(comp)
        if is_hold:
            border_col = COL_LIFTED if lifted else COL_DROPPED
            cd.rectangle([0, 0, TILE_W - 1, TILE_H - 1], outline=border_col, width=4)
        else:
            cd.rectangle([0, 0, TILE_W - 1, TILE_H - 1], outline=COL_PANEL_DIV, width=1)

        canvas.paste(comp, (tx, ty))

    return np.asarray(canvas, dtype=np.uint8)


def _compose_seq_frame(
    idx: int,
    cond: GraspCondition,
    wide_rgb: np.ndarray,
    close_rgb: np.ndarray,
    dz_val: float,
    m_val: float,
    s_pos_pair: np.ndarray,
    s_cf_pair: np.ndarray,
    meas_val: float,
    m_lim: float,
    s_lim: float,
    phase: str,
    sim_time: float,
    fonts: dict,
) -> np.ndarray:
    canvas = Image.new("RGB", (SEQ_W, SEQ_H), COL_BG)
    draw = ImageDraw.Draw(canvas)

    # Header bar
    head_title = f"[{idx + 1:02d}/{len(CONDITIONS):02d}] {cond.short_label}"
    draw.text((20, 12), head_title, font=fonts[24], fill=COL_TEXT)
    param_line = (
        f"mass={cond.mass_kg:.2f}kg   fric(obj/finger)={cond.obj_fric:.2f}/{cond.finger_fric:.2f}   "
        f"arm_kp={cond.arm_kp_scale:.2f}x   effort={cond.effort_n:.1f}N   "
        f"motor_lim=\u00b1{m_lim:.2f}Nm   spring_lim=\u00b1{s_lim:.2f}Nm"
    )
    draw.text((20, 48), param_line, font=fonts[15], fill=COL_MUTED)

    # Header right: phase pill + sim time
    t_str = f"t = {sim_time:5.2f} s"
    tw = _text_w(draw, t_str, fonts[18])
    draw.text((SEQ_W - tw - 22, 18), t_str, font=fonts[18], fill=COL_TEXT)
    pw = _text_w(draw, phase, fonts[15]) + 22
    _draw_pill(draw, (SEQ_W - tw - 38 - pw, 16), phase, fonts[15], PHASE_COLORS.get(phase, COL_RUNNING), pad_x=11, pad_y=4)

    # Dual views
    left_img = Image.fromarray(wide_rgb).convert("RGBA")
    right_img = Image.fromarray(close_rgb).convert("RGBA")
    for img_rgba, corner_label in ((left_img, "Wide View"), (right_img, "Gripper Close-Up")):
        ov = Image.new("RGBA", img_rgba.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        lw = _text_w(od, corner_label, fonts[13]) + 18
        od.rounded_rectangle([12, 12, 12 + lw, 38], radius=5, fill=(12, 16, 24, 195))
        od.text((21, 16), corner_label, font=fonts[13], fill=(242, 245, 250, 255))
        img_rgba.alpha_composite(ov)

    canvas.paste(left_img.convert("RGB"), (0, SEQ_HEADER_H))
    canvas.paste(right_img.convert("RGB"), (SEQ_PANEL_W, SEQ_HEADER_H))
    draw.line([(SEQ_PANEL_W, SEQ_HEADER_H), (SEQ_PANEL_W, SEQ_HEADER_H + SEQ_PANEL_H - 1)], fill=COL_PANEL_DIV, width=2)
    draw.line([(0, SEQ_HEADER_H), (SEQ_W - 1, SEQ_HEADER_H)], fill=COL_PANEL_DIV, width=1)
    draw.line([(0, SEQ_HEADER_H + SEQ_PANEL_H), (SEQ_W - 1, SEQ_HEADER_H + SEQ_PANEL_H)], fill=COL_PANEL_DIV, width=1)

    # Footer telemetry
    m_sat = abs(m_val) >= 0.95 * m_lim
    s_sat = max(abs(float(s_cf_pair[0])), abs(float(s_cf_pair[1]))) >= 0.95 * s_lim

    y1 = SEQ_HEADER_H + SEQ_PANEL_H + 14
    y2 = y1 + 32

    x = 20
    s_dz = f"Object dz: {dz_val:+.3f} m"
    draw.text((x, y1), s_dz, font=fonts[15], fill=COL_TEXT)
    x += 235

    s_f = f"Measured Force: {meas_val:.2f} / {cond.effort_n:.1f} N"
    draw.text((x, y1), s_f, font=fonts[15], fill=COL_TEXT)
    x += 315

    m_tag = " [CAP]" if m_sat else ""
    s_m = f"Motor Torque: {m_val:+.3f} Nm (lim \u00b1{m_lim:.2f} Nm){m_tag}"
    draw.text((x, y1), s_m, font=fonts[15], fill=COL_SAT if m_sat else COL_TEXT)

    x2 = 20
    s_sp = f"Spring Deflection (L,R): ({float(s_pos_pair[0]):+.4f}, {float(s_pos_pair[1]):+.4f}) rad"
    draw.text((x2, y2), s_sp, font=fonts[15], fill=COL_MUTED)
    x2 += 550

    s_tag = " [CAP]" if s_sat else ""
    s_st = f"Spring Torque (L,R): ({float(s_cf_pair[0]):+.2f}, {float(s_cf_pair[1]):+.2f}) Nm (lim \u00b1{s_lim:.2f} Nm){s_tag}"
    draw.text((x2, y2), s_st, font=fonts[15], fill=COL_SAT if s_sat else COL_MUTED)

    # Right-hand status badge
    is_hold = phase == "HOLD"
    lifted = dz_val > LIFT_THRESHOLD
    if is_hold:
        status_txt = "LIFTED" if lifted else "DROPPED"
        status_col = COL_LIFTED if lifted else COL_DROPPED
    else:
        status_txt = "RUNNING"
        status_col = COL_RUNNING
    bx0, by0, bx1, by1 = SEQ_W - 160, SEQ_HEADER_H + SEQ_PANEL_H + 16, SEQ_W - 20, SEQ_H - 16
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=status_col)
    sb = draw.textbbox((0, 0), status_txt, font=fonts[20])
    stw, sth = sb[2] - sb[0], sb[3] - sb[1]
    draw.text((bx0 + (bx1 - bx0 - stw) // 2 - sb[0], by0 + (by1 - by0 - sth) // 2 - sb[1]), status_txt, font=fonts[20], fill=(255, 255, 255))

    return np.asarray(canvas, dtype=np.uint8)


def _concat_clips(clip_paths: list[Path], out_path: Path, tmp_dir: Path) -> None:
    list_file = tmp_dir / "concat.txt"
    lines = [f"file '{p.as_posix()}'" for p in clip_paths]
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg concat failed (exit {res.returncode}):\n{res.stderr}")


def _save_sample_montage(sample_frames: dict[str, np.ndarray], out_path: Path) -> None:
    tile_w, tile_h = 800, 400
    canvas = np.zeros((tile_h * 2, tile_w * 2, 3), dtype=np.uint8)
    for k, cid in enumerate(SAMPLE_IDS):
        if cid not in sample_frames:
            continue
        r, c = divmod(k, 2)
        resized = cv2.resize(sample_frames[cid], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = resized
    Image.fromarray(canvas).save(out_path)


def _probe_video(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,nb_frames,r_frame_rate,duration",
        "-show_entries",
        "format=size,duration",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return {"error": res.stderr.strip()}
    return json.loads(res.stdout)


def main() -> None:
    args = _parse_args()
    write_grid = not args.only_sequence
    write_seq = not args.only_grid
    if args.only_grid and args.only_sequence:
        write_grid = write_seq = True

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_envs = len(CONDITIONS)
    dt = 0.02
    fps = int(args.fps)
    fonts = _load_fonts()

    t_start = time.perf_counter()
    gs.init(backend=gs.cuda, precision="32", logging_level="warning")

    from hsr_genesis.analytic_ik import JOINT_ORDER
    from hsr_genesis.base_controller import Trajectory
    from hsr_genesis.domain_randomization.physics import HSR_FINGER_LINKS
    from hsr_genesis.grasp_planning import GraspSolver
    from hsr_genesis.hsr_rigid_entity import HSRBURDF, JointTrajectory
    from hsr_genesis.sdf_parser import load_sdf_model

    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=dt, substeps=4),
        vis_options=gs.options.VisOptions(
            rendered_envs_idx=list(range(n_envs)),
            split_envs=True,
            shadow=True,
            ambient_light=(0.38, 0.38, 0.38),
            background_color=(0.14, 0.17, 0.22),
        ),
        rigid_options=gs.options.RigidOptions(
            use_gjk_collision=True,
            batch_links_info=True,
            batch_dofs_info=True,
            batch_joints_info=True,
        ),
    )
    scene.add_entity(gs.morphs.Plane(), name="floor")
    hsr = scene.add_entity(
        HSRBURDF(
            file=str(URDF_PATH),
            fixed=False,
            recompute_inertia=True,
            links_to_keep=["hand_palm_link", "hand_l_finger_tip_frame", "hand_r_finger_tip_frame"],
            robot="hsrb",
            base_mode="planar",
            end_effector_frame="hand_palm_link",
            use_base_controller=True,
            base_control_mode="controller",
            optimizer="gpu",
            use_base_yaw_ik=True,
        ),
        name="hsr",
    )
    brick_urdf = load_sdf_model(MODELS_DIR / args.object)
    obj = scene.add_entity(
        gs.morphs.URDF(file=brick_urdf, pos=(0.38, 0.0, 0.04), fixed=False, align=False),
        name="target_object",
    )

    cam_wide = scene.add_camera(
        res=(SEQ_PANEL_W, SEQ_PANEL_H),
        pos=(1.15, -0.62, 0.48),
        lookat=(0.28, 0.0, 0.24),
        fov=40,
        GUI=False,
    )
    cam_close = scene.add_camera(
        res=(SEQ_PANEL_W, SEQ_PANEL_H),
        pos=(0.98, -0.34, 0.30),
        lookat=(0.38, 0.0, 0.23),
        fov=45,
        GUI=False,
    )

    scene.build(n_envs=n_envs, env_spacing=(4.0, 4.0))
    hsr._hsr_apply_default_gains()
    hsr._hsr_apply_passive_wheel_friction()
    hsr._hsr_apply_high_friction_links()

    envs_all = torch.arange(n_envs, device=gs.device, dtype=torch.int64)
    ee_link = hsr.get_link("hand_palm_link")
    hsr.end_effector_offset = [0.0, 0.0, 0.09]
    arm_dofs = list(hsr._hsr_arm_dofs_idx_local)
    motor_dof = _dof_idx(hsr, "hand_motor_joint")
    spring_dofs = [
        _dof_idx(hsr, "hand_l_spring_proximal_joint"),
        _dof_idx(hsr, "hand_r_spring_proximal_joint"),
    ]
    finger_links = [_link_idx(hsr, n) for n in HSR_FINGER_LINKS]
    obj_link_idx = int(obj.links[0].idx_local)
    gripper = hsr.get_gripper_batched()
    solver = GraspSolver(hsr, ee_link, scene, envs_all, arm_dofs, n_envs, dt=dt)

    nom_arm_kp = hsr.get_dofs_kp(dofs_idx_local=arm_dofs, envs_idx=envs_all).clone()
    nom_motor_lo, nom_motor_hi = hsr.get_dofs_force_range(dofs_idx_local=[motor_dof], envs_idx=envs_all)
    nom_motor_lo, nom_motor_hi = nom_motor_lo.clone(), nom_motor_hi.clone()
    nom_spring_lo, nom_spring_hi = hsr.get_dofs_force_range(dofs_idx_local=spring_dofs, envs_idx=envs_all)
    nom_spring_lo, nom_spring_hi = nom_spring_lo.clone(), nom_spring_hi.clone()

    scene.reset()
    obj.set_pos(
        torch.tensor([[0.38, 0.0, 0.04]] * n_envs, device=gs.device, dtype=gs.tc_float),
        envs_idx=envs_all,
        zero_velocity=True,
    )

    obj.set_mass(torch.tensor([c.mass_kg for c in CONDITIONS], device=gs.device, dtype=gs.tc_float), envs_idx=envs_all)
    obj.set_friction_ratio(
        torch.tensor([[c.obj_fric] for c in CONDITIONS], device=gs.device, dtype=gs.tc_float),
        links_idx_local=[obj_link_idx],
        envs_idx=envs_all,
    )
    hsr.set_friction_ratio(
        torch.tensor([[c.finger_fric] for c in CONDITIONS], device=gs.device, dtype=gs.tc_float)
        .expand(n_envs, len(finger_links))
        .contiguous(),
        links_idx_local=finger_links,
        envs_idx=envs_all,
    )
    kp_scale = torch.tensor([[c.arm_kp_scale] for c in CONDITIONS], device=gs.device, dtype=gs.tc_float)
    hsr.set_dofs_kp((nom_arm_kp * kp_scale).contiguous(), dofs_idx_local=arm_dofs, envs_idx=envs_all)

    m_flim_scale = torch.tensor([[c.motor_flim_scale] for c in CONDITIONS], device=gs.device, dtype=gs.tc_float)
    applied_m_lo = (nom_motor_lo * m_flim_scale).contiguous()
    applied_m_hi = (nom_motor_hi * m_flim_scale).contiguous()
    hsr.set_dofs_force_range(applied_m_lo, applied_m_hi, dofs_idx_local=[motor_dof], envs_idx=envs_all)

    s_flim_scale = torch.tensor([[c.spring_flim_scale] for c in CONDITIONS], device=gs.device, dtype=gs.tc_float)
    applied_s_lo = (nom_spring_lo * s_flim_scale).contiguous()
    applied_s_hi = (nom_spring_hi * s_flim_scale).contiguous()
    hsr.set_dofs_force_range(applied_s_lo, applied_s_hi, dofs_idx_local=spring_dofs, envs_idx=envs_all)

    motor_lim_np = applied_m_hi[:, 0].detach().cpu().numpy().astype(np.float64)
    spring_lim_np = applied_s_hi[:, 0].detach().cpu().numpy().astype(np.float64)

    # Settle object on floor without recording.
    solver.settle(50, hold_arm=True)
    obj_pos = obj.get_pos(envs_idx=envs_all).clone()
    obj_z0 = obj_pos[:, 2].clone()

    # Warm up offscreen cameras once.
    _ = cam_wide.render()
    _ = cam_close.render()

    grid_out = out_dir / "grasp_conditions_grid.mp4"
    seq_out = out_dir / "grasp_conditions_sequence.mp4"
    summary_png = out_dir / "grasp_conditions_summary.png"
    sample_png = out_dir / "grasp_conditions_sequence_sample.png"
    report_json = out_dir / "grasp_conditions_report.json"

    grid_writer = _FFmpegWriter(grid_out, GRID_W, GRID_H, fps) if write_grid else None
    tmp_dir: Path | None = None
    seq_writers: list[_FFmpegWriter] = []
    clip_paths: list[Path] = []
    if write_seq:
        tmp_dir = Path(tempfile.mkdtemp(prefix="hsr_grasp_seq_clips_"))
        for i, cond in enumerate(CONDITIONS):
            cp = tmp_dir / f"clip_{i:02d}_{cond.cid}.mp4"
            clip_paths.append(cp)
            seq_writers.append(_FFmpegWriter(cp, SEQ_W, SEQ_H, fps))

    hand_quat = torch.tensor(HAND_QUAT, device=gs.device, dtype=gs.tc_float).unsqueeze(0).expand(n_envs, -1)
    hand_open = torch.ones((n_envs, 1), device=gs.device, dtype=gs.tc_float)

    approach_steps = int(2.5 / dt) + 25  # 150
    descend_steps = int(1.5 / dt) + 25  # 100
    grasp_steps = 180
    lift_steps = int(1.5 / dt) + 25  # 100
    hold_steps = 50
    total_sim_steps = approach_steps + descend_steps + grasp_steps + lift_steps + hold_steps

    sim_step_counter = 0
    last_grid_frame: np.ndarray | None = None
    last_seq_frames: list[np.ndarray] = [np.empty((0,), dtype=np.uint8)] * n_envs
    grasp_status: dict | None = None

    def _capture_and_write(phase: str, force_active: bool) -> None:
        dz_np = (obj.get_pos(envs_idx=envs_all)[:, 2] - obj_z0).detach().cpu().numpy()
        m_cf_np = hsr.get_dofs_control_force(dofs_idx_local=[motor_dof], envs_idx=envs_all)[:, 0].detach().cpu().numpy()
        s_pos_np = hsr.get_dofs_position(dofs_idx_local=spring_dofs, envs_idx=envs_all).detach().cpu().numpy()
        s_cf_np = hsr.get_dofs_control_force(dofs_idx_local=spring_dofs, envs_idx=envs_all).detach().cpu().numpy()
        if force_active and grasp_status and "measured_force" in grasp_status:
            meas_np = grasp_status["measured_force"].detach().cpu().numpy()
        else:
            meas_np = np.zeros(n_envs, dtype=np.float32)

        wide_batch = _to_rgb_batch(cam_wide.render())
        close_batch = _to_rgb_batch(cam_close.render()) if write_seq else None

        sim_t = sim_step_counter * dt
        progress = sim_step_counter / float(total_sim_steps)

        nonlocal last_grid_frame
        if grid_writer is not None:
            gf = _compose_grid_frame(
                wide_batch,
                dz_np,
                m_cf_np,
                s_pos_np,
                s_cf_np,
                meas_np,
                motor_lim_np,
                spring_lim_np,
                phase,
                sim_t,
                progress,
                fonts,
                args.object,
            )
            grid_writer.write(gf)
            last_grid_frame = gf

        if write_seq and close_batch is not None:
            for i, cond in enumerate(CONDITIONS):
                sf = _compose_seq_frame(
                    i,
                    cond,
                    wide_batch[i],
                    close_batch[i],
                    float(dz_np[i]),
                    float(m_cf_np[i]),
                    s_pos_np[i],
                    s_cf_np[i],
                    float(meas_np[i]),
                    float(motor_lim_np[i]),
                    float(spring_lim_np[i]),
                    phase,
                    sim_t,
                    fonts,
                )
                seq_writers[i].write(sf)
                last_seq_frames[i] = sf

    def _move(goal_pos, duration, *, phase: str, stride: int, init_qpos=None, move_base=True, open_hand=False, hold_gripper=False):
        nonlocal sim_step_counter, grasp_status
        qpos, _ = solver.solve(goal_pos, init_qpos=init_qpos, hand_quat=hand_quat)
        arm, base = solver.qpos_to_arm_and_base(qpos)
        t_vec = torch.tensor([duration], device=gs.device, dtype=gs.tc_float)
        arm_trajs = [
            JointTrajectory(positions=arm[i].unsqueeze(0), time_from_start=t_vec, joint_names=list(JOINT_ORDER))
            for i in range(n_envs)
        ]
        base_trajs = (
            [Trajectory(positions=base[i].unsqueeze(0), time_from_start=t_vec) for i in range(n_envs)]
            if move_base
            else None
        )
        hsr.set_whole_body_trajectory_batched(
            arm_trajectory=arm_trajs, base_trajectory=base_trajs, envs_idx=envs_all, start_time=None
        )
        n_steps = int(duration / dt) + 25
        for s in range(n_steps):
            if open_hand and s == 0:
                hsr.control_dofs_position(hand_open, dofs_idx_local=[motor_dof], envs_idx=envs_all)
            if hold_gripper:
                grasp_status = gripper.step_apply_force(dt, envs_idx=envs_all)
            hsr.step_whole_body_trajectory_batched(dt, envs_idx=envs_all)
            scene.step()
            sim_step_counter += 1
            if s % stride == 0 or s == n_steps - 1:
                _capture_and_write(phase, force_active=hold_gripper)

    print(f"[render] Starting {n_envs}-env grasp simulation and video streaming...")
    try:
        # Phase 1: Approach
        pre = obj_pos.clone()
        pre[:, 2] += PRE_GRASP_HEIGHT
        _move(pre, 2.5, phase="APPROACH", stride=4, move_base=True, open_hand=True)
        print("[render] Phase APPROACH complete")

        # Phase 2: Descend
        grp = obj_pos.clone()
        grp[:, 2] += GRASP_OFFSET_Z
        _move(grp, 1.5, phase="DESCEND", stride=4, init_qpos=hsr.get_qpos(envs_idx=envs_all), move_base=False)
        print("[render] Phase DESCEND complete")

        # Phase 3: Grasp
        efforts = torch.tensor([c.effort_n for c in CONDITIONS], device=gs.device, dtype=gs.tc_float)
        gripper.set_apply_force_goal(
            effort=efforts,
            active_mask=torch.ones(n_envs, device=gs.device, dtype=torch.bool),
            envs_idx=envs_all,
        )
        for s in range(grasp_steps):
            grasp_status = gripper.step_apply_force(dt, envs_idx=envs_all)
            hsr.step_whole_body_trajectory_batched(dt, envs_idx=envs_all)
            scene.step()
            sim_step_counter += 1
            if s % 4 == 0 or s == grasp_steps - 1:
                _capture_and_write("GRASP", force_active=True)

        # End-of-grasp telemetry snapshot (matches verify_grasp_dr.py)
        m_cf_grasp = hsr.get_dofs_control_force(dofs_idx_local=[motor_dof], envs_idx=envs_all)[:, 0].detach().cpu().tolist()
        s_pos_grasp = hsr.get_dofs_position(dofs_idx_local=spring_dofs, envs_idx=envs_all).detach().cpu().tolist()
        s_cf_grasp = hsr.get_dofs_control_force(dofs_idx_local=spring_dofs, envs_idx=envs_all).detach().cpu().tolist()
        meas_grasp = (
            grasp_status["measured_force"].detach().cpu().tolist()
            if grasp_status and "measured_force" in grasp_status
            else [0.0] * n_envs
        )
        print("[render] Phase GRASP complete")

        # Phase 4: Lift
        arm_lift_before = hsr.get_dofs_position(dofs_idx_local=[arm_dofs[0]], envs_idx=envs_all)[:, 0].clone()
        lift = obj_pos.clone()
        lift[:, 2] = LIFT_HEIGHT
        _move(
            lift,
            1.5,
            phase="LIFT",
            stride=2,
            init_qpos=hsr.get_qpos(envs_idx=envs_all),
            move_base=False,
            hold_gripper=True,
        )
        print("[render] Phase LIFT complete")

        # Phase 5: Hold
        for s in range(hold_steps):
            grasp_status = gripper.step_apply_force(dt, envs_idx=envs_all)
            hsr.step_whole_body_trajectory_batched(dt, envs_idx=envs_all)
            scene.step()
            sim_step_counter += 1
            if s % 2 == 0 or s == hold_steps - 1:
                _capture_and_write("HOLD", force_active=True)
        print("[render] Phase HOLD complete")

        dz_final = (obj.get_pos(envs_idx=envs_all)[:, 2] - obj_z0).detach().cpu().tolist()
        arm_lift_after = hsr.get_dofs_position(dofs_idx_local=[arm_dofs[0]], envs_idx=envs_all)[:, 0]
        arm_dl = (arm_lift_after - arm_lift_before).detach().cpu().tolist()

        # Freeze final result frames
        if grid_writer is not None and last_grid_frame is not None:
            for _ in range(GRID_FREEZE_FRAMES):
                grid_writer.write(last_grid_frame)
            Image.fromarray(last_grid_frame).save(summary_png)

        if write_seq:
            sample_frames: dict[str, np.ndarray] = {}
            for i, cond in enumerate(CONDITIONS):
                if last_seq_frames[i].size > 0:
                    for _ in range(SEQ_FREEZE_FRAMES):
                        seq_writers[i].write(last_seq_frames[i])
                    if cond.cid in SAMPLE_IDS:
                        sample_frames[cond.cid] = last_seq_frames[i]
            if sample_frames:
                _save_sample_montage(sample_frames, sample_png)
    finally:
        if grid_writer is not None:
            grid_writer.close()
        for w in seq_writers:
            w.close()

    if write_seq and tmp_dir is not None:
        print(f"[render] Concatenating {len(clip_paths)} clips -> {seq_out}")
        _concat_clips(clip_paths, seq_out, tmp_dir)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    rows = []
    for i, cond in enumerate(CONDITIONS):
        lifted = bool(dz_final[i] > LIFT_THRESHOLD)
        rows.append(
            {
                "env": i,
                "id": cond.cid,
                "label": cond.short_label,
                "subtitle": cond.subtitle,
                "mass_kg": cond.mass_kg,
                "obj_friction_ratio": cond.obj_fric,
                "finger_friction_ratio": cond.finger_fric,
                "arm_kp_scale": cond.arm_kp_scale,
                "effort_n": cond.effort_n,
                "motor_flim_scale": cond.motor_flim_scale,
                "motor_lim_nm": float(motor_lim_np[i]),
                "spring_flim_scale": cond.spring_flim_scale,
                "spring_lim_nm": float(spring_lim_np[i]),
                "dz_m": float(dz_final[i]),
                "lifted": lifted,
                "expected_lifted": cond.expected_lifted,
                "matches_expected": lifted == cond.expected_lifted,
                "arm_lift_delta_m": float(arm_dl[i]),
                "motor_ctrl_force_nm": float(m_cf_grasp[i]),
                "spring_pos_rad": [float(x) for x in s_pos_grasp[i]],
                "spring_ctrl_force_nm": [float(x) for x in s_cf_grasp[i]],
                "measured_force_n": float(meas_grasp[i]),
            }
        )

    elapsed = time.perf_counter() - t_start
    videos: dict[str, dict] = {}
    if write_grid and grid_out.exists():
        videos["grid"] = {"path": str(grid_out), "probe": _probe_video(grid_out)}
    if write_seq and seq_out.exists():
        videos["sequence"] = {"path": str(seq_out), "probe": _probe_video(seq_out)}

    report = {
        "object": args.object,
        "n_envs": n_envs,
        "dt": dt,
        "fps": fps,
        "sim_steps_recorded": sim_step_counter,
        "elapsed_s": elapsed,
        "videos": videos,
        "previews": {
            "summary_png": str(summary_png) if summary_png.exists() else None,
            "sequence_sample_png": str(sample_png) if sample_png.exists() else None,
        },
        "conditions": rows,
    }
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n[render] Results (elapsed {elapsed:.1f}s):")
    for r in rows:
        ok = "OK" if r["matches_expected"] else "MISMATCH"
        print(
            f"  [{r['env'] + 1:02d}] {r['id']:22s} dz={r['dz_m']:+.4f}m "
            f"lifted={str(r['lifted']):5s} (exp={str(r['expected_lifted']):5s} {ok}) "
            f"m_cf={r['motor_ctrl_force_nm']:+.3f}Nm "
            f"s_pos=({r['spring_pos_rad'][0]:+.4f},{r['spring_pos_rad'][1]:+.4f}) "
            f"s_cf=({r['spring_ctrl_force_nm'][0]:+.3f},{r['spring_ctrl_force_nm'][1]:+.3f})Nm "
            f"meas={r['measured_force_n']:.2f}/{r['effort_n']:.1f}N "
            f"arm_dl={r['arm_lift_delta_m']:+.4f}m"
        )
    if write_grid:
        print(f"[render] Grid video:     {grid_out}")
    if write_seq:
        print(f"[render] Sequence video: {seq_out}")
    print(f"[render] Report JSON:    {report_json}")

    del scene
    gc.collect()
    gs.destroy()


if __name__ == "__main__":
    main()
