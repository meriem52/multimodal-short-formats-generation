"""
 Stage 7: Short-Form Video Assembly
Takes the final ranked + refined highlight list and assembles them into one
or more short-form output video clips using ffmpeg (no re-encoding by default).

Returns
    dict with:
        "short"      : str path to concatenated output (or None)
        "clips"      : list[str] paths to individual clips (if requested)
        "metadata"   : str path to JSON metadata file
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from typing import Optional


# ffmpeg helpers

def _ffmpeg_cut(
    src: str,
    start_s: float,
    end_s: float,
    dst: str,
    fade_duration: float = 0.0,
    verbose: bool = False,
) -> bool:
    """
    Cut [start_s, end_s] from src → dst.
    Uses stream copy when fade_duration == 0 for speed.
    Falls back to libx264/aac re-encode when fades are requested.

    Returns True on success.
    """
    duration = end_s - start_s
    if duration <= 0:
        return False

    if fade_duration > 0:
        # Re-encode with fade in/out
        vf = (
            f"fade=t=in:st=0:d={fade_duration},"
            f"fade=t=out:st={max(0.0, duration - fade_duration):.3f}:d={fade_duration}"
        )
        af = (
            f"afade=t=in:st=0:d={fade_duration},"
            f"afade=t=out:st={max(0.0, duration - fade_duration):.3f}:d={fade_duration}"
        )
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{start_s:.3f}",
            "-i", src,
            "-t", f"{duration:.3f}",
            "-vf", vf,
            "-af", af,
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            dst,
        ]
    else:
        # Stream copy — fastest, lossless
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{start_s:.3f}",
            "-i", src,
            "-t", f"{duration:.3f}",
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            dst,
        ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=None if verbose else subprocess.DEVNULL,
    )
    return result.returncode == 0


def _ffmpeg_concat(clip_paths: list[str], dst: str, verbose: bool = False) -> bool:
    """
    Concatenate clips in order using ffmpeg concat demuxer.
    All clips must share the same codec/resolution (guaranteed if all came
    from the same source via stream copy).

    Returns True on success.
    """
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False
    ) as f:
        for p in clip_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")
        list_path = f.name

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", list_path,
        "-c", "copy",
        dst,
    ]
    result = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=None if verbose else subprocess.DEVNULL,
    )
    os.unlink(list_path)
    return result.returncode == 0


def _get_duration(path: str) -> float:
    """Use ffprobe to get video duration in seconds."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path,
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        return float(out.strip())
    except Exception:
        return 0.0


# Public API
def assemble_highlights(
    refined_results:     list[dict],
    video_path:          str,
    output_dir:          str,
    top_n:               int   = 5,
    max_total_duration:  float = 60.0,
    fade_duration:       float = 0.0,
    individual_clips:    bool  = False,
    verbose:             bool  = True,
) -> dict[str, object]:
    """
    Assemble final highlight clips from refined candidates.

    Selects the top-N highlights (by rerank_score), subject to
    max_total_duration, cuts them from the source video, and concatenates
    them into a single short-form output video.
"""
    os.makedirs(output_dir, exist_ok=True)
    video_stem = os.path.splitext(os.path.basename(video_path))[0]

    # Select candidates within duration budget
    selected: list[dict] = []
    total_dur = 0.0

    for r in refined_results:
        if len(selected) >= top_n:
            break
        dur = r.get("refined_duration", r["times"][1] - r["times"][0])
        if total_dur + dur > max_total_duration:
            continue
        selected.append(r)
        total_dur += dur

    if not selected:
        if verbose:
            print("No highlights selected — empty output.")
        return {"short": None, "clips": [], "metadata": None}

    if verbose:
        print(f"\nAssembling {len(selected)} highlights ({total_dur:.1f}s total)")

    clip_paths : list[str] = []
    clip_meta  : list[dict] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        # Cut individual clips
        for i, r in enumerate(selected):
            times = r.get("refined_times", r["times"])
            start_s, end_s = float(times[0]), float(times[1])
            clip_name = f"{video_stem}_highlight_{i + 1:02d}.mp4"

            # Permanent individual clip path (if requested) or temp
            if individual_clips:
                clip_dst = os.path.join(output_dir, clip_name)
            else:
                clip_dst = os.path.join(tmpdir, clip_name)

            ok = _ffmpeg_cut(
                video_path, start_s, end_s, clip_dst,
                fade_duration=fade_duration, verbose=verbose,
            )

            if ok:
                clip_paths.append(clip_dst)
                clip_meta.append({
                    "rank":             r.get("rank"),
                    "rerank_score":     r.get("rerank_score"),
                    "geo_score":        r.get("geo_score"),
                    "times":            [start_s, end_s],
                    "duration_s":       end_s - start_s,
                    "text":             r.get("text", ""),
                    "clip_file":        clip_name,
                })
                if verbose:
                    print(
                        f"  [{i + 1:02d}] {start_s:.1f}–{end_s:.1f}s  "
                        f"score={r.get('rerank_score', 0):.3f}  ✓"
                    )
            else:
                if verbose:
                    print(f"  [{i + 1:02d}] ffmpeg failed for {start_s:.1f}–{end_s:.1f}s  ✗")

        # Concatenate into final short
        short_path: Optional[str] = None
        if clip_paths:
            short_name = f"{video_stem}_short.mp4"
            short_path = os.path.join(output_dir, short_name)

            if len(clip_paths) == 1:
                # Single highlight — just copy instead of concat
                import shutil
                shutil.copy2(clip_paths[0], short_path)
                ok = True
            else:
                ok = _ffmpeg_concat(clip_paths, short_path, verbose=verbose)

            if ok:
                actual_dur = _get_duration(short_path)
                if verbose:
                    print(f"\n✓ Short assembled → {short_path}")
                    print(f"  Duration: {actual_dur:.1f}s  ({len(clip_paths)} clips)")
            else:
                short_path = None
                if verbose:
                    print("✗ Concatenation failed.")

        # Write metadata JSON
        meta_path = os.path.join(output_dir, f"{video_stem}_highlights_meta.json")
        metadata  = {
            "source_video":        video_path,
            "num_highlights":      len(clip_meta),
            "total_duration_s":    sum(c["duration_s"] for c in clip_meta),
            "highlights":          clip_meta,
        }
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        if verbose:
            print(f"  Metadata → {meta_path}")

    return {
        "short":    short_path,
        "clips":    clip_paths if individual_clips else [],
        "metadata": meta_path,
    }
