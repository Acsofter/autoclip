"""Tests for Track 2: zero-LLM split MCP / CLI pipeline (prepare_media + render_from_plan)."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from backend import cli, mcp_server
from backend.services import zero_key_pipeline


def test_parse_srt_cues(tmp_path):
    srt = tmp_path / "sample.srt"
    srt.write_text(
        "1\n00:00:01,500 --> 00:00:04,250\n第一句字幕\n\n"
        "2\n00:00:05,000 --> 00:00:09,000\nSecond line\ncontinued\n",
        encoding="utf-8",
    )
    cues = zero_key_pipeline.parse_srt_cues(srt)
    assert cues == [
        {"index": 1, "start": 1.5, "end": 4.25, "text": "第一句字幕"},
        {"index": 2, "start": 5.0, "end": 9.0, "text": "Second line continued"},
    ]


def test_prepare_media_rejects_non_https_and_unknown_hosts():
    with pytest.raises(ValueError, match="HTTPS"):
        zero_key_pipeline.prepare_media("http://www.youtube.com/watch?v=abc")
    with pytest.raises(ValueError, match="HTTPS"):
        zero_key_pipeline.prepare_media("https://example.com/video.mp4")


def test_prepare_media_and_render_from_plan_zero_llm(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOCLIP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AUTOCLIP_APP_DIR", str(tmp_path / "data"))

    # Make sure no LLM provider can ever be touched during zero-key pipeline.
    from backend.core import llm_manager

    def _forbid_llm(*args, **kwargs):
        raise AssertionError("Zero-key pipeline must never invoke LLMManager!")

    monkeypatch.setattr(llm_manager, "get_llm_manager", _forbid_llm)

    video = tmp_path / "talk.mp4"
    video.write_bytes(b"fake-mp4-bytes")
    srt = tmp_path / "talk.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:12,000\nWelcome to AutoClip zero-key mode.\n\n"
        "2\n00:00:12,500 --> 00:00:30,000\nThis clip needs zero API keys.\n",
        encoding="utf-8",
    )

    from backend.services.studio import render as studio_render, store

    monkeypatch.setattr(studio_render, "_probe", lambda _p: {"duration": 60.0, "width": 1920, "height": 1080, "fps": 30})

    prepared = zero_key_pipeline.prepare_media(str(video), srt_path=str(srt), transcribe=False)
    assert prepared["ok"] is True
    assert prepared["llm_calls"] == 0
    assert prepared["cue_count"] == 2
    assert prepared["duration_sec"] == 60.0
    assert prepared["transcript_preview"][0]["text"] == "Welcome to AutoClip zero-key mode."

    project_id = prepared["project_id"]

    # Stub render_draft + local cover so test runs fast without requiring ffmpeg binary.
    captured_drafts = []

    def _fake_render_draft(pid, vid, draft, job_id, progress, **kwargs):
        captured_drafts.append(draft)
        out = store.directory(pid) / "output" / "studio" / f"{job_id}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"rendered-mp4")
        return {"job_id": job_id, "duration": 10.0}

    def _fake_local_cover(vid, at_sec, title, strategy_id, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"fake-jpg")
        return dst

    monkeypatch.setattr(studio_render, "render_draft", _fake_render_draft)
    monkeypatch.setattr(zero_key_pipeline, "_render_local_cover", _fake_local_cover)

    rendered = zero_key_pipeline.render_from_plan(
        project_id,
        {
            "platforms": ["douyin", "shorts"],
            "clips": [
                {
                    "id": "hook1",
                    "title": "Zero API Key Clipping",
                    "start": 1.0,
                    "end": 12.0,
                    "hook": "No API Key Needed",
                    "caption": "Generated via host subscription",
                    "tags": ["AutoClip", "MCP"],
                }
            ],
        },
        export_kits=True,
    )
    assert rendered["ok"] is True
    assert rendered["llm_calls"] == 0
    assert rendered["clip_count"] == 2
    assert len(captured_drafts) == 2
    assert all(d.language == "source" for d in captured_drafts)
    for item in rendered["outputs"]:
        assert Path(item["video_path"]).is_file()
        assert Path(item["cover_path"]).is_file()
        assert Path(item["kit_path"]).is_file()
        with zipfile.ZipFile(item["kit_path"]) as zf:
            assert len(zf.namelist()) >= 2


def test_render_from_plan_rejects_out_of_bounds_clip(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOCLIP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AUTOCLIP_APP_DIR", str(tmp_path / "data"))
    video = tmp_path / "short.mp4"
    video.write_bytes(b"fake")
    from backend.services.studio import render as studio_render

    monkeypatch.setattr(studio_render, "_probe", lambda _p: {"duration": 15.0, "width": 1280, "height": 720, "fps": 30})
    prepared = zero_key_pipeline.prepare_media(str(video), transcribe=False)

    with pytest.raises(ValueError, match="超出视频时长"):
        zero_key_pipeline.render_from_plan(
            prepared["project_id"],
            {"clips": [{"title": "Too late", "start": 20.0, "end": 25.0}]},
        )


def test_mcp_and_cli_expose_zero_key_tools():
    res = mcp_server.prepare_media_tool("/nonexistent/video.mp4")
    assert res["ok"] is False
    assert res["error_code"] == "invalid_input"
    assert res["llm_calls"] == 0

    parser = cli.build_parser()
    args_ingest = parser.parse_args(["ingest", "/tmp/a.mp4", "--no-transcribe"])
    assert args_ingest.func is cli.cmd_ingest
    args_render = parser.parse_args(["render", "proj-1", "--plan", "/tmp/plan.json", "--platform", "shorts"])
    assert args_render.func is cli.cmd_render


def test_mcp_env_api_key_ignores_unexpanded_placeholders(monkeypatch):
    from backend import mcp_server

    monkeypatch.setenv("AUTOCLIP_API_KEY", "${AUTOCLIP_API_KEY}")
    assert mcp_server._env_api_key() is None
    monkeypatch.setenv("AUTOCLIP_API_KEY", "   ")
    assert mcp_server._env_api_key() is None
    monkeypatch.setenv("AUTOCLIP_API_KEY", "sk-real-key")
    assert mcp_server._env_api_key() == "sk-real-key"


def _stub_render(monkeypatch, captured):
    from backend.services.studio import render as studio_render, store

    def _fake_render_draft(pid, vid, draft, job_id, progress, **kwargs):
        captured.append(draft)
        out = store.directory(pid) / "output" / "studio" / f"{job_id}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"rendered-mp4")
        return {"job_id": job_id}

    monkeypatch.setattr(studio_render, "render_draft", _fake_render_draft)
    monkeypatch.setattr(zero_key_pipeline, "_render_local_cover", lambda *a, **k: None)


def test_render_plan_passes_subtitle_style_and_reports_missing_detector(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOCLIP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AUTOCLIP_APP_DIR", str(tmp_path / "data"))
    video = tmp_path / "live.mp4"
    video.write_bytes(b"fake")
    from backend.services.studio import framing, render as studio_render

    monkeypatch.setattr(studio_render, "_probe", lambda _p: {"duration": 90.0, "width": 1920, "height": 1080, "fps": 30})
    monkeypatch.setattr(framing, "is_installed", lambda: False)
    prepared = zero_key_pipeline.prepare_media(str(video), transcribe=False)
    captured = []
    _stub_render(monkeypatch, captured)

    rendered = zero_key_pipeline.render_from_plan(
        prepared["project_id"],
        {
            "platforms": ["youtube_shorts"],
            "subtitle_style": "mobile_safe",
            "auto_frame": True,
            "clips": [{"id": "c1", "title": "Se armó", "start": 10.0, "end": 40.0}],
        },
        export_kits=False,
    )
    assert captured[0].subtitle_style == "mobile_safe"
    assert rendered["outputs"][0]["framing"] == "unavailable"
    assert rendered["framing_notes"] == ["c1:unavailable"]


def test_render_plan_applies_speaker_crop_track(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOCLIP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AUTOCLIP_APP_DIR", str(tmp_path / "data"))
    video = tmp_path / "live.mp4"
    video.write_bytes(b"fake")
    from backend.services.studio import framing, render as studio_render

    monkeypatch.setattr(studio_render, "_probe", lambda _p: {"duration": 90.0, "width": 1920, "height": 1080, "fps": 30})
    monkeypatch.setattr(framing, "is_installed", lambda: True)
    track = [{"start": 0.0, "crop_x": 0.2, "mode": "crop", "ease": 0}]
    monkeypatch.setattr(
        framing, "auto_frame",
        lambda _v, draft, _w, _h: {"scenes": [{"id": s.id, "crop_x": 0.2, "crop_track": track, "faces": 3} for s in draft.scenes]},
    )
    prepared = zero_key_pipeline.prepare_media(str(video), transcribe=False)
    captured = []
    _stub_render(monkeypatch, captured)

    rendered = zero_key_pipeline.render_from_plan(
        prepared["project_id"],
        {"auto_frame": True, "clips": [{"id": "c1", "title": "Cara", "start": 5.0, "end": 30.0}]},
        export_kits=False,
    )
    assert rendered["outputs"][0]["framing"] == "speaker"
    assert captured[0].scenes[0].crop_x == 0.2
    assert captured[0].scenes[0].crop_track[0].crop_x == 0.2


def test_render_plan_defaults_keep_previous_behaviour(tmp_path, monkeypatch):
    plan = zero_key_pipeline.ExternalRenderPlan.model_validate({"clips": [{"title": "t", "start": 0, "end": 5}]})
    assert plan.subtitle_style == "clean"
    assert plan.auto_frame is False
    with pytest.raises(ValueError):
        zero_key_pipeline.ExternalRenderPlan.model_validate(
            {"subtitle_style": "neon", "clips": [{"title": "t", "start": 0, "end": 5}]}
        )


def test_prepare_media_section_only_for_links(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOCLIP_DATA_DIR", str(tmp_path / "data"))
    video = tmp_path / "local.mp4"
    video.write_bytes(b"fake")
    with pytest.raises(ValueError, match="section"):
        zero_key_pipeline.prepare_media(str(video), transcribe=False, section=(0.0, 10.0))


def test_download_section_uses_stream_copy_ranges_without_platform_subtitles(tmp_path, monkeypatch):
    import yt_dlp
    from backend.services.studio import jobs

    monkeypatch.delattr(jobs, "_download_url", raising=False)
    seen = {}

    class FakeYDL:
        def __init__(self, opts):
            seen.update(opts)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download):
            (tmp_path / "input.mp4").write_bytes(b"cut")
            return {"id": "x"}

        def prepare_filename(self, info):
            return str(tmp_path / "input.mp4")

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    video, srt = zero_key_pipeline._download_source_url(
        "https://www.youtube.com/watch?v=abc", tmp_path, section=(60.0, 660.0)
    )
    assert video == tmp_path / "input.mp4"
    assert srt is None
    assert seen["writesubtitles"] is False
    assert callable(seen["download_ranges"])
    assert "force_keyframes_at_cuts" not in seen  # stream copy, master is not re-encoded
    with pytest.raises(ValueError):
        zero_key_pipeline._download_source_url("https://www.youtube.com/watch?v=abc", tmp_path, section=(10.0, 5.0))


def test_mobile_safe_caption_clears_bottom_platform_ui():
    from backend.services.publish_export import SUBTITLE_STYLES, portrait_subtitle_style
    import re

    style = portrait_subtitle_style(SUBTITLE_STYLES["mobile_safe"])
    margin = float(re.search(r"MarginV=([0-9.]+)", style).group(1))
    size = float(re.search(r"Fontsize=([0-9.]+)", style).group(1))
    # libass lays SRT out on a 288 px virtual height: scale to a 1920 px portrait frame.
    assert margin * 1920 / 288 >= 280
    assert size * 1920 / 288 >= 70
