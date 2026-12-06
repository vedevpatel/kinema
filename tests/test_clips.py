"""Evidence clips (scripts/clips.py + leaderboard embeds): finding selection is
deterministic and capped, the license gate refuses anything not explicitly
redistributable, Hub video paths are built for the audited revision and format,
manifest clips land on the right audit page with a same-origin media CSP, and
nothing unsafe is ever embedded."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


clips = _load("clips")
leaderboard = _load("leaderboard")


def _row(rid="a/b", fmt="v2.1", rev="r" * 40, checks=()):
    return {"id": rid, "revision": rev,
            "report": {"format_version": fmt, "checks": list(checks)}}


def _check(cid="visual-quality", verdict="WARN", findings=()):
    return {"id": cid, "verdict": verdict, "findings": list(findings)}


def _finding(sev="WARN", camera="observation.images.image_3", episodes=(0,), msg="dark"):
    return {"severity": sev, "message": msg,
            "details": {"camera": camera, "episodes": list(episodes)}}


def test_selection_picks_serious_video_findings():
    rows = [_row(checks=[_check(findings=[_finding()])])]
    tasks = clips.select_tasks(rows, 10)
    assert len(tasks) == 1
    t = tasks[0]
    assert (t.repo_id, t.check, t.camera, t.episode, t.slug) == (
        "a/b", "visual-quality", "observation.images.image_3", 0, "a--b")


def test_selection_skips_pass_info_and_unrelated_checks():
    rows = [_row(checks=[
        _check(verdict="PASS", findings=[_finding()]),
        _check(verdict="INFO", findings=[_finding()]),
        _check(cid="stats-drift", verdict="FAIL", findings=[_finding()]),
        _check(verdict="WARN", findings=[_finding(sev="INFO")]),
    ])]
    assert clips.select_tasks(rows, 10) == []


def test_selection_fail_before_warn_and_capped():
    warn = _row(rid="a/warn", checks=[_check(findings=[_finding()])])
    fail = _row(rid="a/fail", checks=[_check(verdict="FAIL", findings=[_finding(sev="FAIL")])])
    tasks = clips.select_tasks([warn, fail], 1)
    assert [t.repo_id for t in tasks] == ["a/fail"]


def test_selection_one_clip_per_row_and_check():
    rows = [_row(checks=[_check(findings=[_finding(), _finding(episodes=(3,))])])]
    assert len(clips.select_tasks(rows, 10)) == 1


def test_selection_no_episodes_no_clip():
    rows = [_row(checks=[_check(findings=[_finding(episodes=())])])]
    assert clips.select_tasks(rows, 10) == []


def test_selection_skips_malformed_episode_values():
    rows = [_row(checks=[_check(findings=[_finding(episodes=("x", None))])])]
    assert clips.select_tasks(rows, 10) == []
    rows = [_row(checks=[_check(findings=[_finding(episodes=("x", "4"))])])]
    assert clips.select_tasks(rows, 10)[0].episode == 4


def test_selection_skips_rlds_rows():
    rows = [_row(rid="rlds/bridge", checks=[_check(findings=[_finding()])])]
    assert clips.select_tasks(rows, 10) == []


def test_selection_only_filter():
    rows = [_row(rid="a/one"), _row(rid="a/two", checks=[_check(findings=[_finding()])])]
    tasks = clips.select_tasks(rows, 10, only={"a/two"})
    assert [t.repo_id for t in tasks] == ["a/two"]


def test_license_gate():
    assert clips.license_allowed("apache-2.0")
    assert clips.license_allowed("CC-BY-4.0")
    assert not clips.license_allowed("cc-by-nc-4.0")
    assert not clips.license_allowed("other")
    assert not clips.license_allowed(None)
    assert not clips.license_allowed("")


def test_v2_video_url_uses_pinned_revision():
    url, seek = clips.v2_video_url("a/b", "abc123", "observation.images.image_3", 7)
    assert url == ("https://huggingface.co/datasets/a/b/resolve/abc123/videos/"
                   "chunk-000/observation.images.image_3/episode_000007.mp4")
    assert seek == -1.0  # resolved by probing the actual file


def test_v2_video_url_chunks_every_1000_episodes():
    url, _ = clips.v2_video_url("a/b", "abc123", "cam", 53191)
    assert "/videos/chunk-053/cam/episode_053191.mp4" in url
    url, _ = clips.v2_video_url("a/b", "abc123", "cam", 1000)
    assert "/videos/chunk-001/cam/episode_001000.mp4" in url
    url, _ = clips.v2_video_url("a/b", "abc123", "cam", 1016, chunks_size=2000)
    assert "/videos/chunk-000/cam/episode_001016.mp4" in url


def test_cam_safe_strips_feature_prefix():
    assert clips.cam_safe("observation.images.image_3") == "image_3"
    assert clips.cam_safe("observation.images.wrist") == "wrist"


def test_manifest_round_trip(tmp_path):
    m = clips.load_manifest(tmp_path)
    assert m["clips"] == {}
    m["clips"]["a--b"] = [{"file": "x.mp4", "check": "visual-quality"}]
    clips.save_manifest(tmp_path, m)
    back = clips.load_manifest(tmp_path)
    assert back["clips"]["a--b"][0]["file"] == "x.mp4"


def test_skip_records_once_per_reason():
    m = {"skipped": []}
    clips._skip(m, "a/b", "visual-quality", "nope")
    clips._skip(m, "a/b", "visual-quality", "nope")
    clips._skip(m, "a/b", "stuck-actuator", "nope")
    assert len(m["skipped"]) == 2


def _page_entry(findings):
    return {"id": "a/b", "slug": "a--b", "lane": "top",
            "report": {"format_version": "v2.1", "fps": 20.0, "frames": 10, "episodes": 1,
                       "score": 90, "verdict": "WARN", "score_model": "tiered-v3",
                       "checks": [{"id": "visual-quality", "title": "Visual quality",
                                   "verdict": "WARN", "skipped": False, "charge": 6,
                                   "summary": "dark", "findings": findings}]}}


def _clip(**kw):
    base = {"file": "visual-quality-image_3-ep0.mp4", "check": "visual-quality",
            "camera": "observation.images.image_3", "episode": 0, "severity": "WARN",
            "license": "apache-2.0", "source_url": "https://x", "source_revision": "r" * 40,
            "sha256": "0" * 64, "bytes": 204800, "caption": "visual-quality on cam, episode 0"}
    base.update(kw)
    return base


def test_page_embeds_clip_with_media_csp():
    html = leaderboard.render_audit_page(_page_entry([_finding()]), "e" * 12,
                                         clips=[_clip()])
    assert "<video controls loop muted playsinline" in html
    assert "../clips/a--b/visual-quality-image_3-ep0.mp4" in html
    assert "media-src 'self'" in html
    assert "evidence clip" in html


def test_page_without_clips_has_no_video_tag():
    html = leaderboard.render_audit_page(_page_entry([_finding()]), "e" * 12)
    assert "<video" not in html


def test_clip_embed_rejects_unsafe_filename():
    html = leaderboard.render_audit_page(
        _page_entry([_finding()]), "e" * 12,
        clips=[_clip(file="../../../etc/passwd")])
    assert "<video" not in html
    html = leaderboard.render_audit_page(
        _page_entry([_finding()]), "e" * 12,
        clips=[_clip(file="..%2fsecret.mp4")])
    assert "secret.mp4" not in html


def test_clip_only_embeds_under_matching_check():
    html = leaderboard.render_audit_page(_page_entry([_finding()]), "e" * 12,
                                         clips=[_clip(check="stuck-actuator")])
    assert "<video" not in html
