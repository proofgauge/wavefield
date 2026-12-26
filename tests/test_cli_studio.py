import argparse
import json
import shutil
import threading
import urllib.error
import urllib.request

import pytest
from PIL import Image

from wavefield.cli import build_parser, main, parse_resolution
from wavefield.export import frame_times, infer_format, iter_frames
from wavefield.sheet import build_proof_sheet
from wavefield.studio import (
    create_studio_server,
    export_bytes,
    meta,
    parse_request,
    render_preview_png,
)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def test_parse_resolution():
    assert parse_resolution("1920x1080") == (1920, 1080)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_resolution("big")


def test_infer_format():
    assert infer_format("a.png") == "png"
    assert infer_format("a.gif") == "gif"
    assert infer_format("a.mp4") == "mp4"
    assert infer_format("a.bin", "gif") == "gif"
    with pytest.raises(ValueError):
        infer_format("a.txt")


def test_frame_times():
    assert frame_times(1.0, 4.0) == [0.0, 0.25, 0.5, 0.75]
    with pytest.raises(ValueError):
        frame_times(0, 4)


def test_iter_frames():
    frames = list(iter_frames("rain-pond", width=96, height=54, duration=0.2, fps=10))
    assert len(frames) == 2
    assert frames[0].shape == (54, 96, 3)


def test_cli_render_png(tmp_path):
    out = tmp_path / "still.png"
    rc = main(["render", "-p", "golden-harbor", "-o", str(out), "--resolution", "128x72",
               "--wind", "3", "--swell", "1.2", "--sun-elevation", "3", "--json"])
    assert rc == 0
    with Image.open(out) as im:
        assert im.size == (128, 72)


def test_cli_render_bad_preset():
    with pytest.raises(SystemExit):
        main(["render", "-p", "nope"])


def test_cli_list(capsys):
    assert main(["list"]) == 0
    assert "moonlit-sea" in capsys.readouterr().out


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert "1.0.0" in capsys.readouterr().out


def test_cli_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["gif", "mp4"])
def test_cli_render_animation(tmp_path, ext):
    out = tmp_path / f"anim.{ext}"
    assert main(["render", "-p", "moonlit-sea", "-o", str(out), "--resolution", "128x72",
                 "--duration", "0.3", "--fps", "10"]) == 0
    assert out.stat().st_size > 0
    if ext == "gif":
        with Image.open(out) as im:
            assert im.n_frames == 3


def test_cli_sheet(tmp_path):
    out = tmp_path / "sheet.png"
    assert main(["sheet", "-o", str(out), "--cell-width", "160"]) == 0
    with Image.open(out) as im:
        assert im.size[0] > 3 * 160


def test_sheet_direct(tmp_path):
    p = build_proof_sheet(tmp_path / "s.png", cell_width=160, columns=2)
    assert p.exists()
    with pytest.raises(ValueError):
        build_proof_sheet(tmp_path / "x.png", cell_width=50)


def test_studio_meta():
    m = meta()
    assert len(m["presets"]) == 6
    assert {"name", "title", "wind_speed", "sun_elevation_deg"} <= set(m["presets"][0])


def test_studio_parse_request():
    preset, ov, s = parse_request({"preset": ["storm-gale"], "wind": ["22"], "swell": ["2"], "seed": ["4"]})
    assert preset == "storm-gale"
    assert ov["wind_speed"] == 22
    assert s["seed"] == 4
    with pytest.raises(ValueError):
        parse_request({"preset": ["nope"]})


def test_studio_preview_png():
    data = render_preview_png({"preset": ["rain-pond"], "small": ["1"]})
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_studio_export_png():
    data, name, ctype = export_bytes({"preset": "emerald-caustics", "format": "png", "resolution": "128x72"})
    assert name.endswith(".png") and ctype == "image/png" and data[:4] == b"\x89PNG"
    with pytest.raises(ValueError):
        export_bytes({"format": "avi"})


def test_studio_server_endpoints():
    server = create_studio_server("127.0.0.1", 0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(base + "/").read().decode()
        assert "WAVEFIELD" in html
        m = json.loads(urllib.request.urlopen(base + "/api/meta").read())
        assert len(m["presets"]) == 6
        png = urllib.request.urlopen(base + "/api/frame?preset=pacific-swell&small=1").read()
        assert png[:4] == b"\x89PNG"
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/api/frame?preset=bad")
        e.value.close()
        assert e.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/missing")
        e.value.close()
        assert e.value.code == 404
        req = urllib.request.Request(base + "/api/export", data=json.dumps(
            {"preset": "golden-harbor", "format": "png", "resolution": "96x54"}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        resp = urllib.request.urlopen(req)
        assert resp.headers["Content-Type"] == "image/png"
        resp.close()
    finally:
        server.shutdown()
        server.server_close()
