import base64
import io

import pytest
from PIL import Image

from backend.l2_perception.geometry import Rect, ScreenGeometry
from backend.l2_perception.grounding import HybridLocator, TargetNotFoundError
from backend.l2_perception.screen_capture import (
    ScreenCapture,
    _primary,
    changed_fraction,
    dhash,
    hamming,
)
from backend.l2_perception.uia_tree import UIATree, diff_snapshots
from backend.l2_perception.vision_grounder import VisionGrounder, parse_grounding
from tests.desktop_fakes import FakeGateway, FakeScreen, FakeUIA, element

G = ScreenGeometry(1920, 1080, scale=1.25)


def test_dhash_and_hamming():
    screen = FakeScreen(G)
    base = screen.grab()
    assert hamming(dhash(base), dhash(screen.grab())) == 0
    screen.paint(Rect(0, 0, 960, 1080), (240, 240, 240))
    assert hamming(dhash(base), dhash(screen.grab())) >= 4


def test_changed_fraction_detects_small_regions():
    screen = FakeScreen(G)
    a = screen.grab()
    screen.paint(Rect(100, 100, 140, 120), (255, 255, 255))
    b = screen.grab()
    full = changed_fraction(a, b)
    assert 0 < full < 0.01
    assert changed_fraction(a.crop((90, 90, 150, 130)), b.crop((90, 90, 150, 130))) > 0.3
    assert changed_fraction(a, a.resize((10, 10))) == 1.0


def test_frame_from_capture_and_png():
    screen = FakeScreen(G)
    frame = ScreenCapture(screen).grab()
    assert frame.geometry == G
    png = frame.to_png(max_side=480)
    img = Image.open(io.BytesIO(png))
    assert img.size == (480, 270)
    url = frame.to_data_url(max_side=320)
    assert url.startswith("data:image/png;base64,")
    assert Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).size == (320, 180)
    crop = frame.crop(Rect(1900, 1070, 2000, 1200))
    assert crop.size == (20, 10)


def test_primary_monitor_selection():
    monitors = [
        {"left": -1920, "top": 0, "width": 3840, "height": 1080},
        {"left": -1920, "top": 0, "width": 1920, "height": 1080},
        {"left": 0, "top": 0, "width": 2560, "height": 1440},
    ]
    assert _primary(monitors)["width"] == 2560


ELEMENTS = [
    element("Save as", Rect(10, 10, 90, 30), rid="1"),
    element("Save", Rect(100, 10, 160, 30), rid="2"),
    element("Save", Rect(100, 50, 160, 70), "MenuItemControl", rid="3", enabled=False),
    element("Saved drafts folder", Rect(200, 10, 400, 30), "ListItemControl", rid="4"),
    element("Hidden save", Rect(0, 0, 0, 0), rid="5"),
    element("Offscreen Save", Rect(5, 5, 50, 50), rid="6", offscreen=True),
    element("File name", Rect(10, 80, 400, 100), "EditControl", rid="7", value="report.docx"),
    element("", Rect(10, 120, 50, 140), automation_id="btnSave", rid="8"),
]


async def test_uia_find_ranking_and_filters():
    tree = UIATree(FakeUIA(ELEMENTS))
    hits = await tree.find("save")
    assert [e.runtime_id for e in hits][:2] == ["2", "1"]
    assert "5" not in {e.runtime_id for e in hits} and "6" not in {e.runtime_id for e in hits}
    menu = await tree.find("Save", control_type="MenuItem")
    assert [e.runtime_id for e in menu] == ["3"]
    assert [e.runtime_id for e in await tree.find("btnSave")] == ["8"]
    assert [e.runtime_id for e in await tree.find("report.docx")] == ["7"]
    assert await tree.find("  ") == []
    assert await tree.find("save", bounds=Rect(500, 500, 600, 600)) == []
    assert [e.runtime_id for e in await tree.find("save as", bounds=Rect(0, 0, 50, 50))] == ["1"]


async def test_uia_failure_and_absence_are_soft():
    backend = FakeUIA(ELEMENTS)
    backend.fail = True
    assert await UIATree(backend).snapshot() is None
    assert await UIATree(backend).find("Save") == []
    assert not UIATree(None).available
    assert await UIATree(None).snapshot() is None


def test_snapshot_fingerprint_and_diff():
    from backend.l2_perception.uia_tree import UISnapshot

    a = UISnapshot("App", tuple(ELEMENTS[:3]))
    b = UISnapshot("App", tuple(ELEMENTS[:3]))
    assert a.fingerprint == b.fingerprint
    edited = element("File name", Rect(10, 80, 400, 100), "EditControl", rid="7", value="x")
    c = UISnapshot("App", (*ELEMENTS[:2], edited))
    assert a.fingerprint != c.fingerprint
    d = diff_snapshots(a, c)
    assert d["added"] == 1 and d["removed"] == 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"found": true, "point": [512, 300], "confidence": 0.9}', ((512, 300), None)),
        (
            'Sure! ```json\n{"found": true, "box": [100, 200, 50, 260], "confidence": 0.8}\n```',
            ((75, 230), (50, 200, 100, 260)),
        ),
        ('{"x": 1500, "y": -20}', ((1000, 0), None)),
        ('{"found": true, "point": [10.6, 20.4]}', ((11, 20), None)),
    ],
)
def test_parse_grounding_variants(text, expected):
    g = parse_grounding(text)
    assert g is not None
    assert (g.point, g.box) == expected


@pytest.mark.parametrize(
    "text",
    [
        '{"found": false}',
        "I cannot see it",
        '{"found": true, "point": [1, 2], "confidence": 0.1}',
        '{"found": true}',
        '{"found": true, "point": ["a", "b"]}',
    ],
)
def test_parse_grounding_rejects(text):
    assert parse_grounding(text) is None


async def test_vision_grounder_sends_image_to_vision_role():
    gateway = FakeGateway(['{"found": true, "point": [250, 750], "confidence": 0.7}'])
    frame = ScreenCapture(FakeScreen(G)).grab()
    result = await VisionGrounder(gateway, max_side=640).locate(frame, "the blue Submit button")
    assert result.point == (250, 750) and result.route == "fake-vlm"
    role, messages = gateway.calls[0]
    assert role == "vision"
    parts = messages[1]["content"]
    assert "the blue Submit button" in parts[0]["text"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


def locator(elements=(), reply='{"found": false}', uia=True):
    gateway = FakeGateway([reply])
    backend = FakeUIA(elements) if uia else None
    loc = HybridLocator(
        capture=ScreenCapture(FakeScreen(G)),
        uia=UIATree(backend),
        grounder=VisionGrounder(gateway),
    )
    return loc, gateway, backend


async def test_uia_first_vision_never_called_when_uia_finds_target():
    loc, gateway, backend = locator(ELEMENTS, '{"found": true, "point": [900, 900]}')
    target = await loc.locate("Save")
    assert target.source == "uia"
    assert target.point == Rect(100, 10, 160, 30).center
    assert target.element.runtime_id == "2"
    assert gateway.calls == []
    assert backend.calls == 1


@pytest.mark.parametrize("case", ["no_match", "uia_error", "uia_missing", "offscreen_only"])
async def test_vision_fallback_when_uia_cannot_help(case):
    reply = '{"found": true, "point": [500, 250], "box": [480, 240, 520, 260], "confidence": 0.9}'
    elements = ELEMENTS
    if case == "offscreen_only":
        elements = [element("Canvas", Rect(5000, 5000, 5100, 5100), rid="far")]
    loc, gateway, backend = locator(elements, reply, uia=case != "uia_missing")
    if case == "uia_error":
        backend.fail = True
    query = "Canvas" if case == "offscreen_only" else "Paint brush"
    target = await loc.locate(query)
    assert target.source == "vision"
    assert target.point == G.from_norm(500, 250)
    assert target.rect == G.norm_to_rect(480, 240, 520, 260)
    assert len(gateway.calls) == 1


async def test_not_found_anywhere():
    loc, _, _ = locator(ELEMENTS)
    with pytest.raises(TargetNotFoundError):
        await loc.locate("Paint brush")
    no_vlm = HybridLocator(capture=ScreenCapture(FakeScreen(G)), uia=UIATree(FakeUIA()))
    with pytest.raises(TargetNotFoundError):
        await no_vlm.locate("anything")
    with pytest.raises(ValueError):
        await no_vlm.locate("  ")


async def test_partially_visible_element_clicks_visible_part():
    edge = element("Edge button", Rect(1900, 500, 1980, 540), rid="edge")
    loc, _, _ = locator([edge])
    target = await loc.locate("Edge button")
    assert target.rect == Rect(1900, 500, 1920, 540)
    assert G.bounds.contains(*target.point)
