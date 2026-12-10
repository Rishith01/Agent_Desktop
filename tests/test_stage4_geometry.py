import math

import pytest

from backend.l2_perception.geometry import Rect, ScreenGeometry, ensure_dpi_awareness
from backend.l2_perception.grounding import HybridLocator
from backend.l2_perception.screen_capture import ScreenCapture
from backend.l2_perception.uia_tree import UIATree
from backend.l2_perception.vision_grounder import VisionGrounder
from backend.l5_execution.mcp_desktop import DesktopTools
from backend.l6_verification.loop_detector import LoopDetector
from backend.l6_verification.state_verifier import StateVerifier
from tests.desktop_fakes import FakeGateway, FakeInput, FakeScreen, FakeUIA, element

SCREENS = {
    "1080p@100%": ScreenGeometry(1920, 1080, scale=1.0),
    "1080p@125%": ScreenGeometry(1920, 1080, scale=1.25),
    "1440p@100%": ScreenGeometry(2560, 1440, scale=1.0),
    "1440p@150%": ScreenGeometry(2560, 1440, scale=1.5),
    "4k@150%": ScreenGeometry(3840, 2160, scale=1.5),
    "768p@100%": ScreenGeometry(1366, 768, scale=1.0),
}
PARAMS = pytest.mark.parametrize("g", SCREENS.values(), ids=SCREENS.keys())


@PARAMS
def test_corners_and_centre(g):
    assert g.from_norm(0, 0) == (0, 0)
    assert g.from_norm(1000, 1000) == (g.width - 1, g.height - 1)
    assert g.to_norm(0, 0) == (0, 0)
    assert g.to_norm(g.width - 1, g.height - 1) == (1000, 1000)
    cx, cy = g.from_norm(500, 500)
    assert abs(cx - (g.width - 1) / 2) <= 0.5 and abs(cy - (g.height - 1) / 2) <= 0.5


@PARAMS
def test_round_trip_error_is_below_one_grid_step(g):
    tol_x, tol_y = math.ceil(g.width / 1000), math.ceil(g.height / 1000)
    for px in range(0, g.width, 37):
        nx, _ = g.to_norm(px, 0)
        back, _ = g.from_norm(nx, 0)
        assert abs(back - px) <= tol_x
    for py in range(0, g.height, 23):
        _, ny = g.to_norm(0, py)
        _, back = g.from_norm(0, ny)
        assert abs(back - py) <= tol_y
    for n in range(0, 1001, 7):
        assert g.to_norm(*g.from_norm(n, n)) == (n, n) or g.width < 1001 or g.height < 1001


@PARAMS
def test_out_of_range_is_clamped(g):
    assert g.from_norm(-50, 2000) == (0, g.height - 1)
    assert g.to_norm(-10, g.height + 500) == (0, 1000)


@PARAMS
def test_logical_physical_conversion(g):
    lw, lh = g.logical_size
    assert g.logical_to_physical(lw, lh) == pytest.approx((g.width, g.height), abs=1)
    assert g.physical_to_logical(g.width, g.height) == (lw, lh)
    logical_button = Rect(100, 200, 180, 230)
    physical = g.logical_rect_to_physical(logical_button)
    assert physical.width == round(80 * g.scale)
    assert physical.left == round(100 * g.scale)


def test_known_scaling_values():
    assert SCREENS["1080p@125%"].logical_size == (1536, 864)
    assert SCREENS["1440p@150%"].logical_size == (1707, 960)
    assert SCREENS["4k@150%"].logical_size == (2560, 1440)
    assert SCREENS["1440p@150%"].logical_to_physical(1706, 959) == (2559, 1438)


@PARAMS
def test_rect_norm_round_trip(g):
    rect = Rect(g.width // 4, g.height // 3, g.width // 2, g.height // 2)
    back = g.norm_to_rect(*g.rect_to_norm(rect))
    step_x, step_y = math.ceil(g.width / 1000), math.ceil(g.height / 1000)
    assert abs(back.left - rect.left) <= step_x and abs(back.right - rect.right) <= step_x
    assert abs(back.top - rect.top) <= step_y and abs(back.bottom - rect.bottom) <= step_y


def test_offset_primary_origin():
    g = ScreenGeometry(1920, 1080, left=-1920, top=0)
    assert g.from_norm(0, 0) == (-1920, 0)
    assert g.to_norm(-1920 + 1919, 1079) == (1000, 1000)


def test_invalid_geometry_rejected():
    with pytest.raises(ValueError):
        ScreenGeometry(0, 1080)
    with pytest.raises(ValueError):
        ScreenGeometry(1920, 1080, scale=0)


def test_dpi_awareness_is_idempotent():
    first = ensure_dpi_awareness()
    assert ensure_dpi_awareness() == first


def desktop(g, uia_elements=(), vlm_reply='{"found": false}'):
    screen = FakeScreen(g)
    capture = ScreenCapture(screen)
    uia = UIATree(FakeUIA(uia_elements))
    gateway = FakeGateway([vlm_reply])
    inp = FakeInput()
    tools = DesktopTools(
        locator=HybridLocator(capture=capture, uia=uia, grounder=VisionGrounder(gateway)),
        input_backend=inp,
        verifier=StateVerifier(capture=capture, settle_s=0, timeout_s=0, poll_s=0),
        loop=LoopDetector(),
    )
    return tools, inp, gateway


@PARAMS
async def test_click_paths_land_on_same_physical_pixel(g):
    button = Rect(g.width // 2 - 40, g.height // 2 - 12, g.width // 2 + 40, g.height // 2 + 12)
    tools, inp, _ = desktop(g, [element("OK", button)])
    await tools.click(target="OK")
    uia_click = inp.events[-1]
    assert uia_click[1:3] == button.center

    nx, ny = g.to_norm(*button.center)
    tools, inp, gateway = desktop(g, vlm_reply=f'{{"found": true, "point": [{nx}, {ny}]}}')
    await tools.click(target="OK")
    vision_click = inp.events[-1]
    assert abs(vision_click[1] - button.center[0]) <= math.ceil(g.width / 1000)
    assert abs(vision_click[2] - button.center[1]) <= math.ceil(g.height / 1000)
    assert gateway.calls

    tools, inp, _ = desktop(g)
    await tools.click(x=nx, y=ny)
    assert inp.events[-1][1:3] == g.from_norm(nx, ny)
