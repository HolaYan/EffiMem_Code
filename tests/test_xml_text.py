"""vagent/memory/xml_text.py: reading, distilling and coverage of AndroTMem UI-hierarchy XML."""
from __future__ import annotations

from vagent.memory.xml_text import coverage, coverage_detail, distill, parse_nodes, read_xml

W, H = 1080, 2400


def _node(bounds, text="", desc="", cls="android.widget.TextView", children="", **kw):
    extra = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
    attrs = (f'index="0" text="{text}" resource-id="" class="{cls}" package="com.example.shop" '
             f'content-desc="{desc}" bounds="{bounds}" {extra}')
    return f"<node {attrs}>{children}</node>" if children else f"<node {attrs} />"


def _screen(*children):
    root = _node(f"[0,0][{W},{H}]", cls="android.widget.FrameLayout", children="".join(children))
    return f"<?xml version='1.0' encoding='UTF-8' standalone='yes' ?><hierarchy rotation=\"0\">{root}</hierarchy>"


TEXT_SCREEN = _screen(
    _node("[40,300][1040,400]", text="\u8ba2\u5355\u8be6\u60c5"),
    _node("[40,500][1040,600]", text="AirPods Pro 2 &amp; \u5145\u7535\u76d2"),
    _node("[40,700][540,800]", text="¥1599"),
    _node("[40,700][540,800]", text="¥1599"),  # exact duplicate
    _node("[40,900][1040,1000]", desc="\u5206\u4eab\u6309\u94ae", cls="android.widget.ImageButton"),
    _node("[40,1100][1040,1200]", text="\u641c\u7d22\u5546\u54c1", cls="android.widget.EditText"),
    _node("[40,1300][540,1400]", text="\u9ed8\u8ba4\u5730\u5740", checkable="true", checked="true"),
    _node("[40,2500][540,2600]", text="\u5c4f\u5e55\u5916"),  # off screen
    _node("[40,1500][540,1600]", text="\u9690\u85cf", visible_to_user="false"),
)
PHOTO_SCREEN = _screen(
    _node("[0,200][1080,1800]", cls="android.widget.ImageView"),
    _node("[40,1900][1040,2000]", text="¥1599"),
)
WEBVIEW_SCREEN = _screen(_node(f"[0,0][{W},{H}]", cls="android.webkit.WebView"))


def test_read_xml_string_path_missing(tmp_path):
    assert read_xml(TEXT_SCREEN) == TEXT_SCREEN
    (tmp_path / "s.xml").write_text(TEXT_SCREEN)
    assert read_xml("s.xml", root=tmp_path) == TEXT_SCREEN
    assert read_xml(str(tmp_path / "s.xml")) == TEXT_SCREEN
    assert read_xml(None) is None and read_xml("") is None and read_xml("  ") is None
    assert read_xml("nope.xml", root=tmp_path) is None


def test_parse_leaf_detection():
    nodes = parse_nodes(TEXT_SCREEN)
    assert not nodes[0].is_leaf  # the root FrameLayout has children
    assert all(n.is_leaf for n in nodes[1:])


def test_distill_keeps_visible_text_in_order_dedups_and_marks():
    d = distill(TEXT_SCREEN)
    assert d.lines == ["\u8ba2\u5355\u8be6\u60c5", "AirPods Pro 2 & \u5145\u7535\u76d2", "¥1599", "\u5206\u4eab\u6309\u94ae", "[input] \u641c\u7d22\u5546\u54c1", "\u9ed8\u8ba4\u5730\u5740 [checked]"]
    assert d.text.splitlines()[0] == "app: com.example.shop"
    assert "\u5c4f\u5e55\u5916" not in d.text and "\u9690\u85cf" not in d.text
    assert d.package == "com.example.shop" and d.screen == (W, H) and not d.truncated


def test_distill_cap():
    d = distill(TEXT_SCREEN, max_chars=30)
    assert d.truncated and d.n_chars <= 30
    d = distill(TEXT_SCREEN, max_chars=45)  # room for part of the next line: cut with an ellipsis
    assert d.truncated and d.n_chars <= 45 and d.text.endswith("…")
    assert distill(None).text == "" and distill("").n_nodes == 0
    assert distill(WEBVIEW_SCREEN).text == ""  # no visible text: empty, not just "app: ..."


def test_coverage_text_vs_photo_vs_webview():
    c_text, c_photo, c_web = coverage(TEXT_SCREEN), coverage(PHOTO_SCREEN), coverage(WEBVIEW_SCREEN)
    assert c_text == 1.0          # no visual-only regions
    assert 0 < c_photo < 0.2      # a large photo dominates
    assert c_web == 0.0           # a WebView with nothing in the tree
    assert coverage(None) == 0.0
    d = coverage_detail(PHOTO_SCREEN)
    assert d["visual_area"] > d["text_area"] > 0 and d["screen"] == [W, H]


def test_labelled_image_counts_as_text():
    s = _screen(_node("[0,200][1080,1800]", desc="\u5546\u54c1\u4e3b\u56fe：AirPods", cls="android.widget.ImageView"))
    assert coverage(s) == 1.0
