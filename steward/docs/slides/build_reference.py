"""Build the pandoc reference deck (fonts, colours, layouts) from pandoc's default one.

Usage: python3 build_reference.py [reference.pptx]
"""

import os
import subprocess
import sys
import tempfile

from lxml import etree
from pptx import Presentation
from pptx.enum.shapes import PP_PLACEHOLDER
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Inches

LATIN_FONT = "Arial"
EA_FONT = os.environ.get("DECK_FONT", "PingFang SC")
NAVY, INK, BLUE, TEAL, AMBER, ON_DARK = "14213D", "1F2937", "2563EB", "0D9488", "C26A06", "C9D3E6"
LINK = "8AB4F8"  # readable on the navy title slide
BODY_SIZES = {1: 1400, 2: 1200, 3: 1100}
TABLE_SIZE = 1250
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"


def patch_theme(prs):
    part = prs.slide_master.part.part_related_by(RT.THEME)
    xml = part.blob.decode("utf-8")
    for old, new in [
        ('<a:latin typeface="Calibri"/><a:ea typeface=""/>',
         f'<a:latin typeface="{LATIN_FONT}"/><a:ea typeface="{EA_FONT}"/>'),
        ('<a:font script="Hans" typeface="宋体"/>', f'<a:font script="Hans" typeface="{EA_FONT}"/>'),
        ('<a:dk2><a:srgbClr val="1F497D"/>', f'<a:dk2><a:srgbClr val="{NAVY}"/>'),
        ('<a:accent1><a:srgbClr val="4F81BD"/>', f'<a:accent1><a:srgbClr val="{BLUE}"/>'),
        ('<a:accent2><a:srgbClr val="C0504D"/>', f'<a:accent2><a:srgbClr val="{TEAL}"/>'),
        ('<a:accent3><a:srgbClr val="9BBB59"/>', f'<a:accent3><a:srgbClr val="{AMBER}"/>'),
        ('<a:hlink><a:srgbClr val="0000FF"/>', f'<a:hlink><a:srgbClr val="{LINK}"/>'),
    ]:
        if old not in xml:
            raise SystemExit(f"pandoc reference theme changed; missing {old}")
        xml = xml.replace(old, new)
    part._blob = xml.encode("utf-8")


def set_color(def_rpr, rgb):
    for fill in def_rpr.findall(qn("a:solidFill")):
        def_rpr.remove(fill)
    fill = etree.Element(qn("a:solidFill"))
    etree.SubElement(fill, qn("a:srgbClr")).set("val", rgb)
    def_rpr.insert(0, fill)


def set_spacing(ppr, line_pct, before_pts):
    for tag in ("a:lnSpc", "a:spcBef"):
        for old in ppr.findall(qn(tag)):
            ppr.remove(old)
    before = etree.Element(qn("a:spcBef"))
    etree.SubElement(before, qn("a:spcPts")).set("val", str(before_pts))
    ppr.insert(0, before)
    line = etree.Element(qn("a:lnSpc"))
    etree.SubElement(line, qn("a:spcPct")).set("val", str(line_pct))
    ppr.insert(0, line)


def patch_text_styles(prs):
    styles = prs.slide_master._element.find(qn("p:txStyles"))
    title = styles.find(qn("p:titleStyle")).find(qn("a:lvl1pPr"))
    title.set("algn", "l")
    title_rpr = title.find(qn("a:defRPr"))
    title_rpr.set("sz", "2600")
    title_rpr.set("b", "1")
    set_color(title_rpr, NAVY)

    body = styles.find(qn("p:bodyStyle"))
    for level in range(1, 10):
        ppr = body.find(qn(f"a:lvl{level}pPr"))
        ppr.set("marL", str(228600 * level))
        ppr.set("indent", "-228600")
        set_spacing(ppr, 112000, 700 if level == 1 else 300)
        rpr = ppr.find(qn("a:defRPr"))
        rpr.set("sz", str(BODY_SIZES.get(level, 1000)))
        set_color(rpr, INK)

    # Table cells take their size from one of these two, depending on the application.
    for default in (prs.element.find(qn("p:defaultTextStyle")), styles.find(qn("p:otherStyle"))):
        for rpr in default.iter(qn("a:defRPr")):
            if rpr.get("sz"):
                rpr.set("sz", str(TABLE_SIZE))


def place(shape, x, y, w, h):
    shape.left, shape.top, shape.width, shape.height = Inches(x), Inches(y), Inches(w), Inches(h)


def inherit_master_text(shape):
    """Drop a layout placeholder's own text style so the master style applies."""
    body = shape._element.find(qn("p:txBody"))
    for child in list(body.find(qn("a:lstStyle"))):
        body.find(qn("a:lstStyle")).remove(child)
    body_pr = body.find(qn("a:bodyPr"))
    for name in list(body_pr.attrib):
        del body_pr.attrib[name]
    for child in list(body_pr):
        body_pr.remove(child)


def level_style(shape, align, size, bold, rgb):
    lst = shape._element.find(qn("p:txBody")).find(qn("a:lstStyle"))
    for child in list(lst):
        lst.remove(child)
    ppr = etree.SubElement(lst, qn("a:lvl1pPr"))
    ppr.set("marL", "0")
    ppr.set("indent", "0")
    ppr.set("algn", align)
    etree.SubElement(ppr, qn("a:buNone"))
    rpr = etree.SubElement(ppr, qn("a:defRPr"))
    rpr.set("sz", str(size))
    rpr.set("b", "1" if bold else "0")
    set_color(rpr, rgb)


def accent_bar(x, y, w, h, shape_id):
    emu = [int(Inches(v)) for v in (x, y, w, h)]
    return etree.fromstring(
        f'<p:sp xmlns:p="{P_NS}" xmlns:a="{A_NS}"><p:nvSpPr><p:cNvPr id="{shape_id}" name="Accent Bar"/>'
        f'<p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{emu[0]}" y="{emu[1]}"/>'
        f'<a:ext cx="{emu[2]}" cy="{emu[3]}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        f'<a:solidFill><a:srgbClr val="{BLUE}"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr></p:sp>')


def add_shape_xml(owner, xml):
    tree = owner._element.find(qn("p:cSld")).find(qn("p:spTree"))
    tree.insert(2, xml)


def patch_layouts(prs):
    master = prs.slide_master
    add_shape_xml(master, accent_bar(0.5, 0.3, 0.07, 0.56, 900))
    for shape in master.placeholders:
        kind = shape.placeholder_format.type
        if kind == PP_PLACEHOLDER.TITLE:
            place(shape, 0.68, 0.22, 8.82, 0.72)
        elif kind == PP_PLACEHOLDER.BODY:
            place(shape, 0.5, 1.05, 9.0, 4.25)

    layouts = {layout.name: layout for layout in prs.slide_layouts}
    for name in ("Title and Content", "Two Content", "Comparison", "Title Only", "Content with Caption"):
        for shape in layouts[name].placeholders:
            if shape.placeholder_format.type == PP_PLACEHOLDER.TITLE:
                place(shape, 0.68, 0.22, 8.82, 0.72)
    place(layouts["Title and Content"].placeholders[1], 0.5, 1.05, 9.0, 4.25)

    # Text on top, figure or table underneath, both at full width.
    caption = layouts["Content with Caption"]
    for shape in caption.placeholders:
        kind = shape.placeholder_format.type
        if kind == PP_PLACEHOLDER.TITLE:
            inherit_master_text(shape)
        elif kind == PP_PLACEHOLDER.BODY:
            inherit_master_text(shape)
            place(shape, 0.5, 1.02, 9.0, 1.55)
        elif kind == PP_PLACEHOLDER.OBJECT:
            place(shape, 0.5, 2.72, 9.0, 2.6)

    title = layouts["Title Slide"]
    c_sld = title._element.find(qn("p:cSld"))
    background = etree.fromstring(
        f'<p:bg xmlns:p="{P_NS}" xmlns:a="{A_NS}"><p:bgPr><a:solidFill><a:srgbClr val="{NAVY}"/>'
        f'</a:solidFill><a:effectLst/></p:bgPr></p:bg>')
    c_sld.insert(0, background)
    title._element.set("showMasterSp", "0")
    # The subtitle box holds subtitle, repository link, a blank line and the author; the date
    # placeholder sits directly under the author.
    add_shape_xml(title, accent_bar(0.62, 1.55, 0.09, 2.3, 901))
    for shape in title.placeholders:
        kind = shape.placeholder_format.type
        if kind == PP_PLACEHOLDER.CENTER_TITLE:
            place(shape, 0.9, 1.45, 8.4, 0.8)
            level_style(shape, "l", 3200, True, "FFFFFF")
        elif kind == PP_PLACEHOLDER.SUBTITLE:
            place(shape, 0.9, 2.3, 8.4, 1.4)
            level_style(shape, "l", 1500, False, ON_DARK)
        elif kind == PP_PLACEHOLDER.DATE:
            place(shape, 0.9, 3.5, 8.4, 0.36)
            level_style(shape, "l", 1500, False, ON_DARK)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "reference.pptx")
    with tempfile.TemporaryDirectory() as tmp:
        default = os.path.join(tmp, "default.pptx")
        subprocess.run(["pandoc", "-o", default, "--print-default-data-file", "reference.pptx"], check=True)
        prs = Presentation(default)
        patch_theme(prs)
        patch_text_styles(prs)
        patch_layouts(prs)
        prs.save(out)
    print(out)


if __name__ == "__main__":
    main()
