"""Draw the hand-laid-out "Steward 与 System 1 指令集" deck and export its diagrams.

Usage: python3 build_deck.py [--figures DIR] [output.pptx]
--figures renders the deck through LibreOffice and writes the diagrams used by the Markdown
deck as PNG files. Set DECK_FONT to override the East Asian typeface (default: PingFang SC).
"""

import argparse
import os
import subprocess
import tempfile

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

FONT = os.environ.get("DECK_FONT", "PingFang SC")
LATIN_FONT = "Arial"
DECK_TITLE = "Steward 与 System 1 指令集"
AUTHOR = "Liao Heng"
DATE = "2026 年 12 月 25 日"
REPO = "github.com/hengliao1972/steward"

NAVY = RGBColor(0x14, 0x21, 0x3D)
INK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x6B, 0x72, 0x80)
LINE = RGBColor(0xD1, 0xD5, 0xDB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PANEL = RGBColor(0xF7, 0xF8, 0xFA)
GRAY_T = RGBColor(0xEE, 0xF0, 0xF3)
BLUE = RGBColor(0x25, 0x63, 0xEB)
BLUE_T = RGBColor(0xE8, 0xEF, 0xFD)
TEAL = RGBColor(0x0D, 0x94, 0x88)
TEAL_T = RGBColor(0xE1, 0xF4, 0xF1)
AMBER = RGBColor(0xC2, 0x6A, 0x06)
AMBER_T = RGBColor(0xFC, 0xEF, 0xDC)
ON_DARK = RGBColor(0xC9, 0xD3, 0xE6)
LINK = RGBColor(0x8A, 0xB4, 0xF8)

LEFT, CENTER, RIGHT = PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.RIGHT
TOP, MIDDLE = MSO_ANCHOR.TOP, MSO_ANCHOR.MIDDLE


def P(text, size=14, bold=False, color=INK, align=LEFT, after=0, spacing=1.12, runs=None):
    """Describe one paragraph; `runs` is a list of (text, overrides) for mixed styles."""
    return dict(text=text, size=size, bold=bold, color=color, align=align, after=after,
                spacing=spacing, runs=runs)


def style_run(run, size, bold, color):
    font = run.font
    font.size = Pt(size)
    font.bold = bold
    font.color.rgb = color
    font.name = LATIN_FONT
    r_pr = run._r.get_or_add_rPr()
    east_asian = etree.Element(qn("a:ea"))
    east_asian.set("typeface", FONT)
    r_pr.find(qn("a:latin")).addnext(east_asian)


def fill_text(frame, paras, anchor=TOP, margins=(0.0, 0.0, 0.0, 0.0)):
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left, frame.margin_top, frame.margin_right, frame.margin_bottom = (
        Inches(m) for m in margins)
    for index, spec in enumerate(paras):
        para = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        para.alignment = spec["align"]
        para.line_spacing = spec["spacing"]
        para.space_after = Pt(spec["after"])
        for text, override in spec["runs"] or [(spec["text"], {})]:
            run = para.add_run()
            run.text = text
            style_run(run, override.get("size", spec["size"]), override.get("bold", spec["bold"]),
                      override.get("color", spec["color"]))


def text(slide, x, y, w, h, paras, anchor=TOP):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    fill_text(shape.text_frame, paras, anchor)
    return shape


def box(slide, x, y, w, h, fill=None, line=None, paras=None, anchor=MIDDLE, radius=0.09,
        line_w=1.0, margins=(0.14, 0.07, 0.14, 0.07), kind=MSO_SHAPE.ROUNDED_RECTANGLE):
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.shadow.inherit = False
    shape._element.find(qn("p:style")).find(qn("a:effectRef")).set("idx", "0")
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_w)
    if kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        shape.adjustments[0] = min(0.5, radius / min(w, h))
    if paras:
        fill_text(shape.text_frame, paras, anchor, margins)
    return shape


def arrow(slide, x1, y1, x2, y2, color=MUTED, width=1.5, dash=False, both=False):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2),
                                      Inches(y2))
    line.line.color.rgb = color
    line.line.width = Pt(width)
    if dash:
        line.line.dash_style = MSO_LINE.DASH
    ln = line.line._get_or_add_ln()
    for tag in (["a:headEnd"] if both else []) + ["a:tailEnd"]:
        end = etree.SubElement(ln, qn(tag))
        end.set("type", "triangle")
        end.set("w", "med")
        end.set("len", "med")
    return line


def chrome(prs, title, subtitle, number):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box(slide, 0.5, 0.36, 0.09, 0.76, fill=BLUE, kind=MSO_SHAPE.RECTANGLE)
    text(slide, 0.74, 0.28, 11.9, 0.55, [P(title, 28, bold=True, color=NAVY)])
    text(slide, 0.74, 0.84, 11.9, 0.32, [P(subtitle, 13, color=MUTED)])
    text(slide, 0.5, 7.08, 6.0, 0.25, [P(DECK_TITLE, 10, color=MUTED)])
    text(slide, 11.83, 7.08, 1.0, 0.25, [P(str(number), 10, color=MUTED, align=RIGHT)])
    return slide


def slide_title(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box(slide, 0, 0, 13.333, 7.5, fill=NAVY, kind=MSO_SHAPE.RECTANGLE)
    box(slide, 0.8, 1.95, 0.12, 3.5, fill=BLUE, kind=MSO_SHAPE.RECTANGLE)
    text(slide, 1.15, 1.88, 7.9, 0.8, [P(DECK_TITLE, 36, bold=True, color=WHITE)])
    text(slide, 1.15, 2.7, 7.4, 0.5,
         [P("Steward and System 1 Instruction Set", 20, color=ON_DARK)])
    text(slide, 1.15, 3.3, 7.4, 0.4,
         [P("系统架构  ·  Ego 系统三层角色  ·  指令集设计假设", 15, color=ON_DARK)])
    link = text(slide, 1.15, 3.8, 7.4, 0.4, [P(REPO, 15, color=LINK)])
    link.click_action.hyperlink.address = "https://" + REPO
    text(slide, 1.15, 4.6, 7.4, 0.4, [P(AUTHOR, 17, bold=True, color=WHITE)])
    text(slide, 1.15, 5.0, 7.4, 0.4, [P(DATE, 15, color=ON_DARK)])
    layers = [("System 2", "大脑", BLUE), ("System 1", "小脑", TEAL), ("System 0", "机器", AMBER)]
    for index, (name, role, color) in enumerate(layers):
        y = 2.05 + index * 1.2
        box(slide, 9.2, y, 3.2, 0.9, fill=color, paras=[P("", 18, align=CENTER, runs=[
            (name, dict(bold=True, color=WHITE)), ("   " + role, dict(color=WHITE, size=15))])])
    text(slide, 9.2, 2.97, 3.2, 0.26, [P("指令集", 11, color=ON_DARK, align=CENTER)])
    text(slide, 9.2, 4.17, 3.2, 0.26, [P("Sensor / Actuator 接口", 11, color=ON_DARK, align=CENTER)])


def slide_architecture(prs):
    slide = chrome(prs, "Steward 系统架构", "仿真与观察平面掌握 Ground Truth；Ego 系统只经传感器与执行器通道接触世界", 2)

    box(slide, 0.5, 1.35, 6.7, 5.2, fill=PANEL, line=LINE, radius=0.12)
    text(slide, 0.75, 1.45, 6.2, 0.3, [P("Steward 仿真与观察平面（可读 GT）", 13, bold=True, color=NAVY)])
    box(slide, 0.75, 1.85, 2.2, 0.95, fill=WHITE, line=LINE, paras=[
        P("Asset Library", 13, bold=True, align=CENTER),
        P("版本化资产库与校验", 11, color=MUTED, align=CENTER)])
    box(slide, 3.1, 1.85, 3.85, 0.95, fill=BLUE_T, line=BLUE, paras=[
        P("WH · World Harness（DSH）", 13, bold=True, align=CENTER),
        P("资产构建 / 场景编排 / 扰动注入 / 任务派发", 11, color=MUTED, align=CENTER)])
    box(slide, 0.75, 2.95, 6.2, 0.42, fill=WHITE, line=LINE, paras=[
        P("WCA · World Control API：资产、扰动、触发器、时钟", 11.5, align=CENTER)])
    box(slide, 0.75, 3.52, 6.2, 0.85, fill=WHITE, line=LINE, paras=[
        P("WSim · 世界仿真器", 13, bold=True, align=CENTER),
        P("MuJoCo 世界物理，GT 的唯一来源", 11, color=MUTED, align=CENTER)])
    box(slide, 0.75, 4.52, 6.2, 0.85, fill=WHITE, line=LINE, paras=[
        P("Sensor Renderer", 13, bold=True, align=CENTER),
        P("按机器人视角渲染 RGB-D、编码器，叠加噪声模型", 11, color=MUTED, align=CENTER)])
    box(slide, 0.75, 5.52, 6.2, 0.85, fill=WHITE, line=LINE, paras=[
        P("Observer & Evaluator · Recorder", 13, bold=True, align=CENTER),
        P("对比 GT 与 ES 的误差，计算任务 KPI，记录轨迹", 11, color=MUTED, align=CENTER)])

    box(slide, 8.8, 1.35, 4.03, 5.2, fill=PANEL, line=LINE, radius=0.12)
    text(slide, 9.0, 1.45, 3.7, 0.3, [P("Ego 系统（每个机器人一套，不可读 GT）", 12, bold=True, color=NAVY)])
    box(slide, 9.05, 1.85, 3.53, 0.95, fill=BLUE_T, line=BLUE, paras=[
        P("EH · Ego Harness（DSH）", 13, bold=True, align=CENTER),
        P("任务理解 / 长时规划 / 技能编排", 11, color=MUTED, align=CENTER)])
    arrow(slide, 9.75, 2.8, 9.75, 3.52, color=NAVY, both=True)
    text(slide, 9.9, 3.0, 2.7, 0.3, [P("Ego API：预测凭据 → 技能执行", 10.5, color=NAVY)])
    box(slide, 9.05, 3.52, 3.53, 2.85, fill=TEAL_T, line=TEAL, paras=[
        P("ER · Ego Runtime", 13, bold=True, align=CENTER),
        P("实时部分，不含 LLM", 11, color=MUTED, align=CENTER, after=7),
        P("感知 → ES（自我态）", 11.5, align=CENTER, after=3),
        P("ESim 预测动作后果", 11.5, align=CENTER, after=3),
        P("运动规划 → 技能执行", 11.5, align=CENTER, after=3),
        P("安全监督", 11.5, align=CENTER, after=3),
        P("Sensor HAL / Actuator HAL", 11.5, align=CENTER)])

    channels = [
        (2.32, "指令通道", False, True, BLUE),
        (3.95, "执行器通道", False, False, TEAL),
        (4.95, "传感器通道", False, True, TEAL),
        (5.95, "遥测通道（只读）", True, False, MUTED),
    ]
    for y, label, dash, rightward, color in channels:
        x1, x2 = (6.95, 9.05) if rightward else (9.05, 6.95)
        arrow(slide, x1, y, x2, y, color=color, dash=dash)
        text(slide, 7.2, y - 0.3, 1.6, 0.26, [P(label, 10.5, color=color, align=CENTER)])

    text(slide, 0.5, 6.68, 12.33, 0.3, [P(
        "信息隔离：机器人读不到 GT    ·    智能体负责意图，实时进程负责执行    ·    对 DeepSeek Harness 零侵入",
        12, color=NAVY, align=CENTER)])


def card(slide, x, y, w, h, color, tag, name, sub, body):
    box(slide, x, y, w, h, fill=PANEL, line=LINE, radius=0.1)
    box(slide, x, y, w, 0.09, fill=color, kind=MSO_SHAPE.RECTANGLE)
    text(slide, x + 0.22, y + 0.24, w - 0.44, 0.3, [P(tag, 10.5, bold=True, color=color)])
    text(slide, x + 0.22, y + 0.52, w - 0.44, 0.4, [P(name, 17, bold=True, color=NAVY)])
    text(slide, x + 0.22, y + 0.9, w - 0.44, 0.3, [P(sub, 11, color=MUTED)])
    text(slide, x + 0.22, y + 1.27, w - 0.44, h - 1.4, [P(body, 12.5, spacing=1.2)])


def slide_components(prs):
    slide = chrome(prs, "主要构成部分", "两个平面、两类 Harness、一个实时运行时，加上本体与评测", 3)
    cards = [
        (NAVY, "Steward 平面", "WSim 与 Sensor Renderer", "World Simulator",
         "推进世界物理，是 GT 的唯一来源；为每个机器人渲染带噪声的 RGB-D 与编码器读数，执行机器人发出的动作。"),
        (NAVY, "Steward 平面", "World Harness", "WH · 每个世界一个 DSH 实例",
         "用自然语言和代码构建资产、编排场景，并在运行中注入扰动；经 WCA 操作世界，不进入物理回路。"),
        (NAVY, "Steward 平面", "Observer 与 Recorder", "评估与记录",
         "只读对比 GT 与各机器人的 Ego-State，度量覆盖缺失、估计误差和过时状态；记录轨迹与会话日志。"),
        (BLUE, "Ego 系统", "Ego Harness", "EH · 每个机器人一个 DSH 实例",
         "理解任务、做长时规划和技能编排；只能经 Ego API 感知和行动，通用的 shell、文件、网页工具已禁用。"),
        (TEAL, "Ego 系统", "Ego Runtime", "ER · 实时部分，不含 LLM",
         "感知与状态估计维护 Ego-State；ESim 预测动作后果并给出预测凭据；运动规划、技能执行和安全监督。"),
        (AMBER, "本体与评测", "Embodiments 与 Benchmark", "机器人定义、外部场景、RSI",
         "steward-bot、cobot-magic、agilex-usd 等本体定义；LIBERO、RoboCasa、RoboTwin 等外部场景适配；Doro 控制器与 RSI 迭代。"),
    ]
    for index, spec in enumerate(cards):
        x = 0.5 + (index % 3) * 4.19
        y = 1.4 + (index // 3) * 2.72
        card(slide, x, y, 3.95, 2.55, *spec)


def slide_layers(prs):
    slide = chrome(prs, "Ego 系统的三层角色", "大脑（System 2）、小脑（System 1）、机器（System 0）", 4)
    for x, w, label in [(0.5, 2.3, "层"), (2.92, 5.3, "角色"), (8.34, 4.49, "在 Steward 中的对应")]:
        text(slide, x + 0.05, 1.3, w, 0.28, [P(label, 11, bold=True, color=MUTED)])

    layers = [
        (1.62, 1.3, BLUE, BLUE_T, "System 2", "大脑",
         "理解任务意图并做长时规划，把意图转换为指令序列；依据闭环结果调整后续指令。",
         ["Ego Harness、Doro 控制器", "LLM / VLM 驱动，以秒计", "控制台可选用 Sys-2 模型"]),
        (3.34, 1.3, TEAL, TEAL_T, "System 1", "小脑",
         "执行指令：把每条指令及其多模态参数转换为连续动作。采用 World Action Model 或 VLA 这类架构。",
         ["Ego Runtime 的运动规划与技能执行", "已有 navigate、pick、place 等技能动词"]),
        (5.06, 1.5, AMBER, AMBER_T, "System 0", "机器",
         "提供底层 sensor、actuator 接口，机器人本体的基本组件，以及本体整体的定义描述和仿真建模。",
         ["Sensor / Actuator HAL、机器人端口", "embodiments/*.yaml 本体定义", "MJCF / USD 模型，WSim 仿真"]),
    ]
    for y, h, color, tint, name, role, duty, mapping in layers:
        box(slide, 0.5, y, 2.3, h, fill=color, paras=[
            P(name, 20, bold=True, color=WHITE, align=CENTER),
            P(role, 15, color=WHITE, align=CENTER)])
        box(slide, 2.92, y, 5.3, h, fill=tint, paras=[P(duty, 13, spacing=1.2)],
            margins=(0.22, 0.08, 0.22, 0.08))
        box(slide, 8.34, y, 4.49, h, fill=WHITE, line=LINE, margins=(0.2, 0.08, 0.2, 0.08), paras=[
            P(line, 12, bold=index == 0, color=NAVY if index == 0 else INK, after=3)
            for index, line in enumerate(mapping)])

    for y, color, label in [
        (2.92, TEAL, "指令集：System 2 与 System 1 之间的接口（本文主题）"),
        (4.64, AMBER, "Sensor / Actuator 接口：System 1 与 System 0 之间的接口"),
    ]:
        arrow(slide, 1.65, y + 0.04, 1.65, y + 0.38, color=color, width=2.0, both=True)
        text(slide, 2.92, y, 9.9, 0.42, [P(label, 12.5, bold=True, color=color)], anchor=MIDDLE)

    text(slide, 0.5, 6.66, 12.33, 0.3, [P(
        "三层的时间尺度不同：上层延迟不能阻塞下层，下层在上层思考时照常运行。", 12, color=MUTED)])


def slide_instruction(prs):
    slide = chrome(prs, "System 1 指令集：System 2 与 System 1 的接口", "类比 CPU 指令集：有限的指令，丰富的参数", 5)

    text(slide, 0.5, 1.4, 5.9, 0.35, [P("类比 CPU", 16, bold=True, color=NAVY)])
    rows = [
        ("程序与编译器", "System 2 · 大脑", "把意图转换为指令序列", BLUE, BLUE_T),
        ("指令集（ISA）", "System 1 指令集", "有限指令 + 多模态参数", NAVY, GRAY_T),
        ("处理器实现", "System 1 模型", "World Action Model / VLA", TEAL, TEAL_T),
        ("硬件电路", "System 0 · 机器", "sensor、actuator 与本体", AMBER, AMBER_T),
    ]
    for index, (cpu, name, note, color, tint) in enumerate(rows):
        y = 1.9 + index * 0.93
        box(slide, 0.5, y, 2.05, 0.78, fill=WHITE, line=LINE, paras=[P(cpu, 13, align=CENTER)])
        text(slide, 2.55, y, 0.5, 0.78, [P("≈", 18, color=MUTED, align=CENTER)], anchor=MIDDLE)
        box(slide, 3.05, y, 3.35, 0.78, fill=tint, line=color, paras=[
            P(name, 13, bold=True, color=color, align=CENTER),
            P(note, 11, color=INK, align=CENTER)])

    text(slide, 6.9, 1.4, 5.93, 0.35, [P("一条指令 = 操作码 + 多模态参数", 16, bold=True, color=NAVY)])
    box(slide, 6.9, 1.9, 5.93, 3.57, fill=PANEL, line=LINE, radius=0.1)
    text(slide, 7.12, 2.1, 1.0, 0.5, [P("操作码", 12.5, bold=True, color=MUTED)], anchor=MIDDLE)
    box(slide, 8.15, 2.1, 4.45, 0.5, fill=NAVY, paras=[
        P("有限、最小的指令集合中的一条", 12.5, bold=True, color=WHITE, align=CENTER)])
    text(slide, 7.12, 2.8, 1.0, 0.75, [
        P("参数", 12.5, bold=True, color=MUTED), P("包括且不限于", 9.5, color=MUTED)])
    chips = [
        ("坐标", GRAY_T), ("速度", GRAY_T), ("力", GRAY_T), ("几何信息", GRAY_T),
        ("操作对象的图像", TEAL_T), ("Segmentation mask", TEAL_T),
    ]
    for index, (label, tint) in enumerate(chips):
        x = 8.15 + (index % 2) * 2.3
        y = 2.8 + (index // 2) * 0.62
        box(slide, x, y, 2.15, 0.48, fill=tint, paras=[P(label, 12, align=CENTER)])
    box(slide, 8.15, 4.66, 4.45, 0.48, fill=TEAL_T, paras=[
        P("触觉传感器图像：代表预期的接触力", 12, align=CENTER)])

    box(slide, 0.5, 5.75, 12.33, 0.85, fill=AMBER_T, radius=0.1, margins=(0.25, 0.06, 0.25, 0.06),
        paras=[P("", 12.5, spacing=1.2, runs=[
            ("Steward 现状  ", dict(bold=True, color=AMBER)),
            ("各本体的 control_face 已声明 verbs（如 navigate、pick、place、open、close）和 primitives"
             "（如 base_pose、lift、reach、gripper），可作为指令集设计的起点。", {})])])


def slide_properties(prs):
    slide = chrome(prs, "指令集的六个设计假设", "像 CPU 指令集一样：小而完备，可验证，可训练", 6)
    items = [
        ("A", "最小集合", "指令是一个有限的最小集合，不是完全开放的无限集合，例如不接受任意的自然语言描述。"),
        ("B", "多模态参数", "每条指令可带丰富的参数：坐标、速度、力、几何信息，以及 System 1 所需的对象图像、"
                          "segmentation mask、触觉图像等。"),
        ("C", "表达力与完备性", "类比图灵完备：指令序列可表达机器物理能力范围内的全部动作。物理能力具备时，"
                             "应能表达梅西在球场、李宁在体操比赛中的动作序列。"),
        ("D", "可反向映射", "给定一段视频，例如梅西的足球比赛，可通过视觉算法反向生成完成其中动作的指令序列。"),
        ("E", "可单独验证", "针对有限指令集搜集、生成数据，持续强化训练 System 1；用成功率和精度度量 "
                          "System 1 当前的水平。"),
        ("F", "支撑 System 2 训练", "指引大脑模型把意图转换为指令序列；System 2 也可被强化训练，"
                                 "增强全系统闭环后达成的能力。"),
    ]
    for index, (letter, name, body) in enumerate(items):
        x = 0.5 + (index % 3) * 4.19
        y = 1.4 + (index // 3) * 2.72
        color = TEAL if letter in "ABC" else BLUE
        box(slide, x, y, 3.95, 2.55, fill=PANEL, line=LINE, radius=0.1)
        box(slide, x + 0.24, y + 0.26, 0.56, 0.56, fill=color, kind=MSO_SHAPE.OVAL,
            margins=(0, 0, 0, 0), paras=[P(letter, 18, bold=True, color=WHITE, align=CENTER)])
        text(slide, x + 0.95, y + 0.26, 2.85, 0.56, [P(name, 17, bold=True, color=NAVY)], anchor=MIDDLE)
        text(slide, x + 0.26, y + 1.02, 3.45, 1.45, [P(body, 12.5, spacing=1.22)])
    text(slide, 0.5, 6.78, 12.33, 0.26, [P("", 11, color=MUTED, runs=[
        ("A–C", dict(bold=True, color=TEAL)), ("  指令集自身的性质        ", {}),
        ("D–F", dict(bold=True, color=BLUE)), ("  数据、验证与训练", {})])])


def slide_latent(prs):
    slide = chrome(prs, "连接方式：隐空间连接与 decoder head", "指令集不限定 System 2 与 System 1 的连接方式", 7)

    box(slide, 0.5, 1.4, 12.33, 3.4, fill=WHITE, line=LINE, radius=0.12)
    for x, w, color, name, role in [(1.0, 2.6, BLUE, "System 2", "大脑"),
                                    (7.3, 2.6, TEAL, "System 1", "小脑"),
                                    (10.65, 1.75, AMBER, "System 0", "机器")]:
        box(slide, x, 1.75, w, 1.0, fill=color, paras=[
            P(name, 17, bold=True, color=WHITE, align=CENTER),
            P(role, 13, color=WHITE, align=CENTER)])
    arrow(slide, 3.6, 2.25, 7.3, 2.25, color=NAVY, width=2.25)
    text(slide, 3.6, 1.88, 3.7, 0.28, [P("latent space 连接", 12.5, bold=True, color=NAVY, align=CENTER)])
    arrow(slide, 9.9, 2.25, 10.65, 2.25, color=AMBER, width=2.0, both=True)

    arrow(slide, 5.45, 2.25, 5.45, 3.2, color=MUTED, dash=True)
    box(slide, 4.45, 3.2, 2.0, 0.7, fill=WHITE, line=NAVY, line_w=1.5, paras=[
        P("Decoder head", 13, bold=True, color=NAVY, align=CENTER)])
    arrow(slide, 6.45, 3.55, 7.3, 3.55, color=MUTED, dash=True)
    box(slide, 7.3, 3.15, 3.9, 0.8, fill=NAVY, paras=[
        P("显式指令（explicit instruction）", 13, bold=True, color=WHITE, align=CENTER),
        P("操作码 + 多模态参数", 11, color=ON_DARK, align=CENTER)])
    text(slide, 1.0, 4.2, 11.33, 0.4, [P(
        "显式指令使指令序列可以被检查；反向映射、单独验证和 System 2 训练（性质 D、E、F）都建立在它之上。",
        11.5, color=MUTED, align=CENTER)], anchor=MIDDLE)

    statements = [
        ("显式指令未必是唯一的连接方式",
         "System 2 与 System 1 之间很可能采用隐空间（latent space）的连接方式。"),
        ("隐空间连接也要配 decoder head",
         "即使采用 latent space 连接，也要引入一个 decoder head，把 latent space 的信息解码为显式指令。"),
    ]
    for index, (name, body) in enumerate(statements):
        box(slide, 0.5 + index * 6.28, 5.0, 6.05, 1.6, fill=PANEL, line=LINE, radius=0.1, anchor=MIDDLE,
            margins=(0.28, 0.1, 0.28, 0.1), paras=[
                P(name, 16, bold=True, color=NAVY, after=6),
                P(body, 13, spacing=1.25)])


def slide_purpose(prs):
    slide = chrome(prs, "分层设计的目的", "化繁为简，分而治之", 8)

    text(slide, 0.5, 1.45, 5.9, 0.7, [P("化繁为简 · 分而治之", 30, bold=True, color=NAVY)])
    points = [
        (TEAL, "限定范围", "System 1 需要建立的能力限定在有限的指令集内。"),
        (BLUE, "独立演进", "System 0、1、2 的能力可以相对独立地演进。"),
        (AMBER, "单独评价", "每一层的能力指标都可以单独评价。"),
    ]
    for index, (color, name, body) in enumerate(points):
        y = 2.55 + index * 1.35
        box(slide, 0.5, y, 0.62, 0.62, fill=color, kind=MSO_SHAPE.OVAL, margins=(0, 0, 0, 0),
            paras=[P(str(index + 1), 18, bold=True, color=WHITE, align=CENTER)])
        text(slide, 1.35, y - 0.06, 5.0, 0.4, [P(name, 17, bold=True, color=NAVY)])
        text(slide, 1.35, y + 0.34, 5.0, 0.6, [P(body, 13, spacing=1.2)])

    box(slide, 6.9, 1.45, 5.93, 5.1, fill=PANEL, line=LINE, radius=0.12)
    text(slide, 7.18, 1.68, 5.4, 0.4, [P("Steward 现有的支撑", 16, bold=True, color=NAVY)])
    base = [
        ("本体定义", "embodiments/*.yaml 描述机械、传感器、自模型和 control_face。"),
        ("仿真闭环", "WSim 推进物理，World 按 World State 独立判定任务结果。"),
        ("轨迹数据", "可录制各相机视频、动作和标注，汇成轨迹数据集。"),
        ("Benchmark", "已划分训练 407、验证 102、测试 3,545 个场景条目。"),
        ("Doro RSI", "Verifier 从任务轨迹和 World 评分提炼策略与经验。"),
    ]
    for index, (name, body) in enumerate(base):
        y = 2.3 + index * 0.83
        box(slide, 7.18, y + 0.06, 0.07, 0.56, fill=BLUE, kind=MSO_SHAPE.RECTANGLE)
        text(slide, 7.42, y, 5.2, 0.3, [P(name, 13, bold=True, color=NAVY)])
        text(slide, 7.42, y + 0.32, 5.2, 0.34, [P(body, 12, color=INK)])


# Diagram regions as (slide number, left, top, right, bottom) in inches.
FIGURES = {
    "architecture": (2, 0.42, 1.29, 12.91, 6.61),
    "latent-decoder": (7, 0.9, 1.62, 12.5, 4.08),
}


def export_figures(deck, out_dir, dpi=300):
    import fitz

    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, deck],
                       check=True, stdout=subprocess.DEVNULL)
        pdf = fitz.open(os.path.join(tmp, os.path.splitext(os.path.basename(deck))[0] + ".pdf"))
        for name, (number, left, top, right, bottom) in FIGURES.items():
            clip = fitz.Rect(left * 72, top * 72, right * 72, bottom * 72)
            target = os.path.join(out_dir, name + ".png")
            pdf[number - 1].get_pixmap(dpi=dpi, clip=clip).save(target)
            print(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures", metavar="DIR")
    parser.add_argument("output", nargs="?", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "steward-system1-instruction-set.v1.pptx"))
    args = parser.parse_args()
    out = args.output
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    prs.core_properties.title = DECK_TITLE
    for build in (slide_title, slide_architecture, slide_components, slide_layers,
                  slide_instruction, slide_properties, slide_latent, slide_purpose):
        build(prs)
    prs.save(out)
    print(out)
    if args.figures:
        export_figures(out, args.figures)


if __name__ == "__main__":
    main()
