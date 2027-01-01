"""Build the editable Steward DS slides and PDF from steward-ds.md.

Run python3 build_ds.py with python-pptx and LibreOffice (soffice) installed.
Each Markdown section has a lead, named bullets, a takeaway and speaker notes.
"""

import re
import subprocess
from pathlib import Path

from build_deck import (
    BLUE, BLUE_T, CENTER, LEFT, LINK, MIDDLE, MSO_CONNECTOR, MSO_SHAPE,
    NAVY, ON_DARK, P, RIGHT, TEAL_T, WHITE, Inches, Pt, Presentation, RGBColor,
    arrow, box, text,
)

SOURCE = Path(__file__).with_name("steward-ds.md").resolve()
W, H = 40 / 3, 7.5
MINT = RGBColor.from_string("5FE4CE")
TEAL = RGBColor.from_string("00766F")
GRAY = RGBColor.from_string("485D77")
ICE = RGBColor.from_string("F1F5FB")
RULE = RGBColor.from_string("CFDAE8")
OCEAN = RGBColor.from_string("233A5B")
GOLD = RGBColor.from_string("F7BD64")
RUST = RGBColor.from_string("A24812")


def rect(s, x, y, w, h, c):
    return box(s, x, y, w, h, fill=c, kind=MSO_SHAPE.RECTANGLE)


def label(s, x, y, w, h, copy, size=17, color=NAVY, bold=False, align=LEFT):
    return text(s, x, y, w, h, [P(copy, size, bold, color, align, spacing=1.0)], MIDDLE)


def dot(s, x, y, r, color):
    box(s, x - r, y - r, 2*r, 2*r, fill=color, kind=MSO_SHAPE.OVAL)


def line(s, x1, y1, x2, y2, c=RULE, width=1):
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, *map(Inches, (x1, y1, x2, y2)))
    ln.line.color.rgb = c
    ln.line.width = Pt(width)


def kitchen(s, x, y, scale, dark=False):
    """Top-down room in local coordinates: 5 by 4 units."""
    bg, wall, furniture = (OCEAN, ON_DARK, NAVY) if dark else (ICE, GRAY, RULE)
    path, ink = (MINT, WHITE) if dark else (TEAL, NAVY)

    def area(a, b, w, h, color):
        rect(s, x+a*scale, y+b*scale, w*scale, h*scale, color)

    def tag(a, b, w, name, color):
        label(s, x+a*scale, y+b*scale, w*scale, .33*scale, name, 13*scale, color, True, CENTER)

    area(0, 0, 5, 4, bg)
    for i in range(1, 10):
        line(s, x+i*.5*scale, y, x+i*.5*scale, y+4*scale, furniture, .45)
    for j in range(1, 8):
        line(s, x, y+j*.5*scale, x+5*scale, y+j*.5*scale, furniture, .45)
    for edge in [(0, 0, 5, .06), (0, 0, .06, 4), (4.94, 0, .06, 4),
                 (0, 3.94, .39, .06), (1.4, 3.94, 3.6, .06)]:
        area(*edge, wall)
    area(.08, .08, 4.84, .62, furniture)
    area(.08, .7, .46, 1.57, furniture)
    area(1.83, 1.77, 2.57, 1.05, furniture)
    area(1.04, 1.72, .7, 1.15, GOLD)
    tag(1.04, 2.13, .7, "推车", NAVY)
    tag(1.83, 2.13, 2.57, "工作台", ink)
    tag(3.4, .2, 1.5, "水槽", ink)
    route = [(.89, 3.73), (.89, 3.37), (.76, 3.18), (.76, 1.37),
             (.99, 1.12), (4.13, 1.12)]
    for (a, b), (c, d) in zip(route, route[1:]):
        line(s, x+a*scale, y+b*scale, x+c*scale, y+d*scale, path, 3*scale)
    for a, b in (route[0], route[-1]):
        dot(s, x+a*scale, y+b*scale, .135*scale, path)
        dot(s, x+a*scale, y+b*scale, .052*scale, bg)
    tag(1.22, 3.35, 1.42, "机器人 B", ink)
    tag(2.86, 1.19, 1.1, "透明杯", path)


def cover(s, header):
    meta = dict(re.findall(r"^(\w+): (.+)$", header, re.M))
    repo, url = re.search(r"\[(.+?)\]\((https://.+?)\)", header).groups()
    brand, title = meta["title"].split("：", 1)
    rect(s, 0, 0, W, H, NAVY)
    label(s, .75, .63, 6, .34, "STEWARD DATA SYSTEM     /     架构提案", 14, MINT, True)
    label(s, .7, 1.44, 7, 1.16, brand, 54, WHITE, True)
    label(s, .73, 2.71, 7.05, .77, title, 32, WHITE, True)
    label(s, .75, 3.62, 7.05, .53, meta["subtitle"], 21, ON_DARK)
    rect(s, .78, 4.58, .86, .06, MINT)
    label(s, .75, 5.17, 7, .5, f'{meta["author"]}     /     {meta["date"]}', 17, ON_DARK)
    label(s, .75, 6.17, 7, .44, repo, 16, LINK).click_action.hyperlink.address = url
    kitchen(s, 7.9, 1.87, .94, True)


def frame(s, n, total, title, lead, takeaway):
    dark = n == total
    fg, accent, sub = (WHITE, MINT, ON_DARK) if dark else (NAVY, TEAL, GRAY)
    if dark:
        rect(s, 0, 0, W, H, NAVY)
    label(s, .68, .26, 5, .3, "STEWARD DS    /    架构提案", 12, accent, True)
    label(s, 11.45, .26, 1.18, .3, f"{n:02}   /   {total}", 12, sub, True, RIGHT)
    label(s, .65, .69, 12.2, .69, title, 30, fg, True)
    label(s, .68, 1.5, 12, .58, lead, 17, sub)
    line(s, .69, 6.39, 12.64, 6.39, OCEAN if dark else RULE)
    label(s, .68, 6.51, 12.05, .64, takeaway, 16 if not dark else 20, accent, True)


def list_rows(s, items, x=.7, w=11.9, dark=False):
    for i, (name, body) in enumerate(items):
        y = 2.34 + 1.3*i
        if i:
            line(s, x, y-.1, x+w, y-.1, OCEAN if dark else RULE)
        label(s, x, y, w, .4, name, 19, MINT if dark else BLUE, True)
        label(s, x, y+.41, w, .68, body, 16, ON_DARK if dark else NAVY)


def story(s, items):
    kitchen(s, .72, 2.34, .94)
    list_rows(s, items, 5.93, 6.77)


def architecture(s, items):
    rect(s, .7, 2.36, 11.94, .6, NAVY)
    label(s, .7, 2.36, 11.94, .6, "Steward DS 公有云     /     身份与用途授权    ·    版本目录    ·    对象存储", 16, WHITE, True, CENTER)
    for i, (name, body) in enumerate(items):
        x = .7 + 4.05*i
        c = (BLUE, TEAL, NAVY)[i]
        rect(s, x, 3.05, 3.84, 1.46, (BLUE_T, TEAL_T, ICE)[i])
        label(s, x+.18, 3.15, 3.5, .44, name, 19, c, True)
        label(s, x+.18, 3.61, 3.46, .8, body, 15)
    line(s, .7, 4.64, 12.64, 4.64)
    for i, entry in enumerate(("仿真端   /   场景与评估", "训练端   /   训练与发布", "机器人   /   部署与实时推理")):
        x = .7 + 4.05*i
        arrow(s, x+1.92, 4.69, x+1.92, 5.24, TEAL, both=True)
        rect(s, x, 5.35, 3.84, .65, ICE)
        label(s, x, 5.35, 3.84, .65, entry, 15, NAVY, True, CENTER)


def timeline(s, items):
    line(s, .85, 3.61, 12.44, 3.61, RULE, 3)
    for i, (hour, body) in enumerate(items):
        x = .76 + i*3.08
        c = (BLUE, RUST, TEAL, NAVY)[i]
        dot(s, x+.16, 3.61, .104, c)
        label(s, x, 2.56, 2.65, .78, hour, 32, c, True)
        label(s, x, 3.9, 2.8, .92, body, 17)
    rect(s, .7, 5.16, 11.94, .83, ICE)
    label(s, .95, 5.16, 11.5, .83, "观测时间   09:03                       机器人决策   09:05                       系统收录   09:08", 17, NAVY, True, CENTER)


def comparison(s, items, headings, extras):
    step = 3.33 / len(items)
    rect(s, .7, 2.36, 11.94, .54, NAVY)
    for j, row in enumerate([headings] + [(a, b, c) for (a, b), c in zip(items, extras, strict=True)]):
        y, h = (2.36, .54) if not j else (2.9 + (j-1)*step, step)
        if j % 2:
            rect(s, .7, y, 11.94, h, ICE)
        for i, (x, w, value) in enumerate(zip((.89, 3.57, 9.69), (2.62, 5.96, 2.88), row)):
            label(s, x, y, w, h, value, 14 if not j else 15.5,
                  WHITE if not j else (BLUE, NAVY, TEAL)[i], not j or i == 0)


def room_coverage(s, items):
    """Draw cumulative observations in the same illustrative room coordinates."""
    prior = RGBColor.from_string("A7C7FA")
    new = RGBColor.from_string("79DFCB")
    unknown = RGBColor.from_string("E4EAF1")
    for i, (color, name) in enumerate(((prior, "沿用"), (new, "本次新增"), (unknown, "未知"), (GOLD, "临时障碍"))):
        x = .72 + 1.55*i
        rect(s, x, 2.28, .18, .18, color)
        label(s, x+.25, 2.18, 1.28, .36, name, 13, GRAY)
    label(s, 7.22, 2.17, 5.42, .37, "覆盖示意，非现场测绘图", 13, GRAY, False, RIGHT)
    # Each visit adds a non-overlapping set of observed patches.
    patches = (
        ((0, .79, 1.12, 1.02), (1.12, 1.28, .66, .53)),
        ((0, .35, 1.12, .44), (1.78, 1.28, 1.33, .53), (2.46, .35, .65, .93)),
        ((0, 0, 3.11, .35), (1.12, .35, 1.34, .24), (3.11, 0, .55, 1.28)),
    )
    for i, (name, body) in enumerate(items):
        x, y = .75 + i*4.13, 2.76
        rect(s, x, y, 3.66, 1.81, unknown)
        for visit, areas in enumerate(patches[:i+1]):
            for a, b, w, h in areas:
                rect(s, x+a, y+b, w, h, new if visit == i else prior)
        if i >= 1:
            rect(s, x+1.12, y+.59, 1.34, .69, NAVY)
            label(s, x+1.12, y+.59, 1.34, .69, "桌子", 13, WHITE, True, CENTER)
        if i == 2:
            rect(s, x+2.55, y+.74, .48, .42, GOLD)
            label(s, x+2.55, y+.74, .48, .42, "椅", 12, NAVY, True, CENTER)
        for a, b, w, h in ((0, 0, .035, 1.81), (3.625, 0, .035, 1.81),
                           (0, 0, 3.66, .035), (0, 1.775, .21, .035), (.94, 1.775, 2.72, .035)):
            rect(s, x+a, y+b, w, h, GRAY)
        label(s, x+.21, y+1.39, .73, .34, "入口", 12, NAVY, True, CENTER)
        label(s, x, 4.79, 3.66, .42, name, 18, TEAL, True)
        label(s, x, 5.25, 3.66, .94, body, 15)
        if i < 2:
            arrow(s, x+3.71, y+.92, x+4.07, y+.92, GRAY, 1.5)


def isa(s, items):
    rect(s, .7, 2.23, 11.94, .68, NAVY)
    label(s, .88, 2.23, 5.95, .68, "robot_model.system1_role.system1_instruction", 16, ON_DARK)
    label(s, 7, 2.23, 5.44, .68, "steward-bot.manipulation.pick", 18, MINT, True, RIGHT)
    rect(s, .7, 3.41, 2.99, 2.26, BLUE_T)
    label(s, .7, 3.69, 2.99, .66, "pick", 32, BLUE, True, CENTER)
    label(s, .7, 4.49, 2.99, .74, "目标图像、掩膜\n坐标与接触力", 16, NAVY, False, CENTER)
    for i, (name, body) in enumerate(items):
        y = 3.18 + i*.99
        chosen = i == 1
        arrow(s, 3.73, 4.54, 4.82, y+.38, TEAL if chosen else RULE, 2.4 if chosen else 1.4)
        rect(s, 4.91, y, 7.73, .79, TEAL_T if chosen else ICE)
        label(s, 5.09, y, 1.93, .79, name, 16, TEAL if chosen else NAVY, True)
        label(s, 7.06, y, 5.53, .79, body, 15)


def inference(s, items):
    rect(s, .7, 2.33, 11.94, .65, NAVY)
    label(s, .7, 2.33, 11.94, .65, "steward-bot    /    pick     ·     模型 B 全套参数已驻留", 17, MINT, True, CENTER)
    for i, (name, body) in enumerate(items):
        x = .7 + 4.25*i
        rect(s, x, 3.28, 3.44, 1.8, TEAL_T if i == 1 else ICE)
        label(s, x+.18, 3.4, 3.08, .42, name, 19, TEAL if i == 1 else NAVY, True)
        label(s, x+.18, 3.89, 3.08, 1.04, body, 15)
        if i < 2:
            arrow(s, x+3.52, 4.17, x+4.17, 4.17, TEAL, 2)
    line(s, 10.92, 5.08, 10.92, 5.74, TEAL, 2)
    line(s, 10.92, 5.74, 2.42, 5.74, TEAL, 2)
    arrow(s, 2.42, 5.74, 2.42, 5.12, TEAL, 2)
    rect(s, 4.64, 5.46, 4.06, .56, WHITE)
    label(s, 4.64, 5.46, 4.06, .56, "动作反馈进入下一轮推理", 16, TEAL, True, CENTER)


def conversation(s, items):
    for i, (name, body) in enumerate(items):
        y = 2.35 + .96*i
        reply = i % 2 == 1
        x = 1.94 if reply else .7
        rect(s, x, y, 10.7, .8, TEAL_T if reply else BLUE_T)
        label(s, x+.23, y, 1.97, .8, name, 15.5, TEAL if reply else BLUE, True)
        label(s, x+2.19, y, 8.32, .8, body, 16)


def forum(s, items):
    for i, (name, body) in enumerate(items):
        y = 2.29 + .97*i
        x = .7 if not i else 1.27
        if i:
            line(s, .91, y-.62, .91, y+.42, RULE, 1.6)
            line(s, .91, y+.42, 1.27, y+.42, RULE, 1.6)
        rect(s, x, y, 12.64-x, .85, BLUE_T if not i else ICE)
        label(s, x+.16, y, 2.07, .85, name, 15, BLUE if not i else TEAL, True)
        label(s, x+2.24, y, 10.26-x, .85, body, 15.5)


def metrics(s, items, categories, strategies):
    for i, ((number, body), load, strategy) in enumerate(zip(items, categories, strategies, strict=True)):
        x = .7 + 4.07*i
        if i:
            line(s, x-.17, 2.51, x-.17, 5.99)
        label(s, x+.04, 2.48, 3.7, .4, load, 16, GRAY, True)
        label(s, x, 3.03, 3.85, .72, number, 30, (BLUE, TEAL, NAVY)[i], True)
        label(s, x+.04, 3.94, 3.56, 1.36, body, 16)
        label(s, x+.04, 5.55, 3.74, .43, strategy, 16, TEAL, True)


def regions(s, items):
    rect(s, .7, 2.28, 11.94, .63, NAVY)
    label(s, .7, 2.28, 11.94, .63, "机器人与楼宇网关     /     GET  https://ds.steward.example/v1/discovery", 16, WHITE, True, CENTER)
    for i, (name, body) in enumerate(items):
        x = .7 + i*7.14
        c = TEAL if i else BLUE
        arrow(s, x+2.4, 2.96, x+2.4, 3.44, c, 1.8, dash=bool(i))
        rect(s, x, 3.49, 4.8, 2.55, TEAL_T if i else BLUE_T)
        label(s, x+.2, 3.6, 4.4, .44, name, 19, c, True)
        label(s, x+.2, 4.08, 4.4, 1.06, body, 15.5)
        for j, zone in enumerate("ABC"):
            a = x+.2+j*1.5
            rect(s, a, 5.28, 1.4, .53, WHITE)
            label(s, a, 5.28, 1.4, .53, f"可用区 {zone}", 14, c, True, CENTER)
    label(s, 5.5, 4.06, 2.34, .5, "授权数据复制", 15, GRAY, True, CENTER)
    arrow(s, 5.65, 4.76, 7.69, 4.76, GRAY, 1.8)
    label(s, 5.5, 4.89, 2.34, .42, "异步 · 监控滞后", 13, GRAY, False, CENTER)


def endpoints(s, items):
    operations = ("POST /v1/isa/resolve", "Events/Subscribe", "GET /v1/objects/{id}")
    for i, ((name, info), operation) in enumerate(zip(items, operations, strict=True)):
        host, protocol = info.split(" · ")
        y = 2.38 + i*1.29
        rect(s, .7, y, 2.24, 1.08, (BLUE_T, TEAL_T, ICE)[i])
        label(s, .7, y, 2.24, 1.08, name, 18, (BLUE, TEAL, NAVY)[i], True, CENTER)
        label(s, 3.25, y, 5.06, .55, host, 17, NAVY, True)
        label(s, 3.25, y+.52, 5.06, .51, protocol, 15, GRAY)
        label(s, 8.33, y, 4.31, 1.08, operation, 17, TEAL, True, RIGHT)
        if i < 2:
            line(s, 3.25, y+1.18, 12.64, y+1.18)


def software(s, items):
    rect(s, .7, 2.27, 11.94, .59, NAVY)
    label(s, .7, 2.27, 11.94, .59, "区域服务    /    对话、地图、ISA 与车队各自管理业务记录", 16, WHITE, True, CENTER)
    for i, (name, body) in enumerate(items):
        x = .7 + 4.05*i
        rect(s, x, 3.05, 3.84, 1.76, (BLUE_T, TEAL_T, ICE)[i])
        label(s, x+.2, 3.15, 3.44, .51, name, 21, (BLUE, TEAL, NAVY)[i], True)
        label(s, x+.2, 3.72, 3.44, .95, body, 15.5)
        line(s, x+1.92, 4.81, x+1.92, 5.22, GRAY, 1.5)
    rect(s, .7, 5.22, 11.94, .86, ICE)
    for i, part in enumerate(("PostGIS · 空间与版本", "对象存储 · 地图与权重", "Kafka · 变更事件")):
        label(s, .7+4.05*i, 5.22, 3.84, .86, part, 15, NAVY, True, CENTER)


def map_publish(s, items):
    actors = ("机器人 A", "ds-worker", "地图模块", "机器人 B")
    for i, ((name, body), actor) in enumerate(zip(items, actors, strict=True)):
        x = .7 + 3.07*i
        color = (BLUE, TEAL, TEAL, BLUE)[i]
        label(s, x, 2.47, 2.72, .45, actor, 16, color, True)
        if i < 3:
            arrow(s, x+.18, 3.29, x+2.97, 3.29, GRAY, 1.5)
        dot(s, x+.12, 3.29, .11, color)
        label(s, x, 3.61, 2.72, .53, name, 19, NAVY, True)
        label(s, x, 4.19, 2.68, 1.56, body, 15.5)


def console(s, items):
    rect(s, .7, 2.24, 11.94, .56, NAVY)
    label(s, .9, 2.24, 6.3, .56, "STEWARD    /    任务回放     ·     概念界面", 14, WHITE, True)
    label(s, 7.32, 2.24, 5.1, .56, "机器人 B     /     Ego 视图     /     09:12", 14, MINT, True, RIGHT)
    kitchen(s, .7, 2.93, .8)
    for i, (key, value) in enumerate(items):
        y = 2.95 + i*.8
        label(s, 5.17, y, .93, .73, key, 15, GRAY, True)
        label(s, 6.26, y, 6.32, .73, value, 18, RUST if i == 3 else NAVY, True)
        if i < 3:
            line(s, 5.16, y+.76, 12.64, y+.76)


def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    sections = re.split(r"^## ", SOURCE.read_text(encoding="utf-8"), flags=re.M)
    for n, section in enumerate(sections, 1):
        s = prs.slides.add_slide(prs.slide_layouts[6])
        content, notes = section.split("::: notes\n")
        s.notes_slide.notes_text_frame.text = notes.split("\n:::")[0].strip()
        if n == 1:
            cover(s, content)
            prs.core_properties.title = re.search(r"^title: (.+)$", content, re.M).group(1)
            continue
        title, lead, bullets, takeaway = content.strip().split("\n\n")
        items = re.findall(r"^- \*\*(.*?)\*\* (.+)$", bullets, re.M)
        frame(s, n, len(sections), title, lead, takeaway.removeprefix("> "))
        if n == 5:
            comparison(s, items, ("查询目的", "可选表示", "使用前核对"),
                       ("比例与物理属性", "坐标系与覆盖率", "视角与重建误差", "权重版本与帧顺序"))
        elif n == 8:
            comparison(s, items, ("机器人本体", "指令与任务", "机载完整参数集"),
                       ("A · 导航模型", "B · 单臂抓取模型", "C · 双臂抓取模型"))
        elif n == 10:
            comparison(s, items, ("评价对象", "怎样做对照试验", "看什么指标"),
                       ("仿真与真机偏差", "成功率、位置与力误差", "任务完成率、重试次数"))
        elif n == 11:
            comparison(s, items, ("对话方式", "怎样协作", "参与者"),
                       ("两台机器人", "现场机器人与操作员", "机器人与训练团队"))
        elif n == 14:
            metrics(s, items, ("目录查询", "观测增量", "模型分发"),
                    ("地理分片与本地缓存", "分区写入与冷热分层", "分块复用与分批更新"))
        elif n == 19:
            comparison(s, items, ("确认方", "操作与判断依据", "控制台可见状态"),
                       ("候选 B 已批准", "试用组目标为 B", "实际启用 A 或 B"))
        elif n == 20:
            metrics(s, items, ("机载推理 · 单轮预算", "区域查询 · p99", "在线通知 · p99"),
                    ("模型驻留，超时本地接管", "就近访问，优先读缓存", "长连接推送，断线续订"))
        elif n in (21, 22, 24):
            list_rows(s, items, dark=n == len(sections))
        else:
            {2: story, 3: architecture, 4: timeline, 6: room_coverage, 7: isa, 9: inference,
             12: conversation, 13: forum, 15: regions, 16: endpoints, 17: software,
             18: map_publish, 23: console}[n](s, items)
    prs.core_properties.author = "Liao Heng"
    out = SOURCE.with_suffix(".pptx")
    prs.save(out)
    # Use the installed LibreOffice profile so the PDF embeds the system CJK fonts.
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf",
                    "--outdir", str(out.parent), str(out)], check=True)


if __name__ == "__main__":
    build()
