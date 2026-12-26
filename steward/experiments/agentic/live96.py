"""Render local Bridge telemetry without scripts, external assets or private case details."""

from collections import Counter, defaultdict
from datetime import datetime
from html import escape
from math import isfinite
import os
from pathlib import Path
import re
import tempfile

_PUBLIC = re.compile(r"(b|r[0-9]+)-(libero|robotwin|robocasa)-([0-9]+)(-repeat)?")
_PRIVATE = re.compile(r"(?<![a-z0-9])h-|hold[-_ ]?out|held[-_ ]?out|留出|盲测|verifier.only", re.I)
_ACTIVE = {"running", "initializing", "precheck", "finalizing"}
_LABEL = {
    "running": "执行中",
    "initializing": "初始化",
    "precheck": "预检",
    "finalizing": "收尾中",
    "unknown": "状态待查",
    "finished": "已结束",
    "invalid": "无效",
    "interrupted": "已中断",
}
_BENCH = {"libero": "LIBERO", "robocasa": "RoboCasa", "robotwin": "RoboTwin"}
_STYLE = """
*{box-sizing:border-box}
:root{--ink:#152f31;--muted:#5d7073;--line:#dfe7e5;--green:#00785e;--mint:#dff3eb;--bad:#b14724}
body{margin:0;background:#f3f6f5;color:var(--ink);font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;
font-variant-numeric:tabular-nums}main{max-width:1232px;margin:auto;padding:28px clamp(14px,3vw,40px) 36px}
header,.flex,.slot,.caption{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{margin-bottom:19px}.eyebrow{font-size:11px;font-weight:700;letter-spacing:2px;color:var(--green)}
h1,h2,p{margin:0}h1{font-size:26px;letter-spacing:-.6px}h2{font-size:17px}
small,.muted,footer{font-size:12px;color:var(--muted)}strong{font-weight:650}
.phase{background:#143a3a;color:white;padding:17px 21px;border-radius:14px;display:flex;align-items:center;
gap:18px;flex-wrap:wrap}.phase b{font-size:18px;overflow-wrap:anywhere}.phase span{color:#cdf5e5;font-size:13px}
.phase small{margin-left:auto;color:#d3e4e3}.stats,.hosts{display:grid;gap:14px;margin:14px 0}
.stats{grid-template-columns:repeat(4,minmax(0,1fr))}.hosts{grid-template-columns:repeat(2,minmax(0,1fr))}
.box{background:white;border:1px solid var(--line);border-radius:14px;overflow:hidden}
.stat{padding:14px 20px}.stat span{display:block;color:var(--muted);font-size:13px}
.stat b{display:block;font-size:30px;font-weight:650;line-height:1.4}.good{color:var(--green)}.bad{color:var(--bad)}
.title,.pad{padding:16px 20px}.title{border-bottom:1px solid var(--line)}
.chip{display:inline-block;font-size:12px;font-weight:600;border-radius:7px;background:#ecf1f0;padding:3px 9px;color:#506465}
.on{background:var(--mint);color:var(--green)}.warn{background:#fff2e9;color:var(--bad)}
.slot{padding:12px 19px;gap:10px;flex-wrap:nowrap}.slot+.slot{border-top:1px solid #edf1ef}
.card{font-size:12px;font-weight:600;text-align:center;min-width:55px;border-radius:8px;background:#f1f5f4;padding:8px 5px}
.task{flex:1;min-width:0}.caption{font-size:12px;gap:3px 10px;color:var(--muted)}
progress{display:block;border:0;width:100%;height:6px;margin:7px 0;border-radius:8px;overflow:hidden;
background:#e5eeeb;accent-color:var(--green)}progress::-webkit-progress-bar{background:#e5eeeb}
progress::-webkit-progress-value{background:#0a9776;border-radius:8px}
progress::-moz-progress-bar{background:#0a9776}
.scroll{overflow:auto}.block{margin:14px 0 0}table{width:100%;border-collapse:collapse;white-space:nowrap}
th,td{text-align:right;padding:10px 18px;border-bottom:1px solid #edf1ef}
th{font-size:12px;color:var(--muted);font-weight:500;background:#fafcfb}
td:first-child,th:first-child{text-align:left}tr:last-child td{border-bottom:0}
.rate{min-width:140px}.rate div{display:flex;align-items:center;justify-content:flex-end;gap:10px}
.rate progress{width:72px}.rate b{min-width:50px}.events{padding:8px 20px;margin:0;list-style:none}
li{padding:8px 0;overflow-wrap:anywhere}li+li{border-top:1px solid #edf1ef}
li:before{content:"";display:inline-block;width:6px;height:6px;border-radius:50%;margin:0 12px 2px 0;background:#8bb6a9}
li:last-child:before{background:var(--green)}footer{padding:15px 3px}
@media(max-width:830px){.stats{grid-template-columns:repeat(2,minmax(0,1fr))}.hosts{grid-template-columns:1fr}
.phase small{margin-left:0}.phase{gap:6px 14px}.stat{padding:12px 15px}th,td{padding:9px 12px}}
@media(max-width:460px){.stats,.hosts{gap:8px}.stat b{font-size:26px}.slot{padding:11px}.phase small{width:100%}
.title,.pad{padding:12px 14px}.slot .flex{gap:4px}.card{min-width:43px}h1{font-size:22px}}
"""


def _number(value):
    return type(value) in (int, float) and 0 <= value < 10**15 and isfinite(value)


def _count(value):
    return f"{int(value):,}" if _number(value) else "—"


def _time(ts):
    if not _number(ts) or ts >= 253402214400:
        return "暂无采样"
    return datetime.fromtimestamp(ts).strftime("%m-%d %H:%M:%S")


def _message(text):
    text = str(text)
    return "独立评估进行中 · 细节保密" if _PRIVATE.search(text) else escape(text[:500])


def _identity(row):
    tag = str(row.get("tag", ""))
    plain, retry = re.subn(r"-try[0-9]+$", "", tag)
    rank = int(tag.rsplit("-try", 1)[1]) if retry else 1
    match = _PUBLIC.fullmatch(plain)
    if not match:
        return plain, rank, "独立留出" if tag.startswith("h-") else "其他运行", None
    series, bench, index, repeat = match.groups()
    group = "基线" if series == "b" else series.upper()
    if repeat:
        group += " 复测"
    return plain, rank, group, f"{_BENCH[bench]} · {index}"


def _status(row):
    state = row.get("state")
    score = row.get("official_success")
    if state in ("invalid", "interrupted") or row.get("invalid") or row.get("infra_error"):
        return "invalid"
    if state == "finished":
        if type(score) is not bool or row.get("success", score) is not score:
            return "invalid"
        return "won" if score else "lost"
    return "active" if state in _ACTIVE else "unknown"


def _progress(value, limit):
    if not _number(value) or not _number(limit) or limit <= 0:
        return ""
    return f'<progress aria-label="进度" max="{int(limit)}" value="{int(min(value, limit))}"></progress>'


def _slot(card, row, line):
    left = f'<div class="slot"><div class="card">NPU<br>{escape(str(card))}</div>'
    if not row:
        state = "等待任务"
        for word, label in (
            ("paused", "暂停待查"),
            ("drained", "已排空"),
            ("waiting", "等待服务"),
            ("running", "等待遥测"),
            ("ready", "已就绪"),
        ):
            if word in str(line).lower().split():
                state = label
                break
        return left + f'<div class="task muted">{state}</div></div>'
    _, rank, group, task = _identity(row)
    label = _LABEL.get(row.get("state"), "状态待查")
    if not task:
        return left + f'<div class="task">{group}</div><span class="chip on">{label}</span></div>'
    steps, limit = row.get("steps"), row.get("limit")
    retry = f" · 第 {rank} 次" if rank > 1 else ""
    return (
        left + f'<div class="task"><div class="flex"><strong>{task}</strong>'
        f'<span class="muted">{group}{retry}</span><span class="chip on">{label}</span></div>'
        + _progress(steps, limit)
        + f'<div class="caption"><span>步数 {_count(steps)} / {_count(limit)}</span>'
        f'<span>实帧 {_count(row.get("npu_frames"))}</span><span>{_count(row.get("seconds"))} 秒</span>'
        "</div></div></div>"
    )


def _host(name, data):
    rows = data.get("runs") or []
    lanes = {str(k): v for k, v in (data.get("lanes") or {}).items() if str(k).isdigit()}
    active = [r for r in rows if _status(r) == "active"]
    used = {str(r.get("card")) for r in active}
    slots = [
        _slot(_count(r.get("card")), r, None) for r in sorted(active, key=lambda r: str(r.get("card")))
    ]
    slots.extend(_slot(k, None, lanes[k]) for k in sorted(lanes.keys() - used, key=int))
    if not slots:
        slots.append('<p class="pad muted">尚无活动任务或设备记录</p>')
    ts = data.get("ts")
    stale = not _number(ts) or datetime.now().timestamp() - ts > 180
    badge = '<span class="chip warn">等待新采样</span>' if stale else ""
    return (
        f'<section class="box"><div class="title flex"><div><h2>{name} {badge}</h2>'
        f'<small>采样 {_time(ts)}</small></div><span class="chip">活动 {len(active)}　'
        f'排队 {_count(data.get("queued"))}</span></div>{"".join(slots)}</section>'
    )


def _series(groups):
    lines = []
    for name, counts in sorted(groups.items(), key=lambda item: (item[0] != "基线", item[0])):
        won, lost = counts["won"], counts["lost"]
        size = won + lost
        percent = f"{won / size:.1%}" if size else "—"
        lines.append(
            f'<tr><td><strong>{name}</strong></td><td>{size}</td><td class="good">{won}</td>'
            f'<td>{lost}</td><td class="rate"><div>{_progress(won, size)}<b>{percent}</b></div></td>'
            f'<td>{counts["active"]}</td><td>{counts["invalid"]}</td><td>{counts["unknown"]}</td>'
            f'<td>{_count(counts["frames"]) if counts["measured"] else "—"}</td></tr>'
        )
    if not lines:
        lines.append('<tr><td colspan="9">等待首个任务</td></tr>')
    return (
        """<section class="box block"><div class="title flex"><h2>各版本结果</h2>
        <small>同一任务重试只取最后一次有效结果</small></div><div class="scroll"><table>
        <thead><tr><th>版本</th><th>有效</th><th>成功</th><th>未通过</th><th>成功率</th>
        <th>活动</th><th>无效尝试</th><th>待查</th><th>NPU 实帧</th></tr></thead><tbody>"""
        + "".join(lines)
        + "</tbody></table></div></section>"
    )


def render(path, snapshots, progress):
    """Atomically publish a self-refreshing HTML snapshot. All labels come from public tags."""
    groups = defaultdict(Counter)
    finished = {}
    hosts = []
    for name in ("robotwin", "kitchen"):
        data = snapshots.get(name) or {}
        hosts.append(_host(name, data))
        for row in data.get("runs") or []:
            key, rank, group, _ = _identity(row)
            counts, state = groups[group], _status(row)
            if state in ("won", "lost"):
                if key not in finished or rank > finished[key][0]:
                    finished[key] = rank, group, state, bool(row.get("baseline_origin"))
            else:
                counts[state] += 1
            if not row.get("baseline_origin") and _number(row.get("npu_frames")):
                counts["frames"] += row["npu_frames"]
                counts["measured"] += 1
    reused = 0
    for _, group, state, cached in finished.values():
        groups[group][state] += 1
        reused += int(group == "基线" and cached)
    control = groups.get("基线", Counter())
    current = control["won"] + control["lost"] - reused
    total = sum(groups.values(), Counter())
    valid = len(finished)
    rate = f'{total["won"] / valid:.1%}' if valid else "—"
    frames = _count(total["frames"]) if total["measured"] else "—"
    stats = [
        ("有效任务", valid, f'成功 {total["won"]} · 未通过 {total["lost"]}', ""),
        ("有效成功率", rate, "含各版本、复测及独立评估", "good"),
        ("活动任务", total["active"], f"本批 NPU 实帧 {frames}", ""),
        (
            "无效尝试",
            total["invalid"],
            f'另有 {total["unknown"]} 条状态待查',
            "bad" if total["invalid"] else "",
        ),
    ]
    tiles = "".join(
        f'<div class="box stat"><span>{k}</span><b class="{c}">{v}</b><small>{m}</small></div>'
        for k, v, m, c in stats
    )
    stage = _message(progress.get("stage") or "等待启动")
    number = _count(progress.get("round"))
    events = "".join(f"<li>{_message(line)}</li>" for line in (progress.get("events") or [])[-8:])
    now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta http-equiv="refresh" content="15"><title>三角色 RSI · 运行看板</title><style>{_STYLE}</style></head>
<body><main><header><div><div class="eyebrow">STEWARD / UNIVERSAL LITE</div><h1>双向 RSI · 先审查删减，再提案</h1></div>
<small>本机生成于 {now}<br>每 15 秒重新读取本页</small></header>
<div class="phase"><span>第 {number} 轮</span><b>{stage}</b><small>Explorer　·　Evolver　·　Verifier</small></div>
<div class="stats">{tiles}</div>
<div class="box pad">有效基线　<b>本批实跑 {current} 项</b>　·　<b>历史复用 {reused} 项</b>　<small>复用结果只计成绩，不计入本批 NPU 实帧。</small></div>
<div class="hosts">{"".join(hosts)}</div>{_series(groups)}
<section class="box block"><div class="title flex"><h2>最近进展</h2><small>最多显示 8 条</small></div>
<ul class="events">{events or '<li>等待控制器更新</li>'}</ul></section>
<footer>成功率以独立端口判定为准，仅统计有效结束的任务。无效尝试单独计数。实帧含运行中及重试的推理批次，扣除预检。
独立留出仅展示汇总。采样时间反映服务器状态的更新时间。</footer></main></body></html>
"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as output:
        temp = Path(output.name)
        output.write(html)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
