# scripts/gen_interview_workflow_gif.py
"""按 graph.py 真实拓扑生成 LangGraph 工作流 GIF：构图 → 条件路由 → 两路执行。"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1680, 1164
OUT = Path(__file__).resolve().parent / "workflow" / "interview" / "interview-agent-workflow.gif"
ASSETS = (
    Path.home()
    / ".cursor"
    / "projects"
    / "e-itcast-work-wuhan-5-eduagent-git-eduAgent-itcast-EduAgent"
    / "assets"
    / "interview-agent-workflow.gif"
)

BG = (244, 247, 251)
INK = (15, 23, 42)
MUTED = (71, 85, 105)
LINE = (148, 163, 184)
CARD = (255, 255, 255)
TEAL = (13, 148, 136)
TEAL_SOFT = (204, 251, 241)
BLUE = (37, 99, 235)
BLUE_SOFT = (219, 234, 254)
AMBER = (180, 83, 9)
AMBER_SOFT = (254, 243, 199)
VIOLET = (109, 40, 217)
VIOLET_SOFT = (237, 233, 254)
TOKEN = (234, 88, 12)
WHITE = (255, 255, 255)

FONT_DIR = Path(r"C:\Windows\Fonts")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "msyhbd.ttc" if bold else "msyh.ttc"
    return ImageFont.truetype(str(FONT_DIR / name), size)


FT = font(28, True)
FH = font(17, True)
FP = font(15)
FS = font(13)
FX = font(12)
FC = font(14)
F_STEP = font(34, True)   # 步骤条标题（原 17，放大一倍）
F_CODE = font(28)         # 步骤条代码行（原 14，放大一倍）


def rr(draw, box, fill, outline, width=2, radius=16):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def tc(draw, xy, text, fnt, fill):
    x, y = xy
    b = draw.textbbox((0, 0), text, font=fnt)
    draw.text((x - (b[2] - b[0]) / 2, y - (b[3] - b[1]) / 2), text, font=fnt, fill=fill)


def tl(draw, xy, text, fnt, fill):
    draw.text(xy, text, font=fnt, fill=fill)


# 节点几何：与 graph.py add_node 一一对应；save_memory / END 只出现一次（两路汇合）
# kind: start | end | node | cond
NODES = {
    "START": dict(xy=(840, 220), wh=(160, 56), kind="start", title="START", sub="图入口"),
    "load_context": dict(xy=(840, 330), wh=(280, 80), kind="node", title="load_context", sub="每轮加载上下文"),
    "check_stage": dict(xy=(840, 470), wh=(236, 90), kind="cond", title="check_stage", sub="条件路由节点"),
    "evaluate_answer": dict(xy=(340, 620), wh=(280, 78), kind="node", title="evaluate_answer", sub="评估回答质量"),
    "generate_response": dict(xy=(340, 750), wh=(280, 78), kind="node", title="generate_response", sub="生成面试官回复"),
    "generate_report": dict(xy=(1340, 620), wh=(280, 78), kind="node", title="generate_report", sub="五维度结构化报告"),
    "save_report": dict(xy=(1340, 750), wh=(280, 78), kind="node", title="save_report", sub="报告落库 finished"),
    "save_memory": dict(xy=(840, 890), wh=(300, 78), kind="node", title="save_memory", sub="摘要 UPSERT（两路共用）"),
    "END": dict(xy=(840, 1000), wh=(160, 54), kind="end", title="END", sub="本轮结束"),
}

# 折线边：固定边 + 条件边。points 为绝对坐标折线
EDGES = {
    "e_start": dict(kind="edge", pts=[(840, 248), (840, 290)], label="add_edge"),
    "e_load": dict(kind="edge", pts=[(840, 370), (840, 418)], label="add_edge"),
    "e_talk": dict(
        kind="cond",
        pts=[(710, 470), (340, 470), (340, 581)],
        label="else → evaluate_answer",
    ),
    "e_eval": dict(kind="edge", pts=[(340, 659), (340, 711)], label="add_edge"),
    "e_resp": dict(kind="edge", pts=[(340, 789), (340, 890), (690, 890)], label="add_edge"),
    "e_report": dict(
        kind="cond",
        pts=[(970, 470), (1340, 470), (1340, 581)],
        label="finished → generate_report",
    ),
    "e_genrep": dict(kind="edge", pts=[(1340, 659), (1340, 711)], label="add_edge"),
    "e_saverep": dict(kind="edge", pts=[(1340, 789), (1340, 890), (990, 890)], label="add_edge"),
    "e_mem": dict(kind="edge", pts=[(840, 929), (840, 973)], label="add_edge"),
}

# 步骤条字体放大后，整图下移，避免与 START 重叠
_Y_OFF = 64
for _n in NODES.values():
    _x, _y = _n["xy"]
    _n["xy"] = (_x, _y + _Y_OFF)
for _e in EDGES.values():
    _e["pts"] = [(x, y + _Y_OFF) for x, y in _e["pts"]]


def box_of(nid):
    n = NODES[nid]
    x, y = n["xy"]
    w, h = n["wh"]
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def lerp_path(pts, t):
    segs = []
    total = 0.0
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        d = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        segs.append((pts[i], pts[i + 1], d))
        total += d
    if total <= 0:
        return pts[-1]
    dist = t * total
    for (x1, y1), (x2, y2), d in segs:
        if dist <= d:
            k = 0 if d == 0 else dist / d
            return (x1 + (x2 - x1) * k, y1 + (y2 - y1) * k)
        dist -= d
    return pts[-1]


def draw_arrow_head(draw, p_from, p_to, color, size=11):
    x1, y1 = p_from
    x2, y2 = p_to
    dx, dy = x2 - x1, y2 - y1
    L = (dx * dx + dy * dy) ** 0.5 or 1
    ux, uy = dx / L, dy / L
    px, py = -uy, ux
    draw.polygon(
        [
            (x2, y2),
            (x2 - ux * size + px * 6, y2 - uy * size + py * 6),
            (x2 - ux * size - px * 6, y2 - uy * size - py * 6),
        ],
        fill=color,
    )


def draw_polyline(draw, pts, color, width=3, head=True):
    for i in range(len(pts) - 1):
        draw.line([pts[i], pts[i + 1]], fill=color, width=width)
    if head and len(pts) >= 2:
        draw_arrow_head(draw, pts[-2], pts[-1], color)


def draw_node(draw, nid, mode="idle"):
    n = NODES[nid]
    x, y = n["xy"]
    w, h = n["wh"]
    kind = n["kind"]
    if mode == "active":
        fill, outline, tc_, sw = TEAL_SOFT, TEAL, TEAL, 5
    elif mode == "done":
        fill, outline, tc_, sw = BLUE_SOFT, BLUE, BLUE, 3
    elif mode == "dim":
        fill, outline, tc_, sw = (241, 245, 249), LINE, MUTED, 2
    else:
        fill, outline, tc_, sw = CARD, (100, 116, 139), INK, 2

    if kind in ("start", "end"):
        box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        rr(draw, box, fill, outline, sw, radius=28)
        tc(draw, (x, y), n["title"], FH, tc_)
    elif kind == "cond":
        # 菱形：体现 add_conditional_edges
        pts = [(x, y - h / 2 - 6), (x + w / 2 + 10, y), (x, y + h / 2 + 6), (x - w / 2 - 10, y)]
        draw.polygon(pts, fill=fill, outline=outline)
        # 加描边厚度
        draw.line(pts + [pts[0]], fill=outline, width=sw)
        tc(draw, (x, y - 10), n["title"], FH, tc_)
        tc(draw, (x, y + 14), n["sub"], FX, MUTED)
    else:
        box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        rr(draw, box, fill, outline, sw, radius=14)
        tc(draw, (x, y - 12), n["title"], FH, tc_)
        tc(draw, (x, y + 16), n["sub"], FX, MUTED)


def draw_header(draw, step_title, code_line):
    draw.rectangle((0, 0, W, 88), fill=(15, 23, 42))
    tc(draw, (W / 2, 26), "模拟面试 Agent  ·  LangGraph 状态图执行", FT, WHITE)
    tc(
        draw,
        (W / 2, 58),
        "StateGraph(InterviewState)  →  add_node / add_edge / add_conditional_edges  →  compile(checkpointer)",
        FS,
        (148, 163, 184),
    )
    # 步骤条（标题 / 代码行字体放大一倍）
    rr(draw, (36, 96, 1644, 228), WHITE, (226, 232, 240), 1, 12)
    tl(draw, (56, 108), step_title, F_STEP, INK)
    tl(draw, (56, 168), code_line, F_CODE, VIOLET)


def draw_lane(draw, visible):
    if "evaluate_answer" in visible:
        rr(draw, (160, 548 + _Y_OFF, 520, 830 + _Y_OFF), (240, 253, 250), (153, 246, 228), 2, 16)
        tc(draw, (340, 566 + _Y_OFF), "对话路径  route = evaluate_answer", FS, TEAL)
    if "generate_report" in visible:
        rr(draw, (1160, 548 + _Y_OFF, 1520, 830 + _Y_OFF), (255, 251, 235), (253, 224, 71), 2, 16)
        tc(draw, (1340, 566 + _Y_OFF), "报告路径  route = generate_report", FS, AMBER)


def draw_legend(draw):
    items = [
        ((TEAL_SOFT, TEAL), "正在执行"),
        ((BLUE_SOFT, BLUE), "已执行"),
        ((VIOLET_SOFT, VIOLET), "条件边"),
        ((CARD, LINE), "固定边 add_edge"),
    ]
    x = 48
    y = 1068 + _Y_OFF
    for (fill, outline), label in items:
        rr(draw, (x, y - 12, x + 22, y + 10), fill, outline, 2, 4)
        tl(draw, (x + 28, y - 10), label, FX, MUTED)
        x += 150
    tl(draw, (x + 10, y - 10), "● 执行令牌沿边前进", FX, TOKEN)


def render(
    visible_nodes,
    visible_edges,
    active=None,
    done=None,
    edge_on=None,
    token_edge=None,
    token_t=0.0,
    step_title="",
    code_line="",
    show_lanes=True,
):
    done = set(done or [])
    edge_on = set(edge_on or [])
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw_header(draw, step_title, code_line)
    if show_lanes:
        draw_lane(draw, visible_nodes)

    for eid, e in EDGES.items():
        if eid not in visible_edges:
            continue
        if eid in edge_on:
            color, width = TEAL, 6
        elif e["kind"] == "cond":
            color, width = VIOLET, 4
        else:
            color, width = LINE, 3
        draw_polyline(draw, e["pts"], color, width)
        # 条件边标签
        if e["kind"] == "cond" and len(e["pts"]) >= 2:
            mx = (e["pts"][0][0] + e["pts"][1][0]) / 2
            my = e["pts"][1][1] - 18
            tc(draw, (mx, my), e["label"], FX, VIOLET if eid not in edge_on else TEAL)

    for nid in NODES:
        if nid not in visible_nodes:
            continue
        mode = "idle"
        if nid == active:
            mode = "active"
        elif nid in done:
            mode = "done"
        draw_node(draw, nid, mode)

    if token_edge and token_edge in EDGES:
        x, y = lerp_path(EDGES[token_edge]["pts"], token_t)
        draw.ellipse((x - 11, y - 11, x + 11, y + 11), fill=TOKEN, outline=WHITE, width=3)

    draw_legend(draw)
    return img


def token_frames(base, eid, n=5):
    out = []
    for i in range(1, n + 1):
        kw = dict(base)
        kw["token_edge"] = eid
        kw["token_t"] = i / n
        kw["edge_on"] = set(base.get("edge_on") or []) | {eid}
        out.append((render(**kw), 180))
    return out


def main():
    frames = []  # (image, duration_ms)
    all_nodes = list(NODES)
    all_edges = list(EDGES)

    def hold(img, ms=1100):
        frames.append((img, ms))

    # ── 构图：体现 LangGraph 怎么搭图 ─────────────────────────
    hold(
        render(
            visible_nodes=[],
            visible_edges=[],
            show_lanes=False,
            step_title="① 创建状态图  StateGraph(InterviewState)",
            code_line="builder = StateGraph(InterviewState)    # 每轮返回 dict，由 LangGraph 合并进 State",
        ),
        1600,
    )

    grow = []
    add_order = [
        ("START", "builder 隐式入口 START"),
        ("load_context", 'builder.add_node("load_context", load_context_node)'),
        ("check_stage", 'builder.add_node("check_stage", check_stage_node)'),
        ("evaluate_answer", 'builder.add_node("evaluate_answer", evaluate_answer_node)'),
        ("generate_response", 'builder.add_node("generate_response", generate_response_node)'),
        ("generate_report", 'builder.add_node("generate_report", generate_report_node)'),
        ("save_report", 'builder.add_node("save_report", save_report_node)'),
        ("save_memory", 'builder.add_node("save_memory", save_memory_node)  # 两路共用同一节点'),
        ("END", "隐式终点 END"),
    ]
    for nid, code in add_order:
        grow.append(nid)
        hold(
            render(
                visible_nodes=grow,
                visible_edges=[],
                active=nid,
                done=grow[:-1],
                show_lanes=False,
                step_title="② 注册节点  add_node（节点只出现一次，save_memory 被两路复用）",
                code_line=code,
            ),
            850,
        )

    # 固定边
    edge_grow = []
    for eid, code in [
        ("e_start", 'builder.add_edge(START, "load_context")'),
        ("e_load", 'builder.add_edge("load_context", "check_stage")'),
        ("e_eval", 'builder.add_edge("evaluate_answer", "generate_response")'),
        ("e_resp", 'builder.add_edge("generate_response", "save_memory")'),
        ("e_genrep", 'builder.add_edge("generate_report", "save_report")'),
        ("e_saverep", 'builder.add_edge("save_report", "save_memory")'),
        ("e_mem", 'builder.add_edge("save_memory", END)'),
    ]:
        edge_grow.append(eid)
        hold(
            render(
                visible_nodes=all_nodes,
                visible_edges=edge_grow,
                edge_on=[eid],
                show_lanes=False,
                step_title="③ 固定边  add_edge（无条件，执行完当前节点就走下一条）",
                code_line=code,
            ),
            800,
        )

    for eid, code in [
        ("e_talk", 'add_conditional_edges(..., path_map={"evaluate_answer": "evaluate_answer"})'),
        ("e_report", 'add_conditional_edges(..., path_map={"generate_report": "generate_report"})'),
    ]:
        edge_grow.append(eid)
        hold(
            render(
                visible_nodes=all_nodes,
                visible_edges=edge_grow,
                edge_on=[eid],
                step_title="④ 条件边  add_conditional_edges(check_stage, _route_after_check_stage)",
                code_line=code,
            ),
            1400,
        )

    hold(
        render(
            visible_nodes=all_nodes,
            visible_edges=all_edges,
            step_title="⑤ compile：挂 MemorySaver，多轮 State 按 thread_id 持久化",
            code_line='return builder.compile(checkpointer=get_memory_saver("interview"))',
        ),
        1600,
    )

    # ── 执行路径 A：对话 ─────────────────────────────────────
    def run_path(title_prefix, seq):
        done = []
        edge_on = []
        vis_e = all_edges
        for nid, incoming, cap, code in seq:
            base = dict(
                visible_nodes=all_nodes,
                visible_edges=vis_e,
                active=None,
                done=done[:],
                edge_on=edge_on[:],
                step_title=f"{title_prefix}  {cap}",
                code_line=code,
            )
            if incoming:
                frames.extend(token_frames(base, incoming, n=5))
                edge_on.append(incoming)
            hold(
                render(
                    visible_nodes=all_nodes,
                    visible_edges=vis_e,
                    active=nid,
                    done=done,
                    edge_on=edge_on,
                    step_title=f"{title_prefix}  {cap}",
                    code_line=code,
                ),
                1300,
            )
            done.append(nid)

    run_path(
        "⑥ 对话轮执行",
        [
            ("START", None, "学员消息到达，从 START 进入本轮图", "graph.ainvoke(state, config={thread_id})"),
            ("load_context", "e_start", "执行 load_context_node，返回 dict 合并进 State", "START → load_context"),
            ("check_stage", "e_load", "执行 check_stage_node，再走条件路由函数", "load_context → check_stage"),
            (
                "evaluate_answer",
                "e_talk",
                "路由：current_stage ≠ finished → evaluate_answer",
                '_route_after_check_stage(state) == "evaluate_answer"',
            ),
            ("generate_response", "e_eval", "固定边前进：评估完立刻生成面试官回复", "evaluate_answer → generate_response"),
            ("save_memory", "e_resp", "两路汇合到同一节点 save_memory", "generate_response → save_memory"),
            ("END", "e_mem", "本轮图跑完 END，等待下一轮再从 START 进入", "save_memory → END"),
        ],
    )

    run_path(
        "⑦ 终态轮执行",
        [
            ("START", None, "最后一轮：阶段已被推进到 FINISHED", "graph.ainvoke(state, config={thread_id})"),
            ("load_context", "e_start", "仍先 load_context（刷新摘要）", "START → load_context"),
            ("check_stage", "e_load", "check_stage 维持 FINISHED，交给条件路由", "load_context → check_stage"),
            (
                "generate_report",
                "e_report",
                "路由：current_stage == finished → generate_report",
                '_route_after_check_stage(state) == "generate_report"',
            ),
            ("save_report", "e_genrep", "固定边：报告写入 interview_sessions", "generate_report → save_report"),
            ("save_memory", "e_saverep", "再次汇合到同一 save_memory 节点", "save_report → save_memory"),
            ("END", "e_mem", "面试图执行结束（checkpointer 仍保留完整 State）", "save_memory → END"),
        ],
    )

    hold(
        render(
            visible_nodes=all_nodes,
            visible_edges=all_edges,
            done=all_nodes,
            edge_on=all_edges,
            step_title="⑧ 拓扑一览：一条主干 + 一处分叉 + 同一 save_memory 汇合到 END",
            code_line="START → load_context → check_stage ─┬─ evaluate_answer → generate_response ─┐",
        ),
        2800,
    )

    images = [im for im, _ in frames]
    durations = [ms for _, ms in frames]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ASSETS.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        OUT,
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        optimize=False,
    )
    images[0].save(
        ASSETS,
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        optimize=False,
    )
    print(f"frames={len(images)} size={OUT.stat().st_size} -> {OUT}")


if __name__ == "__main__":
    main()
