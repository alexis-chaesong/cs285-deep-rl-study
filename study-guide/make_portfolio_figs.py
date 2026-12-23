"""CS 285 공부 기록용 요약 그림을 만든다 (학습·실험은 돌리지 않고, 이미 있는 기록만 읽는다).

# ============================================================================
# make_portfolio_figs.py : 포트폴리오용 요약 그림 01~07
# ----------------------------------------------------------------------------
# 입력 : 저장소의 git log, hw2/exp·hw3/exp 의 log.csv (각 실행의 log.csv 만 읽음),
#        hw3/videos/*.mp4, README.ko.md 에 적힌 HW1 점수
# 출력 : --out 폴더 (기본 ~/portfolio_figures/3_강화학습_공부_CS285/그림) 에 01_*.png ~ 07_*.png
# 실행 : 저장소 루트에서  hw3/.venv/bin/python study-guide/make_portfolio_figs.py
#        (matplotlib, numpy, opencv 가 있는 파이썬이면 됨)
# 특징 : 그림 하나가 실패해도 나머지는 계속 만든다. 마지막에 성공/실패 목록을 출력한다.
#        그림 07 의 연구 쪽 글자는 저장소 밖의 설정 파일(--link-config)에서 읽는다.
#        파일이 없으면 07 은 건너뛴다 (저장소에는 연구 내용을 넣지 않기 위해서).
# ============================================================================
"""

import argparse
import csv
import json
import re
import subprocess
import traceback
from datetime import date
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = Path.home() / "portfolio_figures" / "3_강화학습_공부_CS285" / "그림"

# 색: 파랑 · 주황 · 회색 위주
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8f98"
LIGHT_BLUE, LIGHT_ORANGE, LIGHT_GRAY = "#cfe0f6", "#fbd9cb", "#e6e7ea"
DARK = "#1d1f24"
SHADES = [BLUE, ORANGE, GRAY, "#7aa9e6", "#f2a07f"]   # 선이 4~5개일 때


def setup_font() -> None:
    for name in ("NanumBarunGothic.ttf", "NanumBarunGothicBold.ttf"):
        p = Path("/usr/share/fonts/truetype/nanum") / name
        if p.exists():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({
        "font.family": "NanumBarunGothic",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b9bcc4",
        "axes.titleweight": "bold",
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "mathtext.fontset": "dejavusans",
    })


# ---------------------------------------------------------------- 기록 읽기
def latest_run(exp: Path, prefix: str) -> Path:
    """같은 이름의 실행이 여러 번이면 가장 최근 폴더 (이름 끝의 날짜 순)"""
    runs = sorted(exp.glob(f"{prefix}_sd*"))
    if not runs:
        raise FileNotFoundError(f"{exp}/{prefix}_sd*")
    return runs[-1]


def read_curve(run: Path, x_col: str, y_col: str = "Eval_AverageReturn"):
    xs, ys = [], []
    with open(run / "log.csv") as f:
        for row in csv.DictReader(f):
            if row.get(y_col) and row.get(x_col):
                xs.append(float(row[x_col]))
                ys.append(float(row[y_col]))
    return xs, ys


def hw2(prefix: str):
    return read_curve(latest_run(ROOT / "hw2" / "exp", prefix), "Train_EnvstepsSoFar")


def hw3(prefix: str, y_col: str = "Eval_AverageReturn"):
    return read_curve(latest_run(ROOT / "hw3" / "exp", prefix), "step", y_col)


def first_reach(xs, ys, target):
    return next((x for x, y in zip(xs, ys) if y >= target), None)


def fmt_steps(x) -> str:
    if x is None:
        return "도달 못 함"
    return f"{x / 1e3:.0f}k" if x < 1e6 else f"{x / 1e6:.2f}M"


# ---------------------------------------------------------------- 01 일정
def fig01_timeline(out: Path) -> None:
    log = subprocess.run(["git", "-C", str(ROOT), "log", "--date=short", "--format=%ad|%an|%s"],
                         capture_output=True, text=True, check=True).stdout.splitlines()
    me = subprocess.run(["git", "-C", str(ROOT), "config", "user.name"], capture_output=True, text=True).stdout.strip()
    commits = []
    for line in log:
        d, author, msg = line.split("|", 2)
        if author == me:
            commits.append((date.fromisoformat(d), msg))
    commits.sort()

    def run_dates(paths, pattern):
        ds = []
        for p in paths:
            m = re.search(pattern, p.name)
            if m:
                ds.append(date(int(m[1]), int(m[2]), int(m[3])))
        return ds

    runs = {
        "HW1": run_dates((ROOT / "hw1" / "wandb").glob("run-*"), r"run-(\d{4})(\d{2})(\d{2})"),
        "HW2": run_dates((ROOT / "hw2" / "exp").glob("*"), r"_(\d{4})(\d{2})(\d{2})_\d{6}$"),
        "HW3": run_dates(list((ROOT / "hw3" / "exp").glob("*")) + list((ROOT / "hw3" / "exp_partial").glob("*")),
                         r"_(\d{4})(\d{2})(\d{2})_\d{6}$"),
    }
    def hw_of(msg):
        hits = [h for h in ("HW1", "HW2", "HW3") if h in msg]
        return hits[0] if len(hits) == 1 else None   # 여러 과제에 걸친 커밋은 '공통' 줄
    color = {"HW1": GRAY, "HW2": ORANGE, "HW3": BLUE}

    fig, (ax, axl) = plt.subplots(2, 1, figsize=(12, 7.2), gridspec_kw={"height_ratios": [3, 2]})
    start = min([c[0] for c in commits] + [d for v in runs.values() for d in v])
    end = max([c[0] for c in commits] + [d for v in runs.values() for d in v])
    day = lambda d: (d - start).days  # noqa: E731
    for i, h in enumerate(("HW1", "HW2", "HW3")):
        ds = runs[h] + [c[0] for c in commits if hw_of(c[1]) == h]
        if not ds:
            continue
        a, b = day(min(ds)), day(max(ds))
        y = 2 - i
        ax.barh(y, b - a + 0.8, left=a - 0.4, height=0.5, color=color[h], alpha=0.25)
        for d in sorted(set(runs[h])):
            ax.plot(day(d), y, "o", color=color[h], ms=6)
        ax.text(a - 0.6, y, h, ha="right", va="center", fontsize=12, fontweight="bold", color=color[h])
    ax.text(-0.6, -0.8, "공통", ha="right", va="center", fontsize=11, color=DARK)
    same_day = {}
    for k, (d, msg) in enumerate(commits, 1):
        y = {"HW1": 2, "HW2": 1, "HW3": 0}.get(hw_of(msg), -0.8)
        off = same_day.get((d, y), 0)
        same_day[(d, y)] = off + 1
        ax.plot(day(d), y, "D", color=DARK, ms=5, zorder=3)
        ax.text(day(d), y + 0.32 + 0.22 * off, str(k), ha="center", fontsize=8.5, fontweight="bold", color=DARK)
    ticks = list(range(0, day(end) + 1, 2))
    ax.set_xticks(ticks)
    ax.set_xticklabels([date.fromordinal(start.toordinal() + t).strftime("%m-%d") for t in ticks])
    ax.set_yticks([])
    ax.set_ylim(-1.3, 3.0)
    ax.set_xlim(-3, day(end) + 3)
    ax.set_title("공부 일정: 실험을 돌린 날(●)과 커밋한 날(◆, 번호) · 2026년 (git log와 실험 폴더 날짜 기준)", loc="left")
    axl.axis("off")
    half = (len(commits) + 1) // 2
    for k, (d, msg) in enumerate(commits, 1):
        col, row = divmod(k - 1, half)
        axl.text(0.0 + 0.5 * col, 0.95 - row * 0.19, f"{k}. {d:%m-%d}  {msg[:58] + ('…' if len(msg) > 58 else '')}",
                 fontsize=8.8, va="top", color="#33363c", transform=axl.transAxes)
    fig.savefig(out / "01_공부_일정.png")
    plt.close(fig)


# ---------------------------------------------------------------- 02 결과 요약
def fig02_summary(out: Path) -> None:
    rows = []   # (과제, 항목, 값, 목표, 설명)
    # HW1 평가 점수는 log.csv 에 없고 W&B 에만 있어서 README.ko.md 의 표 값을 그대로 씀
    rows += [("HW1", "MSE 정책 (Push-T)", 0.548, 0.5, "최종 0.548"),
             ("HW1", "Flow matching 정책", 0.779, 0.7, "최종 0.779")]
    xs, ys = hw2("CartPole-v0_cartpole_rtg_na")
    rows.append(("HW2", "CartPole (rtg + 정규화, 배치 1000)", max(ys), 200, f"최고 {max(ys):.0f}, 200 도달 {fmt_steps(first_reach(xs, ys, 200))}"))
    for name, label in (("HalfCheetah-v4_cheetah", "HalfCheetah 기준선 없음"), ("HalfCheetah-v4_cheetah_baseline", "HalfCheetah 크리틱 기준선")):
        xs, ys = hw2(name)
        rows.append(("HW2", label, ys[-1], 300, f"최종 {ys[-1]:.0f}"))
    xs, ys = hw2("LunarLander-v2_lunar_lander_lambda0.98")
    last20 = sum(ys[-20:]) / len(ys[-20:])
    rows.append(("HW2", "LunarLander GAE λ=0.98", last20, 150, f"마지막 20번 평균 {last20:.0f}"))
    xs, ys = hw2("InvertedPendulum-v4_pendulum_na_gae_b1000")
    best100k = max(y for x, y in zip(xs, ys) if x <= 100_000)
    rows.append(("HW2", "InvertedPendulum (10만 스텝 안)", best100k, 1000, f"1000 도달 {fmt_steps(first_reach(xs, ys, 1000))}"))
    for name, label, tgt in (("CartPole-v1_dqn", "CartPole DQN", 500), ("LunarLander-v2_dqn", "LunarLander Double DQN", 200)):
        xs, ys = hw3(name)
        rows.append(("HW3", label, max(ys), tgt, f"최고 {max(ys):.0f}, 첫 도달 {fmt_steps(first_reach(xs, ys, tgt))}"))
    for name, label in (("HalfCheetah-v4_sac", "HalfCheetah SAC 고정 α"), ("HalfCheetah-v4_sac_autotune", "HalfCheetah SAC 자동 α")):
        xs, ys = hw3(name)
        rows.append(("HW3", label, max(ys), 6000, f"최고 {max(ys):.0f}, 첫 도달 {fmt_steps(first_reach(xs, ys, 6000))}"))
    for name, label in (("Hopper-v4_sac_clipq", "Hopper SAC clipped double-Q"), ("Hopper-v4_sac_singleq", "Hopper SAC single-Q")):
        xs, ys = hw3(name)
        rows.append(("HW3", label, max(ys), 1500, f"최고 {max(ys):.0f}"))

    fig, ax = plt.subplots(figsize=(11, 0.48 * len(rows) + 1.6))
    names = [f"{r[0]}  {r[1]}" for r in rows]
    ratio = [max(r[2] / r[3], 0) * 100 for r in rows]
    colors = [BLUE if r[2] >= r[3] else ORANGE for r in rows]
    yy = list(range(len(rows)))[::-1]
    ax.barh(yy, ratio, color=colors, height=0.62)
    ax.axvline(100, color=DARK, lw=1, ls="--")
    ax.text(100, len(rows) - 0.3, " 과제 기준선(목표)", fontsize=9, va="bottom")
    for y, r, v in zip(yy, rows, ratio):
        ax.text(v + 2, y, f"{r[4]}  (목표 {r[3]:g})", va="center", fontsize=8.5, color="#41444c")
    ax.set_yticks(yy)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlabel("목표 대비 (%)  · 파랑 = 통과, 주황 = 미달 · 음수 점수는 0으로 표시")
    ax.set_xlim(0, max(ratio) * 1.45)
    ax.set_title("과제별 결과 vs 과제 기준선 (시드 1개씩) · HW1 점수는 README 표, 나머지는 log.csv", loc="left")
    fig.savefig(out / "02_과제별_결과_요약.png")
    plt.close(fig)


# ---------------------------------------------------------------- 03 설정 비교
def fig03_settings(out: Path) -> None:
    panels = [
        ("HW2 CartPole: 작은 배치 vs 큰 배치", hw2, [("CartPole-v0_cartpole_rtg_na", "배치 1000"), ("CartPole-v0_cartpole_lb_rtg_na", "배치 4000")], 200, "환경 스텝"),
        ("HW2 HalfCheetah: 기준선 유무", hw2, [("HalfCheetah-v4_cheetah", "기준선 없음"), ("HalfCheetah-v4_cheetah_baseline", "기준선 (-bgs 5)"), ("HalfCheetah-v4_cheetah_baseline_bgs2", "기준선 (-bgs 2)")], 300, "환경 스텝"),
        ("HW2 LunarLander: GAE λ", hw2, [(f"LunarLander-v2_lunar_lander_lambda{l}", f"λ={l}") for l in ("0", "0.95", "0.98", "0.99", "1")], 150, "환경 스텝"),
        ("HW3 LunarLander DQN: 타깃 갱신 주기", hw3, [("LunarLander-v2_dqn_tup100", "100"), ("LunarLander-v2_dqn_tup300", "300"), ("LunarLander-v2_dqn", "1000 (기본)"), ("LunarLander-v2_dqn_tup3000", "3000")], 200, "환경 스텝"),
        ("HW3 HalfCheetah SAC: 고정 α vs 자동 α", hw3, [("HalfCheetah-v4_sac", "고정 α"), ("HalfCheetah-v4_sac_autotune", "자동 α")], 6000, "환경 스텝"),
        ("HW3 Hopper SAC: single-Q vs clipped double-Q", hw3, [("Hopper-v4_sac_singleq", "single-Q"), ("Hopper-v4_sac_clipq", "clipped double-Q")], 1500, "환경 스텝"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.4))
    for ax, (title, reader, runs, target, xl) in zip(axes.flat, panels):
        for i, (prefix, label) in enumerate(runs):
            xs, ys = reader(prefix)
            ax.plot(xs, ys, color=SHADES[i % len(SHADES)], lw=1.6, label=label)
        ax.axhline(target, color=DARK, ls="--", lw=1, label=f"목표 {target}")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xl)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:.0f}k" if abs(v) < 1e6 else f"{v / 1e6:.1f}M"))
        ax.set_ylabel("평가 평균 점수")
        ax.legend(fontsize=8, frameon=False)
        ax.grid(alpha=0.25)
    fig.suptitle("같은 환경 안의 설정 비교 (모두 시드 1개 · log.csv 기준)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "03_설정_비교.png")
    plt.close(fig)


# ---------------------------------------------------------------- 04 알고리즘 지도
def box(ax, x, y, w, h, title, lines, face, edge, title_color=DARK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03", fc=face, ec=edge, lw=1.6))
    ax.text(x + 0.03, y + h - 0.06, title, fontsize=12.5, fontweight="bold", va="top", color=title_color)
    for i, ln in enumerate(lines):
        ax.text(x + 0.03, y + h - 0.2 - i * 0.085, ln, fontsize=8.8, va="top", color="#2f3238")


def arrow(ax, a, b, color=GRAY, style="-|>", lw=1.6, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=14, color=color, lw=lw, linestyle=ls))


def fig04_map(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(16, 6.2))
    ax.set_xlim(0, 5.3)
    ax.set_ylim(0, 1.25)
    ax.axis("off")
    stages = [
        ("모방학습", "HW1", ["전문가 행동을 따라 하기", "", "직접 채운 곳:", "· MSE 정책, Flow matching 정책", "· 학습 루프 (train.py)", "· 오일러 적분 10걸음"]),
        ("정책 경사", "HW2", ["보상을 받은 행동의 확률을 올리기", "", "직접 채운 곳:", "· 환경 루프, 정책 손실", "· 할인 리턴, reward-to-go", "· 어드밴티지 정규화"]),
        ("액터-크리틱", "HW2", ["크리틱 V(s)로 흔들림 줄이기", "", "직접 채운 곳:", "· 신경망 크리틱 (기준선)", "· GAE (뒤에서부터 쌓는 재귀)"]),
        ("DQN", "HW3", ["Q(s, a)로 가장 좋은 행동 고르기", "", "직접 채운 곳:", "· ε-greedy 행동 선택", "· 벨만 목표값, 타깃 갱신", "· Double DQN"]),
        ("SAC", "HW3", ["연속 행동 + 엔트로피 보너스", "", "직접 채운 곳:", "· 다음 Q, 엔트로피 보너스", "· 목표 Q (clipped double-Q)", "· 온도 α 자동 조절"]),
    ]
    hw_color = {"HW1": (LIGHT_GRAY, GRAY), "HW2": (LIGHT_ORANGE, ORANGE), "HW3": (LIGHT_BLUE, BLUE)}
    w, gap = 0.95, 0.1
    for i, (name, hw, lines) in enumerate(stages):
        x = 0.05 + i * (w + gap)
        face, edge = hw_color[hw]
        box(ax, x, 0.22, w, 0.78, f"{name}  ·  {hw}", lines, face, edge)
        if i:
            arrow(ax, (x - gap + 0.005, 0.62), (x - 0.005, 0.62), color=DARK)
    ax.text(0.05, 1.12, "알고리즘 지도: 모방학습 → 정책 경사 → 액터-크리틱 → DQN → SAC", fontsize=14, fontweight="bold")
    ax.text(0.05, 0.1, "직접 채운 곳 = 과제 코드의 TODO 중 이 저장소에서 채운 부분 (README의 '내가 바꾼 부분', HW3는 커밋 'fill DQN/SAC TODOs' 기준). "
            "누가 어떻게 썼는지는 README에 적은 그대로: LLM 예시·검토를 받으며 작성.", fontsize=9, color="#555")
    fig.savefig(out / "04_알고리즘_지도.png")
    plt.close(fig)


# ---------------------------------------------------------------- 05 수식 카드
CARDS = [
    ("HW1 · Flow matching 손실",
     r"$\mathcal{L}_{FM}=\frac{1}{B}\sum_j \| v_\theta(o_t, A_{t,\tau}, \tau) - (A_t - A_{t,0}) \|^2$",
     ["노이즈와 정답 사이 아무 중간 지점에서,", "'노이즈 → 정답' 직선 화살표를 맞히게 학습"]),
    ("HW1 · 오일러 적분 (실행할 때)",
     r"$A_{t,\tau+\frac{1}{n}} = A_{t,\tau} + \frac{1}{n}\, v_\theta(o_t, A_{t,\tau}, \tau)$",
     ["순수 노이즈에서 출발해 화살표를 따라", "1/n 보폭으로 n번 걸으면 행동 묶음 완성"]),
    ("HW2 · Reward-to-go 정책 경사",
     r"$\nabla_\theta J \approx \frac{1}{N}\sum_i\sum_t \nabla_\theta \log\pi_\theta(a_t|s_t)\sum_{t'=t}\gamma^{t'-t} r_{t'}$",
     ["행동은 그 이후에 받은 보상만 책임진다", "(과거 보상을 떼어 흔들림을 줄임)"]),
    ("HW2 · GAE 재귀식 (식 22)",
     r"$A_t = \delta_t + \gamma\lambda A_{t+1},\quad \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$",
     ["1스텝 오차를 (γλ)로 할인해 뒤에서부터 더함", "λ=0: 1스텝 TD, λ=1: reward-to-go - V"]),
    ("HW3 · DQN 벨만 목표값",
     r"$y = r + \gamma (1 - \mathrm{done})\, \max_{a'} Q_{target}(s', a')$",
     ["판이 끝나면 미래 점수만 끄고 받은 보상 r은 남김", "(HW2 GAE의 not_done과 같은 생각)"]),
    ("HW3 · SAC clipped double-Q",
     r"$y = r + \gamma \left( \min_{i=1,2} Q_i(s', a') - \alpha \log\pi(a'|s') \right)$",
     ["두 비평가 중 작은 값으로 목표를 만들어", "max가 위로만 틀리는 과대추정을 깎음"]),
]


def fig05_cards(out: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(14, 9.6))
    for ax, (title, eq, notes) in zip(axes.flat, CARDS):
        ax.axis("off")
        hw = title[:3]
        face, edge = {"HW1": (LIGHT_GRAY, GRAY), "HW2": (LIGHT_ORANGE, ORANGE), "HW3": (LIGHT_BLUE, BLUE)}[hw]
        ax.add_patch(FancyBboxPatch((0.01, 0.02), 0.98, 0.96, boxstyle="round,pad=0.01,rounding_size=0.04",
                                    fc="white", ec=edge, lw=1.8, transform=ax.transAxes))
        ax.add_patch(FancyBboxPatch((0.01, 0.8), 0.98, 0.18, boxstyle="round,pad=0.01,rounding_size=0.04",
                                    fc=face, ec="none", transform=ax.transAxes))
        ax.text(0.04, 0.89, title, fontsize=13, fontweight="bold", va="center", transform=ax.transAxes)
        ax.text(0.5, 0.55, eq, fontsize=15, ha="center", va="center", transform=ax.transAxes)
        for i, n in enumerate(notes):
            ax.text(0.05, 0.27 - i * 0.12, n, fontsize=11, va="center", color="#33363c", transform=ax.transAxes)
    fig.suptitle("핵심 수식 카드 (hw1_수식정리.md · hw2_수식정리.md · HW3_문답.md에서 고름)", x=0.01, ha="left", fontweight="bold", fontsize=14)
    fig.tight_layout()
    fig.savefig(out / "05_핵심_수식_카드.png")
    plt.close(fig)


# ---------------------------------------------------------------- 06 영상 몽타주
def fig06_video(out: Path) -> None:
    import cv2

    vids = [("CartPole (DQN)", "CartPole-v1_dqn_sd1_*_ep0.mp4"), ("LunarLander (Double DQN)", "LunarLander-v2_dqn_sd1_*_ep0.mp4")]
    fracs = [0.05, 0.35, 0.65, 0.95]
    fig, axes = plt.subplots(len(vids), len(fracs), figsize=(14, 5.6))
    for r, (label, pattern) in enumerate(vids):
        path = sorted((ROOT / "hw3" / "videos").glob(pattern))[-1]
        cap = cv2.VideoCapture(str(path))
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        for c, f in enumerate(fracs):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int((n - 1) * f))
            ok, frame = cap.read()
            ax = axes[r][c]
            ax.axis("off")
            if ok:
                ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ax.set_title(f"{label} · {int((n - 1) * f) / fps:.1f}s", fontsize=10)
        cap.release()
    fig.suptitle("학습된 정책의 대표 장면 (hw3/videos, 평가 영상)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "06_영상_장면.png")
    plt.close(fig)


# ---------------------------------------------------------------- 07 공부 → 연구 연결
def fig07_link(out: Path, config: Path) -> None:
    if not config.exists():
        raise FileNotFoundError(f"연구 연결 설정 파일이 없어 건너뜀: {config}")
    cfg = json.loads(config.read_text(encoding="utf-8"))
    left, right, links = cfg["study"], cfg["research"], cfg["links"]
    fig, ax = plt.subplots(figsize=(14, 1.15 * max(len(left), len(right)) + 1.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, max(len(left), len(right)) + 0.6)
    ax.axis("off")
    pos = {}
    for side, items, x, face, edge in (("study", left, 0.3, LIGHT_GRAY, GRAY), ("research", right, 6.2, LIGHT_BLUE, BLUE)):
        n = len(items)
        for i, it in enumerate(items):
            y = n - i - 0.4 + (max(len(left), len(right)) - n) / 2
            ax.add_patch(FancyBboxPatch((x, y - 0.32), 3.5, 0.64, boxstyle="round,pad=0.02,rounding_size=0.08", fc=face, ec=edge, lw=1.4))
            ax.text(x + 0.15, y + 0.08, it["title"], fontsize=11, fontweight="bold", va="center")
            ax.text(x + 0.15, y - 0.17, it.get("sub", ""), fontsize=8.8, va="center", color="#41444c")
            pos[(side, it["id"])] = (x, y)
    for ln in links:
        (x1, y1), (x2, y2) = pos[("study", ln["from"])], pos[("research", ln["to"])]
        strong = ln.get("kind") == "code"
        arrow(ax, (x1 + 3.55, y1), (x2 - 0.05, y2), color=BLUE if strong else GRAY, lw=2.2 if strong else 1.4,
              ls="-" if strong else "--")
        ax.text((x1 + 3.55 + x2) / 2, (y1 + y2) / 2 + 0.12, ln.get("label", ""), fontsize=8.5, ha="center",
                color=BLUE if strong else "#555", bbox=dict(fc="white", ec="none", pad=1))
    ax.text(0.3, max(len(left), len(right)) + 0.35, cfg.get("title", "공부가 연구로 이어진 곳"), fontsize=14, fontweight="bold")
    ax.text(0.3, -0.1, "실선 = 코드를 그대로 가져다 씀, 점선 = 개념으로 이어짐. 연구 결과 숫자는 넣지 않음.", fontsize=9, color="#555")
    fig.savefig(out / "07_공부와_연구_연결.png")
    plt.close(fig)


# ---------------------------------------------------------------- 실행
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--link-config", type=Path, default=None, help="그림 07 설정 (기본: --out 의 부모 폴더/연구연결_설정.json)")
    ap.add_argument("--only", nargs="*", help="예: 01 03")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    link_cfg = args.link_config or args.out.parent / "연구연결_설정.json"
    setup_font()
    figs = {"01": lambda: fig01_timeline(args.out), "02": lambda: fig02_summary(args.out),
            "03": lambda: fig03_settings(args.out), "04": lambda: fig04_map(args.out),
            "05": lambda: fig05_cards(args.out), "06": lambda: fig06_video(args.out),
            "07": lambda: fig07_link(args.out, link_cfg)}
    done, failed = [], []
    for key, make in figs.items():
        if args.only and key not in args.only:
            continue
        try:
            make()
            done.append(key)
        except Exception as e:  # 하나가 실패해도 나머지는 계속
            failed.append((key, f"{type(e).__name__}: {e}"))
            traceback.print_exc()
    print("만든 그림:", ", ".join(done) or "없음")
    for key, msg in failed:
        print(f"실패 {key}: {msg}")


if __name__ == "__main__":
    main()
