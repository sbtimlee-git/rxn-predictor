"""Generate an executive 10-slide PowerPoint presentation (docs/rxn_predictor_presentation.pptx)
with real RDKit 2D molecular renderings, benchmark charts, and feature visualizations.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "docs" / "presentation_assets"
OUT_PPTX = ROOT / "docs" / "rxn_predictor_presentation.pptx"

# Color Palette
C_NAVY = RGBColor(15, 23, 42)        # #0F172A
C_SLATE = RGBColor(30, 41, 59)       # #1E293B
C_BG = RGBColor(246, 248, 251)       # #F6F8FB
C_WHITE = RGBColor(255, 255, 255)
C_TEXT = RGBColor(22, 32, 51)        # #162033
C_MUTED = RGBColor(90, 106, 133)     # #5A6A85
C_BORDER = RGBColor(223, 229, 238)   # #DFE5EE
C_BLUE = RGBColor(37, 99, 235)       # #2563EB
C_BLUE_SOFT = RGBColor(239, 246, 255)
C_TEAL = RGBColor(13, 148, 136)      # #0D9488
C_TEAL_SOFT = RGBColor(240, 253, 250)
C_GREEN = RGBColor(22, 163, 74)
C_GREEN_SOFT = RGBColor(240, 253, 244)
C_AMBER = RGBColor(180, 83, 9)
C_AMBER_SOFT = RGBColor(255, 251, 235)
C_RED = RGBColor(220, 38, 38)
C_RED_SOFT = RGBColor(254, 242, 242)

FONT_KR = "Malgun Gothic"


def configure_matplotlib_fonts() -> None:
    import matplotlib.font_manager as fm

    candidates = ["NanumGothic", "Noto Sans CJK KR", "Malgun Gothic", "DejaVu Sans"]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def render_mol_png(smiles: str, out_path: Path, width: int = 420, height: int = 280) -> Path:
    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.padding = 0.14
    opts.bondLineWidth = 2.4
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    out_path.write_bytes(drawer.GetDrawingText())
    return out_path


def generate_benchmark_chart(metrics: dict, out_path: Path) -> Path:
    datasets = ["Buchwald-Hartwig\n(3,955 rxns)", "Suzuki-Miyaura\n(5,760 rxns)", "Combined Starter\n(9,715 rxns)"]
    keys = ["buchwald_hartwig", "suzuki_miyaura", "combined_starter"]

    r2_random = [metrics[k]["random"]["test_r2"] for k in keys]
    r2_cond = [metrics[k]["condition_ligand"]["test_r2"] for k in keys]
    mae_random = [metrics[k]["random"]["test_mae"] for k in keys]

    x = np.arange(len(datasets))
    width = 0.34

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    b1 = ax.bar(x - width / 2, r2_random, width, label="Random Split (Test R²)", color="#2563EB", zorder=3)
    b2 = ax.bar(x + width / 2, r2_cond, width, label="Out-of-Condition / Unseen Ligand (Test R²)", color="#0D9488", zorder=3)

    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Test R² Score", fontsize=11, fontweight="bold", color="#162033")
    ax.set_title("Stage 2: DRFP + 5-Fold XGBoost Benchmark", fontsize=12, fontweight="bold", color="#0F172A", pad=28)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=9.5, color="#162033")
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)

    for bar, mae in zip(b1, mae_random):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.025,
            f"R² {h:.3f}\n(MAE {mae:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#1D4ED8",
        )
    for bar in b2:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.025,
            f"R² {h:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0F766E",
        )

    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def generate_screening_chart(demo: dict, out_path: Path) -> Path:
    suz_screen = demo["examples"][0]["screening"]["results"][:10]
    labels = [r["label"] for r in reversed(suz_screen)]
    means = [r["predicted_yield_pct"] for r in reversed(suz_screen)]
    stds = [r["yield_uncertainty_std"] for r in reversed(suz_screen)]

    fig, ax = plt.subplots(figsize=(6.5, 4.1), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    y = np.arange(len(labels))
    colors = ["#93C5FD"] * (len(labels) - 3) + ["#3B82F6", "#2563EB", "#0D9488"]
    bars = ax.barh(y, means, xerr=stds, height=0.62, color=colors, ecolor="#0F172A", capsize=3, zorder=3)

    ax.set_xlim(0, max(means) + 18)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5, color="#162033")
    ax.set_xlabel("Predicted Yield (%) ± Std", fontsize=10, fontweight="bold", color="#162033")
    ax.set_title("Suzuki-Miyaura 45-Condition Screening (Top 10)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.4, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, m, s in zip(bars, means, stds):
        ax.text(
            m + s + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{m:.1f}% ± {s:.1f}",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
        )

    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


# --- PowerPoint Helper Primitives ---

def set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill_color: RGBColor, border_color: RGBColor | None = None, radius: bool = True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if radius:
        shape.adjustments[0] = 0.06
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(1.0)
    else:
        shape.line.fill.background()
    return shape


def add_textbox(
    slide,
    left,
    top,
    width,
    height,
    text: str,
    font_size: int = 13,
    bold: bool = False,
    color: RGBColor = C_TEXT,
    align=PP_ALIGN.LEFT,
    font_name: str = FONT_KR,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    left,
    top,
    width,
    height,
    items: list[tuple[str, str]],
    font_size: int = 12,
    space_after: int = 6,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r1 = p.add_run()
        r1.text = f"• {lead}: " if lead else "• "
        r1.font.name = FONT_KR
        r1.font.size = Pt(font_size)
        r1.font.bold = True
        r1.font.color.rgb = C_TEXT

        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_KR
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = C_MUTED
    return tb


def add_header(slide, section_tag: str, title: str, page_num: int) -> None:
    set_bg(slide, C_BG)
    # Top accent bar
    add_rect(slide, 0, 0, 13.333, 0.08, C_BLUE, radius=False)
    # Section pill
    pill = add_rect(slide, 0.6, 0.28, 2.3, 0.32, C_BLUE_SOFT, C_BLUE)
    pill.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = pill.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = section_tag
    r.font.name = FONT_KR
    r.font.size = Pt(10)
    r.font.bold = True
    r.font.color.rgb = C_BLUE

    add_textbox(slide, 0.6, 0.66, 11.5, 0.55, title, font_size=24, bold=True, color=C_NAVY)
    add_textbox(slide, 12.1, 0.3, 0.7, 0.3, f"{page_num:02d} / 10", font_size=10, color=C_MUTED, align=PP_ALIGN.RIGHT)


def add_badge(slide, left, top, width, height, text: str, bg: RGBColor, fg: RGBColor, font_size: int = 10):
    s = add_rect(slide, left, top, width, height, bg, None)
    s.adjustments[0] = 0.5
    s.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = s.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT_KR
    r.font.size = Pt(font_size)
    r.font.bold = True
    r.font.color.rgb = fg
    return s


def build_presentation() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib_fonts()

    metrics = json.loads((ROOT / "artifacts" / "baseline_metrics.json").read_text(encoding="utf-8"))
    demo = json.loads((ROOT / "docs" / "demo_data.json").read_text(encoding="utf-8"))

    # 1. Generate all visual assets
    bench_png = generate_benchmark_chart(metrics, ASSETS_DIR / "benchmark_r2.png")
    screen_png = generate_screening_chart(demo, ASSETS_DIR / "screening_chart.png")

    mol_suz_r1 = render_mol_png("Brc1ccc2ncccc2c1", ASSETS_DIR / "mol_suz_r1.png", 320, 220)
    mol_suz_r2 = render_mol_png("OB(O)c1cccc2c1cnn2C1CCCCO1", ASSETS_DIR / "mol_suz_r2.png", 320, 220)
    mol_suz_p = render_mol_png("c1cnc2ccc(-c3cccc4c3cnn4C3CCCCO3)cc2c1", ASSETS_DIR / "mol_suz_p.png", 380, 220)

    mol_am_r1 = render_mol_png("O=C(O)c1ccccc1", ASSETS_DIR / "mol_am_r1.png", 320, 220)
    mol_am_r2 = render_mol_png("CCN", ASSETS_DIR / "mol_am_r2.png", 260, 220)
    mol_am_p = render_mol_png("CCNC(=O)c1ccccc1", ASSETS_DIR / "mol_am_p.png", 340, 220)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: Cover
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_NAVY)
    add_rect(s1, 0, 0, 0.22, 7.5, C_BLUE, radius=False)
    add_rect(s1, 0.22, 0, 0.08, 7.5, C_TEAL, radius=False)

    add_badge(s1, 0.9, 1.1, 3.1, 0.38, "AI CHEMINFORMATICS PLATFORM", C_SLATE, RGBColor(94, 234, 212), 11)
    add_textbox(s1, 0.9, 1.75, 11.4, 1.1, "RxnPredictor", font_size=50, bold=True, color=C_WHITE)
    add_textbox(
        s1, 0.9, 2.85, 11.2, 0.85,
        "출발물질과 반응 조건으로부터 생성물 구조 · 수율 · 신뢰도를 예측하는\n2-Stage 유기반응 결과 예측 웹 플랫폼",
        font_size=22, color=RGBColor(203, 213, 225),
    )

    # Tech stack pills
    pills = ["RDKit", "ReactionT5v2-forward", "ReactionT5v2-yield", "DRFP + 5-Fold XGBoost", "ChemSketch 2D", "FastAPI"]
    px = 0.9
    for label in pills:
        w = max(1.25, len(label) * 0.105 + 0.35)
        add_badge(s1, px, 4.4, w, 0.4, label, C_SLATE, RGBColor(147, 197, 253), 10)
        px += w + 0.14

    # Bottom info cards
    info_cards = [
        ("Repository", "github.com/sbtimlee-git/rxn-predictor"),
        ("Architecture", "Stage 1 (Product) → Stage 2 (Yield ± Std)"),
        ("Deployment", "Ubuntu 원클릭 실행 (./run_ubuntu.sh) · Docker"),
    ]
    for i, (k, v) in enumerate(info_cards):
        cx = 0.9 + i * 3.95
        add_rect(s1, cx, 5.55, 3.7, 1.05, C_SLATE, RGBColor(51, 65, 85))
        add_textbox(s1, cx + 0.2, 5.7, 3.3, 0.3, k, font_size=10, bold=True, color=RGBColor(94, 234, 212))
        add_textbox(s1, cx + 0.2, 6.02, 3.3, 0.4, v, font_size=12, color=C_WHITE)

    # =========================================================================
    # SLIDE 2: Problem & 2-Stage Strategy
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "01 · PROBLEM & STRATEGY", "왜 2-Stage 모듈형 아키텍처로 설계했는가?", 2)

    # Left Card: Problem
    add_rect(s2, 0.6, 1.45, 5.85, 3.65, C_WHITE, C_BORDER)
    add_badge(s2, 0.85, 1.68, 2.2, 0.32, "기존 단일 모델의 한계", C_RED_SOFT, C_RED, 10)
    add_bullets(s2, 0.85, 2.15, 5.35, 2.75, [
        ("데이터 구조의 비대칭성", "USPTO/ORD 범용 데이터는 구조가 풍부하지만 조건별 실패 반응(0% 수율)이 부족함"),
        ("HTE 데이터의 높은 조건 민감도", "Buchwald-Hartwig, Suzuki HTE 데이터는 리간드·염기·용매별 수율이 정밀하지만 기질 골격이 제한적"),
        ("단일 End-to-End의 취약점", "구조 예측과 수율 회귀를 한 모델에 묶으면 두 도메인 데이터를 동시에 활용하기 어렵고 확장이 경직됨"),
    ], font_size=12.5, space_after=10)

    # Right Card: Solution
    add_rect(s2, 6.85, 1.45, 5.88, 3.65, C_WHITE, C_BLUE)
    add_badge(s2, 7.1, 1.68, 2.7, 0.32, "RxnPredictor 2-Stage 해법", C_BLUE_SOFT, C_BLUE, 10)
    add_bullets(s2, 7.1, 2.15, 5.4, 2.75, [
        ("Stage 1 — 범용 생성물 구조 예측", "ORD/USPTO 사전학습 ReactionT5v2-forward로 모든 유기반응의 Top-K 생성물 예측 + RDKit 중원자 필터"),
        ("Stage 2 — 도메인 자동 라우팅 수율 예측", "HTE 크로스커플링은 DRFP+5-Fold XGBoost(R² 0.85~0.94), 일반 유기반응은 ORD ReactionT5v2-yield로 자동 분기"),
        ("실전 실험실 워크플로우 통합", "ChemSketch 2D 그리기 → 45조합 조건 스크리닝 → 적용 도메인 경고 → 실험 피드백 재학습까지 연결"),
    ], font_size=12.5, space_after=10)

    # Bottom KPI strip
    kpis = [
        ("9,715건", "정제된 공개 HTE 학습 데이터\n(Buchwald 3,955 + Suzuki 5,760)", C_BLUE),
        ("R² 0.940", "Buchwald-Hartwig 수율 예측\n(MAE 4.71%, 5-Fold 앙상블)", C_TEAL),
        ("범용 확장", "Stage 1 & Stage 2 모두\nORD Transformer 모델 연동 완료", C_NAVY),
        ("8 / 8 통과", "화학 전처리·API·AD·임포터\nPytest 자동화 테스트 & CI", C_GREEN),
    ]
    for i, (val, desc, col) in enumerate(kpis):
        kx = 0.6 + i * 3.08
        add_rect(s2, kx, 5.38, 2.9, 1.55, C_WHITE, C_BORDER)
        add_rect(s2, kx, 5.38, 2.9, 0.08, col, radius=False)
        add_textbox(s2, kx + 0.18, 5.58, 2.55, 0.5, val, font_size=26, bold=True, color=col)
        add_textbox(s2, kx + 0.18, 6.12, 2.55, 0.7, desc, font_size=10.5, color=C_MUTED)

    # =========================================================================
    # SLIDE 3: End-to-End Architecture Diagram
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "02 · SYSTEM ARCHITECTURE", "전체 5단계 End-to-End 파이프라인 구조", 3)

    steps = [
        ("STEP 1", "구조 & 조건 입력", C_NAVY, [
            "• ChemSketch 2D 그리기",
            "• SMILES 직접 입력",
            "• 촉매·리간드·염기·용매",
            "  SMILES 표준화",
            "• 실시간 RDKit 2D 프리뷰",
        ]),
        ("STEP 2", "Stage 1: 생성물 예측", C_BLUE, [
            "• ReactionT5v2-forward",
            "  (ORD 범용 유기반응)",
            "• RDKit SMARTS (고속)",
            "• Beam Search Top-K",
            "• 중원자 보존성 필터링",
        ]),
        ("STEP 3", "Stage 2: 수율 & 불확실성", C_TEAL, [
            "• Auto 도메인 라우팅",
            "• HTE → DRFP+XGBoost",
            "  (5-Fold mean ± std)",
            "• 일반 → ReactionT5-yield",
            "  (ORD 5x MC Dropout)",
        ]),
        ("STEP 4", "신뢰도 & 조건 스크리닝", RGBColor(79, 70, 229), [
            "• Tanimoto 적용 도메인",
            "  (In / Moderate / Out)",
            "• Ligand×Base×Solvent",
            "  45조합 일괄 랭킹",
            "• 오차 막대(±std) 시각화",
        ]),
        ("STEP 5", "Active Learning 루프", C_GREEN, [
            "• 실제 실험 수율 기록",
            "• CSV / Excel 일괄 업로드",
            "• 실측 vs 예측 MAE 추적",
            "• 3배 가중치 백그라운드",
            "  재학습 & 핫 리로드",
        ]),
    ]

    for i, (tag, title, col, lines) in enumerate(steps):
        sx = 0.45 + i * 2.52
        add_rect(s3, sx, 1.65, 2.32, 3.85, C_WHITE, C_BORDER)
        add_rect(s3, sx, 1.65, 2.32, 0.72, col, radius=False)
        add_textbox(s3, sx + 0.12, 1.72, 2.08, 0.25, tag, font_size=9.5, bold=True, color=RGBColor(226, 232, 240))
        add_textbox(s3, sx + 0.12, 1.95, 2.08, 0.36, title, font_size=12.5, bold=True, color=C_WHITE)

        tb = s3.shapes.add_textbox(Inches(sx + 0.12), Inches(2.5), Inches(2.1), Inches(2.85))
        tf = tb.text_frame
        tf.word_wrap = True
        for j, line in enumerate(lines):
            p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            p.space_after = Pt(5)
            r = p.add_run()
            r.text = line
            r.font.name = FONT_KR
            r.font.size = Pt(10.8)
            r.font.color.rgb = C_TEXT

        if i < len(steps) - 1:
            arr = s3.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(sx + 2.35), Inches(3.35), Inches(0.15), Inches(0.28))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_MUTED
            arr.line.fill.background()

    # Bottom feedback loop bar
    add_rect(s3, 0.45, 5.8, 12.43, 1.15, C_WHITE, C_BLUE)
    add_badge(s3, 0.65, 6.02, 2.25, 0.34, "공통 데이터 스키마 원칙", C_BLUE_SOFT, C_BLUE, 10)
    add_textbox(
        s3, 3.05, 5.95, 9.65, 0.85,
        "모든 촉매·리간드·염기·용매·첨가제를 문자열 라벨(One-Hot)이 아닌 표준화된 Canonical SMILES 리스트로 표현합니다.\n"
        "덕분에 학습에 등장하지 않은 신규 리간드/용매에도 일반화가 가능하며, 특정 반응군 2개에서 범용 유기화학으로 매끄럽게 확장됩니다.",
        font_size=12, color=C_TEXT,
    )

    # =========================================================================
    # SLIDE 4: Data Curation & Leakage-Free Splitting
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "03 · DATA PIPELINE", "공개 HTE 데이터 정제 및 데이터 누수 방지 검증 설계", 4)

    # Left: Dataset Curation
    add_rect(s4, 0.6, 1.45, 6.0, 5.55, C_WHITE, C_BORDER)
    add_textbox(s4, 0.85, 1.65, 5.5, 0.4, "1. 공개 HTE 데이터셋 수집 & RDKit 전처리", font_size=15, bold=True, color=C_NAVY)

    ds_rows = [
        ("Buchwald-Hartwig (Ahneman et al., Science 2018)", "3,955건 · C–N 아민화 · Aryl halide × Ligand × Base × Additive", C_BLUE_SOFT, C_BLUE),
        ("Suzuki-Miyaura (Perera et al., Science 2018)", "5,760건 · C–C 커플링 · Quinoline × Indazole-B × Ligand × Base × Solvent", C_TEAL_SOFT, C_TEAL),
    ]
    for i, (t, sub, bg, fg) in enumerate(ds_rows):
        ry = 2.15 + i * 1.05
        add_rect(s4, 0.85, ry, 5.5, 0.9, bg, None)
        add_textbox(s4, 1.02, ry + 0.1, 5.15, 0.34, t, font_size=11.5, bold=True, color=fg)
        add_textbox(s4, 1.02, ry + 0.45, 5.15, 0.35, sub, font_size=10.5, color=C_TEXT)

    add_textbox(s4, 0.85, 4.35, 5.5, 0.35, "자동화 전처리 파이프라인 (scripts/prepare_data.py)", font_size=12.5, bold=True, color=C_NAVY)
    add_bullets(s4, 0.85, 4.75, 5.5, 2.0, [
        ("SMILES 정규화", "RDKit Canonicalization, 페로센 리간드(dppf/dtbpf) 음이온 표준화, 100% 유효성 통과"),
        ("Reaction SMILES 조립", "reactants>reagents.conditions>product 포맷 통일 및 Parquet 저장"),
        ("병렬 DRFP 캐싱", "2048-bit Differential Reaction Fingerprint를 멀티프로세스 1회 인코딩 후 .npy 캐싱"),
    ], font_size=11.2, space_after=6)

    # Right: Splitters
    add_rect(s4, 6.85, 1.45, 5.88, 5.55, C_WHITE, C_BORDER)
    add_textbox(s4, 7.1, 1.65, 5.4, 0.4, "2. 누수 방지 3종 데이터 분할 전략 (splitters.py)", font_size=15, bold=True, color=C_NAVY)

    split_cards = [
        ("Random Split (80 / 20)", "전체 조건 조합 공간 내 보간(Interpolation) 성능의 상한선 검증", C_BLUE_SOFT, C_BLUE),
        ("Out-of-Condition Split (미지 리간드)", "학습에 한 번도 등장하지 않은 신규 리간드에 대한 일반화 성능 평가\n→ Buchwald R² 0.524 / Suzuki R² 0.627 달성", C_TEAL_SOFT, C_TEAL),
        ("Murcko Scaffold Split (미지 골격)", "Bemis-Murcko 골격 단위로 분리해 완전히 새로운 기질에 대한 외삽 한계 진단\n→ HTE 골격 수 한계 파악 → ORD 범용 모델(ReactionT5v2-yield) 도입 근거 도출", C_AMBER_SOFT, C_AMBER),
    ]
    for i, (title, desc, bg, fg) in enumerate(split_cards):
        sy = 2.2 + i * 1.52
        add_rect(s4, 7.1, sy, 5.38, 1.35, bg, None)
        add_textbox(s4, 7.28, sy + 0.1, 5.0, 0.34, title, font_size=12.5, bold=True, color=fg)
        add_textbox(s4, 7.28, sy + 0.46, 5.0, 0.8, desc, font_size=11, color=C_TEXT)

    # =========================================================================
    # SLIDE 5: Stage 1 General Product Prediction (with real RDKit 2D PNGs!)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "04 · STAGE 1 PRODUCT PREDICTION", "범용 생성물 구조 예측: ReactionT5v2-forward + 화학적 후처리", 5)

    # Case 1: Suzuki-Miyaura visual card
    add_rect(s5, 0.6, 1.4, 12.13, 2.25, C_WHITE, C_BORDER)
    add_badge(s5, 0.8, 1.55, 2.6, 0.3, "Case A · Suzuki-Miyaura", C_BLUE_SOFT, C_BLUE, 10)
    add_textbox(s5, 3.55, 1.55, 8.8, 0.3, "6-Bromoquinoline + Indazole Boronic Acid  →  Top-1 정확 예측 (추론 ~3.7s, CPU)", font_size=11.5, bold=True, color=C_TEXT)

    s5.shapes.add_picture(str(mol_suz_r1), Inches(0.85), Inches(1.92), height=Inches(1.5))
    add_textbox(s5, 3.1, 2.45, 0.45, 0.45, "+", font_size=24, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
    s5.shapes.add_picture(str(mol_suz_r2), Inches(3.55), Inches(1.92), height=Inches(1.5))
    add_textbox(s5, 5.85, 2.25, 1.7, 0.85, "Pd(OAc)₂ / SPhos\nK₃PO₄, THF\n────────▶", font_size=10, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)
    s5.shapes.add_picture(str(mol_suz_p), Inches(7.6), Inches(1.92), height=Inches(1.5))
    add_rect(s5, 10.35, 2.02, 2.15, 1.32, C_TEAL_SOFT, C_TEAL)
    add_textbox(s5, 10.45, 2.12, 1.95, 0.3, "Stage 2 자동 라우팅", font_size=9.5, bold=True, color=C_TEAL)
    add_textbox(s5, 10.45, 2.44, 1.95, 0.45, "44.6% ± 1.2%", font_size=18, bold=True, color=C_NAVY)
    add_textbox(s5, 10.45, 2.94, 1.95, 0.3, "DRFP + XGBoost", font_size=9.5, color=C_MUTED)

    # Case 2: General Organic Amide Coupling visual card
    add_rect(s5, 0.6, 3.8, 12.13, 2.25, C_WHITE, C_BORDER)
    add_badge(s5, 0.8, 3.95, 3.15, 0.3, "Case B · General Organic (템플릿 없음)", C_TEAL_SOFT, C_TEAL, 10)
    add_textbox(s5, 4.1, 3.95, 8.3, 0.3, "Benzoic Acid + Ethylamine  →  N-Ethylbenzamide 정확 예측 (추론 ~1.2s, CPU)", font_size=11.5, bold=True, color=C_TEXT)

    s5.shapes.add_picture(str(mol_am_r1), Inches(0.85), Inches(4.32), height=Inches(1.5))
    add_textbox(s5, 3.15, 4.85, 0.45, 0.45, "+", font_size=24, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
    s5.shapes.add_picture(str(mol_am_r2), Inches(3.8), Inches(4.32), height=Inches(1.5))
    add_textbox(s5, 5.85, 4.65, 1.7, 0.85, "Et₃N, DMF\n25°C, 12h\n────────▶", font_size=10, bold=True, color=C_TEAL, align=PP_ALIGN.CENTER)
    s5.shapes.add_picture(str(mol_am_p), Inches(7.75), Inches(4.32), height=Inches(1.5))
    add_rect(s5, 10.35, 4.42, 2.15, 1.32, C_BLUE_SOFT, C_BLUE)
    add_textbox(s5, 10.45, 4.52, 1.95, 0.3, "Stage 2 자동 라우팅", font_size=9.5, bold=True, color=C_BLUE)
    add_textbox(s5, 10.45, 4.84, 1.95, 0.45, "71.9% ± 1.1%", font_size=18, bold=True, color=C_NAVY)
    add_textbox(s5, 10.45, 5.34, 1.95, 0.3, "ReactionT5v2-yield", font_size=9.5, color=C_MUTED)

    # Bottom 3-step post-processing strip
    add_rect(s5, 0.6, 6.22, 12.13, 0.82, C_NAVY, None)
    add_textbox(
        s5, 0.85, 6.38, 11.6, 0.5,
        "화학적 후처리 파이프라인:   ① Beam Search Top-K Softmax 확률 산출   →   ② RDKit 유효성 검증 & Canonical 중복 병합   →   ③ 중원자 보존성 필터 (반응물에 없는 환각 원소 자동 제거)",
        font_size=11.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER,
    )

    # =========================================================================
    # SLIDE 6: Stage 2 Benchmark & Domain-Aware Routing
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "05 · STAGE 2 YIELD & BENCHMARK", "수율 예측 벤치마크 및 도메인 자동 라우팅 (Auto-Routing)", 6)

    # Left: Real Matplotlib Benchmark Chart
    add_rect(s6, 0.6, 1.45, 6.75, 5.55, C_WHITE, C_BORDER)
    s6.shapes.add_picture(str(bench_png), Inches(0.75), Inches(1.6), width=Inches(6.45))
    add_textbox(
        s6, 0.85, 5.95, 6.25, 0.9,
        "• Buchwald-Hartwig Random Test R² = 0.9403 (MAE 4.71%) — 원 논문(DRFP) 수준 재현\n"
        "• 학습에 없던 신규 리간드(Out-of-Condition)에서도 R² 0.52 ~ 0.63 일반화 확인",
        font_size=10.8, color=C_MUTED,
    )

    # Right: Domain-Aware Auto Routing Diagram
    add_rect(s6, 7.55, 1.45, 5.18, 5.55, C_WHITE, C_BORDER)
    add_textbox(s6, 7.8, 1.65, 4.7, 0.4, "Stage 2 도메인 자동 라우팅 전략", font_size=15, bold=True, color=C_NAVY)

    add_rect(s6, 7.8, 2.2, 4.68, 1.65, C_BLUE_SOFT, C_BLUE)
    add_textbox(s6, 7.98, 2.32, 4.3, 0.35, "1. HTE 특화 엔진: DRFP + 5-Fold XGBoost", font_size=12, bold=True, color=C_BLUE)
    add_textbox(
        s6, 7.98, 2.7, 4.35, 1.05,
        "• 대상: Suzuki-Miyaura / Buchwald-Hartwig\n"
        "• 강점: 리간드·염기·용매 미세 변화에 극도로 민감\n"
        "• 불확실성: 5-Fold 앙상블 예측 표준편차 (± std)",
        font_size=10.8, color=C_TEXT,
    )

    add_rect(s6, 7.8, 4.08, 4.68, 1.65, C_TEAL_SOFT, C_TEAL)
    add_textbox(s6, 7.98, 4.2, 4.3, 0.35, "2. 범용 엔진: ReactionT5v2-yield (ORD)", font_size=12, bold=True, color=C_TEAL)
    add_textbox(
        s6, 7.98, 4.58, 4.35, 1.05,
        "• 대상: general_organic (아마이드, 환원, SNAr 등)\n"
        "• 강점: Open Reaction Database 기반 범용 유기반응 커버\n"
        "• 불확실성: 5회 MC Dropout 샘플링 (± std)",
        font_size=10.8, color=C_TEXT,
    )

    add_rect(s6, 7.8, 5.95, 4.68, 0.82, C_NAVY, None)
    add_textbox(
        s6, 7.95, 6.08, 4.38, 0.56,
        "웹 UI에서 Auto / DRFP+XGB / ReactionT5v2-yield\n3가지 모드를 즉시 전환하며 예측값 비교 가능",
        font_size=10.8, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER,
    )

    # =========================================================================
    # SLIDE 7: Feature 1 - ChemSketch 2D Editor Bridge
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "06 · FEATURE ① CHEMSKETCH BRIDGE", "자체 ChemSketch 2D 구조 편집기 양방향 연동", 7)

    # Visual Bridge Architecture
    # Left box: RxnPredictor Web UI
    add_rect(s7, 0.6, 1.65, 4.1, 3.6, C_WHITE, C_BLUE)
    add_rect(s7, 0.6, 1.65, 4.1, 0.65, C_BLUE, radius=False)
    add_textbox(s7, 0.8, 1.78, 3.7, 0.4, "RxnPredictor Web UI (Parent)", font_size=14, bold=True, color=C_WHITE)
    add_bullets(s7, 0.8, 2.5, 3.7, 2.5, [
        ("원클릭 편집기 호출", "Reactant 1 / 2 옆 '✏️ ChemSketch로 그리기' 버튼"),
        ("초기 구조 로드", "기존 SMILES를 쿼리 & postMessage로 즉시 전달"),
        ("실시간 프리뷰 갱신", "적용 즉시 RDKit 2D SVG 자동 렌더링"),
    ], font_size=11.5, space_after=10)

    # Middle: Bidirectional postMessage arrows
    msgs = [
        ("chemsketch:load", "기존 SMILES → 캔버스 로드", C_BLUE, True),
        ("chemsketch:change", "드로잉 중 실시간 SMILES 동기화", C_TEAL, False),
        ("chemsketch:export", "완성 구조 즉시 입력창 반영", C_GREEN, False),
    ]
    for i, (ev, desc, col, to_right) in enumerate(msgs):
        my = 2.1 + i * 0.98
        add_rect(s7, 4.95, my, 3.43, 0.78, C_WHITE, col)
        arrow_sym = "──▶" if to_right else "◀──"
        add_textbox(s7, 5.05, my + 0.08, 3.23, 0.3, f"{arrow_sym}  {ev}", font_size=11.5, bold=True, color=col, align=PP_ALIGN.CENTER)
        add_textbox(s7, 5.05, my + 0.4, 3.23, 0.3, desc, font_size=10, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Right box: ChemSketch iframe
    add_rect(s7, 8.63, 1.65, 4.1, 3.6, C_WHITE, C_TEAL)
    add_rect(s7, 8.63, 1.65, 4.1, 0.65, C_TEAL, radius=False)
    add_textbox(s7, 8.83, 1.78, 3.7, 0.4, "sbtimlee-git/chemsketch (iframe)", font_size=14, bold=True, color=C_WHITE)
    add_bullets(s7, 8.83, 2.5, 3.7, 2.5, [
        ("ChemDraw 스타일 드로잉", "단일/이중/삼중/입체결합, 고리·헤테로고리 스캐폴드"),
        ("작용기 & PubChem 검색", "18종 작용기 프리셋 및 CAS/화합물명 즉시 불러오기"),
        ("embedBridge.ts 호환", "별도 빌드 없이 GitHub Pages 배포본 그대로 임베드"),
    ], font_size=11.5, space_after=10)

    # Bottom UX highlights
    add_rect(s7, 0.6, 5.55, 12.13, 1.4, C_WHITE, C_BORDER)
    add_badge(s7, 0.85, 5.75, 2.6, 0.32, "화학자 친화 UX 편의 기능", C_TEAL_SOFT, C_TEAL, 10)
    add_textbox(
        s7, 0.85, 6.18, 11.6, 0.6,
        "• 두 반응물(A.B)을 한 캔버스에 동시에 그린 경우 'Reactant 1 & 2로 분리 적용' 버튼이 자동 활성화되어 한 번에 두 입력창에 분리 입력됩니다.\n"
        "• SMILES 문법을 외우지 않아도 복잡한 헤테로고리/입체화학 출발물질을 10초 안에 그려 바로 예측할 수 있습니다.",
        font_size=11.8, color=C_TEXT,
    )

    # =========================================================================
    # SLIDE 8: Feature 2 - Condition Screening & Applicability Domain
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "07 · FEATURE ② SCREENING & AD", "45개 조건 조합 일괄 스크리닝 & Tanimoto 적용 도메인(AD)", 8)

    # Left: Real Screening Bar Chart
    add_rect(s8, 0.6, 1.45, 6.85, 5.55, C_WHITE, C_BORDER)
    s8.shapes.add_picture(str(screen_png), Inches(0.75), Inches(1.58), width=Inches(6.55))
    add_textbox(
        s8, 0.85, 5.98, 6.35, 0.85,
        "• 웹 UI에서 Ligand × Base × Solvent를 복수 선택하면 Stage 1 생성물에 대해 전체 조합을\n"
        "  일괄 추론하고 예상 수율 순위 + 불확실성 오차 막대(± std)로 시각화합니다.",
        font_size=10.8, color=C_MUTED,
    )

    # Right: Applicability Domain 3-tier traffic light
    add_rect(s8, 7.65, 1.45, 5.08, 5.55, C_WHITE, C_BORDER)
    add_textbox(s8, 7.9, 1.65, 4.6, 0.4, "적용 도메인(AD) 실시간 신뢰도 판별", font_size=15, bold=True, color=C_NAVY)
    add_textbox(
        s8, 7.9, 2.08, 4.6, 0.55,
        "Morgan Fingerprint(r=2, 2048-bit) 기반 Tanimoto 유사도\nScore = 0.65 × 기질 유사도 + 0.35 × 조건 유사도",
        font_size=10.5, color=C_MUTED,
    )

    ad_cards = [
        ("In-Domain (≥ 65%)", "높은 신뢰도 · HTE 학습 기질/조건과 높은 유사도\nDRFP+XGBoost 고정밀 예측 신뢰 가능", C_GREEN_SOFT, C_GREEN),
        ("Moderate AD (35 ~ 65%)", "부분 외삽 · 일부 신규 치환기/조건 포함\n예상 수율과 함께 불확실성(± std) 반드시 확인", C_AMBER_SOFT, C_AMBER),
        ("Out-of-Domain (< 35%)", "외삽 주의 · HTE 학습 영역 밖의 신규 기질\nORD 범용 모델(ReactionT5v2-yield) 활용 권장", C_RED_SOFT, C_RED),
    ]
    for i, (t, d, bg, fg) in enumerate(ad_cards):
        ay = 2.82 + i * 1.32
        add_rect(s8, 7.9, ay, 4.58, 1.15, bg, fg)
        add_textbox(s8, 8.08, ay + 0.1, 4.2, 0.32, t, font_size=12, bold=True, color=fg)
        add_textbox(s8, 8.08, ay + 0.44, 4.2, 0.62, d, font_size=10.5, color=C_TEXT)

    # =========================================================================
    # SLIDE 9: Feature 3 - Lab Feedback & Active Learning Loop
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "08 · FEATURE ③ ACTIVE LEARNING", "자체 실험 데이터 임포트 & Active Learning 재학습 루프", 9)

    loop_steps = [
        ("1. 단건 기록 & 일괄 업로드", C_BLUE,
         "• 웹 UI에서 예측 직후 실제 수율(%) 입력\n"
         "• CSV / Excel(.xlsx) 파일 일괄 업로드\n"
         "• 영문·국문 컬럼명 자동 인식\n"
         "  (reactant_1, 출발물질1, 수율 등)\n"
         "• 샘플 템플릿 CSV 원클릭 다운로드"),
        ("2. 검증 & 피드백 축적", C_TEAL,
         "• RDKit Canonical SMILES 유효성 검증\n"
         "• 오류 행 자동 스킵 및 상세 리포트\n"
         "• data/feedback/experiments.jsonl 저장\n"
         "• 실측 수율 vs 모델 예측 수율\n"
         "  누적 MAE 실시간 자동 추적"),
        ("3. 가중 재학습 & 핫 리로드", C_GREEN,
         "• 웹 UI 버튼 1회 또는 CLI 실행\n"
         "  (scripts/retrain_with_feedback.py)\n"
         "• 기존 HTE + 신규 실험 데이터(3배 가중)\n"
         "• 백그라운드 5-Fold XGBoost 재학습\n"
         "• 서버 재시작 없이 모델 즉시 반영"),
    ]
    for i, (title, col, body) in enumerate(loop_steps):
        lx = 0.6 + i * 4.12
        add_rect(s9, lx, 1.65, 3.88, 3.7, C_WHITE, C_BORDER)
        add_rect(s9, lx, 1.65, 3.88, 0.6, col, radius=False)
        add_textbox(s9, lx + 0.18, 1.78, 3.55, 0.36, title, font_size=13.5, bold=True, color=C_WHITE)
        add_textbox(s9, lx + 0.18, 2.45, 3.55, 2.75, body, font_size=11.5, color=C_TEXT)
        if i < 2:
            arr = s9.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(lx + 3.92), Inches(3.32), Inches(0.16), Inches(0.28))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_MUTED
            arr.line.fill.background()

    # Bottom value proposition
    add_rect(s9, 0.6, 5.65, 12.13, 1.25, C_NAVY, None)
    add_textbox(
        s9, 0.9, 5.82, 11.5, 0.9,
        "Active Learning 기대 효과:  공개 데이터셋 기반 범용 모델로 즉시 시작한 뒤, 연구실 고유의 기질·촉매·실패 실험 데이터를\n"
        "CSV/Excel로 축적해 재학습할수록 우리 연구실 반응 공간에 특화된 맞춤형 수율 예측기로 지속 진화합니다.",
        font_size=13, bold=True, color=C_WHITE,
    )

    # =========================================================================
    # SLIDE 10: Ubuntu Execution & Future Roadmap
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "09 · DEPLOYMENT & ROADMAP", "Ubuntu 원클릭 실행 방법 및 향후 고도화 로드맵", 10)

    # Left: Ubuntu Deployment Card
    add_rect(s10, 0.6, 1.45, 6.2, 5.55, C_WHITE, C_BORDER)
    add_textbox(s10, 0.85, 1.65, 5.7, 0.4, "Ubuntu 원클릭 실행 (./run_ubuntu.sh)", font_size=15, bold=True, color=C_NAVY)

    code_box = add_rect(s10, 0.85, 2.15, 5.7, 2.15, C_NAVY, None)
    add_textbox(
        s10, 1.05, 2.3, 5.35, 1.9,
        "# 1. 필수 패키지 (최초 1회)\n"
        "sudo apt-get update && sudo apt-get install -y \\\n"
        "  git python3-venv libxrender1 libxext6\n\n"
        "# 2. 클론 및 원클릭 실행\n"
        "git clone https://github.com/sbtimlee-git/rxn-predictor.git\n"
        "cd rxn-predictor && ./run_ubuntu.sh",
        font_size=10.5, color=RGBColor(167, 243, 208), font_name="Consolas",
    )

    add_textbox(s10, 0.85, 4.5, 5.7, 0.35, "접속 및 Docker 실행", font_size=13, bold=True, color=C_NAVY)
    add_bullets(s10, 0.85, 4.9, 5.7, 1.9, [
        ("웹 브라우저 접속", "로컬 http://localhost:8000 · 사내망 http://<우분투IP>:8000"),
        ("Docker 실행", "docker build -t rxn-predictor . && docker run -p 8000:8000 rxn-predictor"),
        ("GitHub CI", "Push/PR마다 Pytest 8종 자동 검증 (.github/workflows/ci.yml)"),
    ], font_size=11.2, space_after=8)

    # Right: Roadmap
    add_rect(s10, 7.05, 1.45, 5.68, 5.55, C_WHITE, C_BORDER)
    add_textbox(s10, 7.3, 1.65, 5.2, 0.4, "향후 고도화 로드맵", font_size=15, bold=True, color=C_NAVY)

    roadmap = [
        ("Phase 5 · 입체/위치선택성 (ee / dr) 예측", "키랄 리간드 3D/DFT 기술자 결합으로 비대칭 합성 선택성까지 확장", C_BLUE_SOFT, C_BLUE),
        ("Phase 6 · 다단계 역합성(Retrosynthesis) 연계", "ReactionT5v2-retrosynthesis 연결로 목표 분자 → 경로 탐색 → 조건 최적화 통합", C_TEAL_SOFT, C_TEAL),
        ("Phase 7 · GPU 파인튜닝 & ELN 자동 연동", "자체 연구실 DB(ELN)와 API 연동하여 야간 배치 파인튜닝 자동화", C_GREEN_SOFT, C_GREEN),
    ]
    for i, (t, d, bg, fg) in enumerate(roadmap):
        ry = 2.22 + i * 1.5
        add_rect(s10, 7.3, ry, 5.18, 1.3, bg, None)
        add_textbox(s10, 7.5, ry + 0.14, 4.8, 0.35, t, font_size=12.5, bold=True, color=fg)
        add_textbox(s10, 7.5, ry + 0.54, 4.8, 0.65, d, font_size=11, color=C_TEXT)

    prs.save(OUT_PPTX)
    print(f"Saved presentation -> {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_presentation()
