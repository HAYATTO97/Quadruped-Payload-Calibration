#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""고급강화학습 Project 1 보고서(.docx)를 repo 내용으로 생성한다.

내용 출처: README.md, GUIDE.md, docs/experiment_background.md,
mdp.py / agent.py, results/eval_3way_20260612/.
"""
import os
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
OUT = os.path.join(ROOT, "payload_rl_RL_Project_Report.docx")
KFONT = "맑은 고딕"  # Malgun Gothic (Word substitutes if absent)


def set_kfont(run):
    run.font.name = KFONT
    r = run._element
    r.rPr.rFonts.set(qn("w:eastAsia"), KFONT)


def style_base(doc):
    st = doc.styles["Normal"]
    st.font.name = KFONT
    st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), KFONT)
    for h, sz in (("Heading 1", 15), ("Heading 2", 12.5), ("Heading 3", 11)):
        s = doc.styles[h]
        s.font.name = KFONT
        s.element.rPr.rFonts.set(qn("w:eastAsia"), KFONT)
        s.font.size = Pt(sz)
        s.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)


def P(doc, text="", bold=False, size=None, align=None, italic=False):
    p = doc.add_paragraph()
    if align:
        p.alignment = align
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    set_kfont(r)
    return p


def bullets(doc, items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(it)
        set_kfont(r)


def table(doc, header, rows):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        run = c.paragraphs[0].add_run(h)
        run.bold = True
        set_kfont(run)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            set_kfont(run)
    return t


def figure(doc, path, caption, width=6.2):
    if not os.path.exists(path):
        return
    doc.add_picture(path, width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9)
    set_kfont(r)


def main():
    doc = Document()
    style_base(doc)

    # ── Title ──
    P(doc, "고급강화학습 (Advanced RL) 2026-1 · Project 1 보고서",
      size=11, align=WD_ALIGN_PARAGRAPH.CENTER)
    P(doc)
    P(doc, "SAC 기반 4족 보행 로봇 페이로드 무게중심 자동 보정", bold=True,
      size=18, align=WD_ALIGN_PARAGRAPH.CENTER)
    P(doc, "— 정지 1-회 보정 Bandit 환경 설계 및 RL/BO 비교 —", size=12,
      align=WD_ALIGN_PARAGRAPH.CENTER)
    P(doc)
    P(doc, "주제 1: 개인 연구주제와 접목한 커스텀 강화학습 환경 구성 및 적용",
      align=WD_ALIGN_PARAGRAPH.CENTER, italic=True)
    P(doc)
    P(doc, "세종대학교 AI로봇학과", align=WD_ALIGN_PARAGRAPH.CENTER)
    P(doc, "성명 / 학번: __________________", align=WD_ALIGN_PARAGRAPH.CENTER)
    P(doc, "제출일: 2026-06-15", align=WD_ALIGN_PARAGRAPH.CENTER)
    P(doc)
    P(doc, "GitHub: Quadruped-Payload-Calibration (ROS2 패키지 payload_rl)",
      align=WD_ALIGN_PARAGRAPH.CENTER, size=9, italic=True)
    doc.add_page_break()

    # ── 0. 요약 ──
    doc.add_heading("0. 요약 (Abstract)", level=1)
    P(doc, "4족 보행 로봇(Ghost Robotics Vision 60)에 약 9kg 페이로드를 적재하면 "
      "무게중심 오프셋으로 인해 직진 시 횡편차(lateral drift)가 발생한다. 본 프로젝트는 "
      "이 무게중심 보정 파라미터(PC_PEXTB_X/Y)와 질량을 강화학습으로 자동 추정하는 "
      "커스텀 환경을 설계하고, 실제 로봇에서 SAC(Soft Actor-Critic)를 적용했다. 보정값을 "
      "정지 상태에서 1회 결정하고 출발해 마커까지 직진하며 횡편차로 평가하는 horizon=1 "
      "bandit으로 문제를 정식화했다. 실기 3-way 검증 결과 무보정 8.30cm → GP 4.64cm → "
      "SAC 3.76cm 로 횡편차를 최대 55% 감소시켰으며(무보정 대비 두 방법 모두 유의, "
      "p < 0.005), 드리프트율 부호 분석으로 최적 오프셋 y* ≈ −0.019m 를 식별했다. "
      "GP와 SAC 사이의 차이는 조건당 8 trial 표본에서 유의하지 않았다(p = 0.46).")

    # ── 1. 문제 정의 ──
    doc.add_heading("1. 해결하고자 하는 문제 정의", level=1)
    doc.add_heading("1.1 배경", level=2)
    bullets(doc, [
        "4족 로봇에 페이로드(로봇팔+그리퍼+Jetson+배터리, ~9kg)를 실으면 무게중심이 "
        "로봇 몸통 중심에서 벗어난다.",
        "V60은 무게중심 오프셋을 PC_PEXTB_X(전후), PC_PEXTB_Y(좌우) 두 파라미터(단위 m)로 "
        "관리하며, 자세 안정화 제어기가 이 값으로 발바닥 압력 분배를 결정한다.",
        "이 값이 실제와 어긋나면 한쪽 다리에 하중이 편중되어 pitch/roll이 0에서 벗어나고, "
        "걸을 때 직진성이 악화(횡편차 발생)된다.",
    ])
    doc.add_heading("1.2 왜 강화학습인가", level=2)
    P(doc, "근본 질문: \"정지 시 IMU가 0이면 주행 시 직진성도 OK인가?\" → 그렇지 않다. "
      "하중 크기·위치마다 최적점이 달라 정적 IMU만으로는 기준이 모호하며, 주행 중 성능을 "
      "직접 정량 평가해 보정해야 한다. 수동/평균무게/비파괴 추정 방식은 누적 오차·별도 "
      "센서·이동 중 보정 불가 등의 한계가 있어, 주행 성능을 보상으로 삼아 보정값을 직접 "
      "탐색하는 RL이 적합하다.")
    table(doc, ["보정 방식", "장점", "단점"], [
        ["수동 입력", "단순", "작업자 의존, 누적 오차"],
        ["평균무게 입력", "자동화 가능", "개수 감지 필요, 오차"],
        ["비파괴 추정", "정밀", "별도 센서/알고리즘, 복잡"],
        ["RL 기반 보정", "이동 중 보정, 환경 무관, 단순", "학습 비용, 초기 튜닝"],
    ])

    # ── 2. 환경 설계 ──
    doc.add_heading("2. 강화학습 환경 설계", level=1)
    P(doc, "로봇이 정지한 상태에서 보정값(offset_x, offset_y, payload_mass)을 1회 결정하고 "
      "출발해, 마커(AprilTag)까지 직진하며 측정한 횡편차로 그 보정값을 평가한다. 한 trial이 "
      "한 번의 결정으로 끝나는 horizon=1 bandit (γ=0) 구조다.")
    doc.add_heading("2.1 측정 및 실행 환경 (ROS2 + 실제 로봇)", level=2)
    bullets(doc, [
        "플랫폼: Ghost Robotics Vision 60 / Jetson AGX Orin (aarch64) / ROS2 Humble",
        "센서: ZED 2i 스테레오 카메라로 AprilTag(tag36h11, 0.50m) 검출, 마커 좌표계 기준 "
        "횡편차 측정 (실측 교차검증). 보정값은 Ghost SDK /set_param 서비스로 적용.",
        "Gym 환경이 아닌 실제 로봇 기반 커스텀 환경 — sac_calibrator(ROS 노드)가 센서 "
        "스냅샷·마커 추적·twist 제어·buffer·학습을 통합하고, stationary_fsm이 trial 상태기계를 관리.",
    ])
    doc.add_heading("2.2 Trial 상태 머신 (bandit, horizon=1)", level=2)
    bullets(doc, [
        "STANDSTILL: 4초 정지, 관측 여러 프레임 평균 수집 + 마커 기준선 고정",
        "DECIDE: SAC actor가 action(Δoffset_x, Δoffset_y, Δmass) 산출 → /set_param 적용",
        "FORWARD: 4m 출발 → 마커 1.5m 근접까지(=2.5m 이동) 직진, 진행 중 d_lateral 측정",
        "REWARD: d_lateral RMS로 reward 계산 → replay buffer push → (학습 trial) SAC 업데이트",
        "WAIT_RETURN: offset/mass init 복귀 후 다음 trial 시작 위치로 복귀",
    ])

    # ── 3. 상태/행동/보상/종료 ──
    doc.add_heading("3. 상태·행동 공간, 보상 함수, 종료 조건", level=1)
    doc.add_heading("3.1 상태 공간 (Observation)", level=2)
    P(doc, "관측 32차원 = 자세 proprioception 29D + 에이전트 상태 3D. 배포 시에도 가용한 "
      "정보만 사용(odom 속도·yaw·d_lateral 제외 — 센서 장애/드리프트/GPS 불가 대비).")
    table(doc, ["구성", "차원", "내용"], [
        ["attitude", "2", "roll, pitch (IMU, 페이로드 불균형 직접 신호)"],
        ["angular rate", "3", "gyro x/y/z (동적 안정성)"],
        ["joint position", "12", "보행 패턴·보상 자세 반영"],
        ["joint velocity", "12", "보행 동역학"],
        ["agent state", "3", "현재 offset_x, offset_y, payload_mass (자기 설정값)"],
    ])
    P(doc, "정지 모드는 history_k=1 (시간적 동역학 없음) → 정책 입력 차원 = obs(32) + "
      "직전 action(3) = 35D.")
    doc.add_heading("3.2 행동 공간 (Action)", level=2)
    P(doc, "연속 3차원: (Δoffset_x, Δoffset_y, Δpayload_mass). 매 step에서 보정값의 증분을 "
      "출력하고 박스 제약 내로 clip한다 (정지 모드 Δoffset ±0.08m, Δmass ±1.0kg). "
      "offset/mass 절대 범위도 제한(offset 박스, mass [8,10]kg).")
    doc.add_heading("3.3 보상 함수 (Reward)", level=2)
    P(doc, "R = −α·d_lateral² − β·(|Δx|+|Δy|+|Δmass|) − C·max(0, |d_lateral|−S)²", bold=True,
      align=WD_ALIGN_PARAGRAPH.CENTER)
    bullets(doc, [
        "α (=14, 정지): 직진 횡편차 제곱 페널티 — 핵심 목표",
        "β (=0.5): action 크기 페널티 — 불필요한 큰 보정 억제",
        "C·max(0,|d|−S)² (S=0.25m): soft boundary, 큰 편차에 급증 페널티",
        "hard limit 0.5m 초과 시 terminal 페널티 −10, 넘어짐(fall) 감지 시 −50",
    ])
    doc.add_heading("3.4 에피소드 종료 조건", level=2)
    table(doc, ["종료(reason)", "조건", "처리"], [
        ["success", "마커 1.5m 근접 (정상 2.5m 직진 완료)", "d_lat RMS로 reward, buffer 반영"],
        ["d_lateral_limit", "전진 중 |d_lat|>0.5m (연속 3프레임)", "terminal 페널티, abort"],
        ["fall", "roll/pitch > 8° (넘어짐)", "−50 페널티"],
        ["marker_lost", "마커 연속 미검출", "drift/일시소실 분류 — drift만 buffer 반영"],
    ])

    # ── 4. 알고리즘 ──
    doc.add_heading("4. 강화학습 알고리즘 선택 및 적용", level=1)
    doc.add_heading("4.1 SAC 선택 이유", level=2)
    bullets(doc, [
        "행동 공간이 연속(offset/mass 증분)이라 continuous control에 강한 off-policy "
        "알고리즘이 적합.",
        "SAC는 entropy 최대화(자동 α 튜닝)로 탐색-활용 균형을 자동 조절 → 실기 데이터가 "
        "비싼 본 환경에서 표본 효율적.",
        "off-policy replay buffer 재사용으로 정지 trial을 모아 오프라인 재학습에 그대로 활용 가능.",
    ])
    P(doc, "주요 하이퍼파라미터: hidden_dim 128(bandit이라 작게), lr 3e-4, init_alpha 0.3, "
      "batch_size 16, warmup 32(random 탐색→이후 policy), updates_per_step 30.")
    doc.add_heading("4.2 Offline SAC (γ=0 bandit)", level=2)
    P(doc, "정지 보정은 horizon=1 (γ=0)이라 Bellman target term이 사라져 Q(s,a)≈r 의 단순 "
      "supervised regression이 된다. 따라서 OOD extrapolation 문제가 없어 CQL/BCQ 같은 "
      "pessimism 장치 없이 수집 buffer만으로 PC에서 안전하게 재학습할 수 있다.")
    doc.add_heading("4.3 비교군: 베이지안 최적화(GP/BO)", level=2)
    P(doc, "동일 (θ, |d_lateral|) 데이터에 Gaussian Process를 적합해 박스 내 argmin = 최적 "
      "보정값 θ̂ 를 추출(winner's curse 회피). 단일 payload의 파라미터 추정 문제에서 "
      "데이터 효율이 좋아 SAC의 비교·검증 기준선으로 사용했다.")

    # ── 5. 학습 과정 및 결과 ──
    doc.add_heading("5. 학습 과정 및 결과 분석", level=1)
    doc.add_heading("5.1 파이프라인", level=2)
    P(doc, "Online SAC 수집(로봇, 정지) → marker_lost 오염 buffer 정제 → Offline 재학습"
      "(SAC γ=0 + GP/BO) → 실기 3-way 평가(A/B/C). 수집 중 마커 소실 보상 오염(약 30%)을 "
      "발견해 drift/일시소실로 분류 정제하고, 오염이 정책에 미친 순효과를 dirty vs clean "
      "buffer로 정량 비교했다.")
    doc.add_heading("5.2 실기 3-way 평가 결과", level=2)
    P(doc, "각 조건 success 8 trial, 마커 2.5m 직진 후 평균 |횡편차| 측정:")
    table(doc, ["조건", "설정 (offset_x, offset_y, mass)", "평균 |횡편차|", "무보정 대비"], [
        ["A 무보정", "(0, 0, 8.0)", "8.30 ± 1.83 cm", "—"],
        ["B GP θ̂", "(0, −0.03, 9.0)", "4.64 ± 1.53 cm", "−44%"],
        ["C SAC actor", "clean82 deterministic", "3.76 ± 2.80 cm", "−55%"],
    ])
    figure(doc, os.path.join(ROOT, "docs", "eval3way_20260612.png"),
           "그림 1. 3-way 평가: (좌상)trial별 횡편차, (우상)직진 궤적, "
           "(좌하)드리프트율, (우하)offset_y–드리프트율 회귀 → y*")
    doc.add_heading("5.3 분석", level=2)
    bullets(doc, [
        "무보정 대비 보정 효과는 통계적으로 유의: A vs B t = 4.35 (p = 0.0007), "
        "A vs C t = 3.84 (p = 0.0023). Welch t-test, 조건당 n = 8. 표본이 작아 정확 "
        "순열검정으로도 확인했고 결론 동일(p = 0.0011 / 0.0037), 3쌍 Bonferroni 보정"
        "(α = 0.0167) 후에도 유의. SAC·GP 모두 횡편차를 절반 이하로 감소.",
        "B(GP) vs C(SAC) 는 유의차 없음: t = 0.77, p = 0.46, 평균차 +0.87cm "
        "(95% CI −1.61 ~ +3.36cm). 단 이는 동급의 증명이 아니라 n = 8 에서 차이를 검출할 "
        "검정력이 없다는 의미다. CI 폭이 ±3cm 수준이라 실용적으로 유의미한 차이도 "
        "이 구간에 포함된다.",
        "B/C 우열 판단은 단일 trial 에 좌우되는 불안정한 상태다. C 의 큰 분산(±2.80)은 "
        "trial 1 의 10.21cm 한 점에서 나오며, 이 점을 제외하면 C 는 2.84 ± 1.10cm 로 B 와의 "
        "차이가 유의해진다(p = 0.02). 사후 제외이므로 공식 수치로는 쓰지 않는다.",
        "드리프트율 부호 분석(우하 패널)으로 최적 오프셋 y* ≈ −0.019m 를 정밀 식별 "
        "(A는 음/B는 양 드리프트, 회귀 zero-crossing).",
        "질량 1.1kg 차이는 횡편차에 거의 무영향 → offset_y가 지배적 변수, mass 감도는 약함.",
    ])
    doc.add_heading("5.4 결론", level=2)
    P(doc, "평균값은 SAC 가 가장 낮으나 GP 와의 차이는 유의하지 않아 현 표본에서 우열은 "
      "결론내릴 수 없다. 단일 payload 보정값을 신뢰성 있게 산출하는 데는 데이터 "
      "효율과 안정성이 좋은 GP/BO가 실질적으로 더 적합하다. 본 프로젝트의 핵심 성과는 실제 "
      "4족 로봇에서 RL을 도입·적용하여 무보정 대비 직진 횡편차를 절반 이하로 줄이고, "
      "무보정 → GP → SAC 비교를 통해 보정 효과와 지배 변수(offset_y, y*≈−0.019m)를 정량 "
      "검증한 점이다.")

    doc.add_heading("6. 한계 및 향후 과제", level=1)
    bullets(doc, [
        "각 세션의 첫 trial 은 다른 설정에서 측정됐다. 세션 시작 시 조건의 보정값이 로봇에 전송되지 "
        "않는 결함이 있다 — trial 시작 시 offset 적용이 `cur != init` 가드에 막히고(노드 기동 시 "
        "내부 상태가 init 으로 세팅되므로 항상 참이 아님), 그 결과 첫 trial 은 직전 세션의 설정을 "
        "유지한 채 정지 측정을 받는다. 정지 자세(roll)가 직전 세션 정착값 쪽에 남는 것으로 확인된다"
        "(B +0.26°, C −0.87° vs 각자의 정착값 −0.60°, +0.30°). 영향 방향은 일정하지 않아 C 에서는 "
        "세션 최악(10.21cm), A·B 에서는 세션 최고 기록이었다. 표 5.2 는 이 trial 을 포함한 값이며, "
        "사후 제외 대신 한계로 명시한다. 재측정은 이 결함 수정 후 수행한다.",
        "평가가 조건별 블록 설계(A 전량 → B 전량 → C 전량, 20:59→21:11→21:17)여서 조건 효과와 "
        "시간 효과가 교락되어 있다. 특히 C 세션은 trial 순서에 대한 하강 추세가 유의하고"
        "(r = −0.76, 순열 p = 0.006, 기울기 −0.87cm/trial) 이상치를 제외해도 남는다"
        "(r = −0.75, p = 0.054). A·B 에는 이런 추세가 없다(p = 0.63 / 0.39). C 의 8 trial 이 "
        "독립·동일분포가 아닐 수 있어 평균 3.76cm 는 변화 중인 과정의 평균이다. 후속 평가는 "
        "조건 순서를 무작위·교차(interleaved)로 배치해야 한다.",
        "평가 표본이 조건당 8 trial 로 작아 GP vs SAC 비교의 검정력이 부족하다. 관측된 "
        "차이(0.87cm, pooled sd ≈ 2.25, Cohen d ≈ 0.39)를 80% 검정력으로 검출하려면 조건당 "
        "약 105 trial 이 필요하다(현 8 trial 의 검정력은 약 0.11). 반면 C 의 이상치 1건이 "
        "재현되지 않는다면 d ≈ 1.33 으로 조건당 10 trial 규모로도 검출 가능하다. 따라서 추가 시행의 "
        "1차 목표는 표본 확대보다 그 이상치의 원인 규명이다.",
        "소규모 buffer에서 SAC actor의 절대 보정값 신뢰도 한계 → clean buffer에 GP/top-K 적합 권장.",
        "고정 적재(단일 payload) 대상 → 가변 하중 일반화는 재중심 2차 세션(질량 수준별 학습 + "
        "held-out 평가)로 확장 예정.",
        "3단계 하이브리드(SAC 탐색 → buffer를 BO 씨앗으로 재사용) 방향으로 데이터 효율 개선.",
    ])

    # ── 부록 ──
    doc.add_heading("부록 A. 실험 환경 / 시스템", level=1)
    figure(doc, os.path.join(ROOT, "docs", "images", "07.experiment_overview.png"),
           "그림 A1. 실험 환경 — V60 + 페이로드", width=5.8)
    figure(doc, os.path.join(ROOT, "docs", "images", "01.calibration_architecture.png"),
           "그림 A2. 시스템 아키텍처 (노드·토픽·데이터 흐름)", width=5.8)
    figure(doc, os.path.join(ROOT, "docs", "images", "14.marker_detection.png"),
           "그림 A3. AprilTag 검출 (ZED 카메라 시점)", width=5.8)

    doc.add_heading("부록 B. 코드 구조 (제출 코드)", level=1)
    bullets(doc, [
        "payload_rl/ — ROS2 패키지 (ament_python)",
        "  · sac_calibrator.py: ROS 노드 (센서 스냅샷·마커추적·twist·buffer·학습 통합)",
        "  · stationary_fsm.py: 정지 bandit FSM + 세션 루프",
        "  · mdp.py: 관측(32D)/행동(3D)/보상 정의",
        "  · agent.py: SAC (actor/critic/auto-α, online+offline)",
        "  · train.py: 오프라인 학습 (offline_sac), gp_estimate.py: GP/BO 추정",
        "  · marker_tracker.py / marker_monitor.py / filter_buffer.py / compare_policies.py / analyze_eval.py",
        "results/ — 핵심 결과 (3-way eval stats/log, replay/정제 buffer, offline checkpoint)",
        "tools/plot_eval3way.py — 결과 그래프 재생성 스크립트 (그림 1)",
        "docs/GUIDE.md, docs/experiment_background.md — 파이프라인·환경 상세 문서",
    ])
    P(doc, "실행: ROS2 워크스페이스 src/ 에 payload_rl 배치 → colcon build → "
      "ros2 launch payload_rl sac_stationary.launch.py (상세 README/GUIDE 참조).", size=9,
      italic=True)

    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
