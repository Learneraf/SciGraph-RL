#!/usr/bin/env python3
"""Produce a polished 1080p Light-Theme, Chinese-narrated, subtitled demo video of SciGraph-RL.

Runs inside container `scigraph-rl-train` against the live local app at http://127.0.0.1:8501
(GPU 2 7B policy + GPU 0 7B VLM + PyMuPDF).
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

import edge_tts
import fitz
import imageio_ffmpeg
from playwright.sync_api import Page, sync_playwright

APP_URL = os.environ.get("DEMO_APP_URL", "http://127.0.0.1:8501")
ROOT = Path("/workspace") if Path("/workspace/demo").exists() else Path(__file__).resolve().parents[2]
WORK_DIR = Path("/tmp/scigraph_video_work")
QA_DIR = Path("/tmp/scigraph_video_qa")
OUT_MP4 = ROOT / "demo" / "scigraph_rl_demo.mp4"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
VOICE = "zh-CN-XiaoxiaoNeural"
RATE = "+10%"

SEGMENTS: list[dict[str, Any]] = [
    {
        "id": "seg01_intro",
        "chapter": "",
        "narration": (
            "大家好，这是 SciGraph-RL——一款面向科研论文阅读、精准问答与文献综述的多模态智能体系统。"
            "下面通过真机演示，展示它如何兼顾准确的原文溯源与极低的视觉推理成本。"
        ),
        "subtitles": [
            "SciGraph-RL：面向科研文献阅读与精准问答的多模态智能体",
            "按需调用图检索、表格计算与视觉读图，兼顾准确性与低推理成本",
        ],
    },
    {
        "id": "seg02_upload_graph",
        "chapter": "01 · 论文上传与实时构建知识图谱",
        "narration": (
            "系统支持一键导入示例论文，也可直接上传本地 PDF 或 LaTeX 论文。"
            "无需大模型预处理，几秒内即可将段落、公式、表格、图表与跨论文引用组织成科研知识图谱，"
            "并在左侧实时呈现可交互的拓扑结构。"
        ),
        "subtitles": [
            "支持直接上传本地 PDF / LaTeX 论文，或一键导入示例论文集",
            "自动解析段落、表格、图表与引用关系，秒级构建科研知识图谱",
            "左侧实时呈现交互式图谱，点击任意节点即可查看原文内容",
        ],
    },
    {
        "id": "seg03_table_rag",
        "chapter": "02 · 表格精确计算 & 传统 RAG 对比",
        "narration": (
            "先问一道论文表格的数值差值题，并开启传统全文 RAG 同屏对比。"
            "面对查表任务，系统主动跳过昂贵的视觉模型，通过图检索定位表格，并用 Python 沙箱精确算出 0.024。"
            "而传统全文 RAG 发生心算错误，答成了 0.224。点击引用标签，右侧立刻定位原文表格。"
        ),
        "subtitles": [
            "提出表格数值计算问题，并开启传统全文 RAG 同屏对比",
            "面对查表任务，系统主动跳过昂贵视觉模型，改用图检索与 Python 精确计算",
            "沙箱代码精准算出 0.024，而传统全文 RAG 发生心算错误答为 0.224",
            "点击答案引用，右侧即时定位原文表格，结果清晰可核验",
        ],
    },
    {
        "id": "seg04_vision_vlm",
        "chapter": "03 · 必须看图的视觉题 · 主动调用视觉模型",
        "narration": (
            "模型会不会为了省成本而永远不看图？我们再问一道必须看图才能回答的视觉题：识别柱状图中指定柱子的颜色。"
            "纯文本 RAG 无法读图只能盲猜出错；而我们的智能体定位图表后，果断调用视觉模型查看高清原图，"
            "精准答出橙色，并通过溯源校验保证所有引用均为真实访问。"
        ),
        "subtitles": [
            "再问一道必须看图才能回答的视觉题：识别柱状图中指定柱子的颜色",
            "传统纯文本 RAG 无法读图只能盲猜出错，系统则主动调用视觉模型查看原图",
            "视觉模型精准识别为橙色，且所有引用均通过防篡改溯源校验",
            "点击引用放大原论文高清柱状图，直观验证答案准确无误",
        ],
    },
    {
        "id": "seg05_innovations",
        "chapter": "",
        "narration": (
            "在方法设计上，SciGraph-RL 带来三项核心创新："
            "第一，零大模型成本构建多模态科研异构图，保留完整文档与跨论文结构；"
            "第二，提出门控成本非对称强化学习，让智能体在保证准确与证据完整的前提下，按需选择低成本工具或视觉模型；"
            "第三，引入防篡改轨迹签名与证据核验，确保每条结论都可追溯到论文原文。"
        ),
        "subtitles": [
            "创新一：零大模型构建科研异构图，完整保留正文、表格、图表与跨论文引用",
            "创新二：门控成本非对称强化学习，实现“查表优先、看图按需”的自适应路由",
            "创新三：防篡改轨迹签名与证据核验，杜绝编造引用，让每条答案有据可查",
        ],
    },
    {
        "id": "seg06_main_results",
        "chapter": "",
        "narration": (
            "在主实验对比中，SciGraph-RL 显著超越传统全文检索与零样本代理；"
            "相比监督微调，真实推理延迟降低百分之二十四至三十五，并大幅提升输出合规率；"
            "在探索起点下，相比均匀成本强化学习，视觉调用减少过半且保持相近准确率；"
            "同时在必须看图的视觉题上保持百分之百触发，验证了整套方法的高效与可靠。感谢观看！"
        ),
        "subtitles": [
            "主结果：显著超越传统检索与零样本代理，较监督微调真实延迟降低 24%–35%",
            "探索起点下较均匀成本强化学习再降 55.9% 视觉调用，同时视觉必答题保持 100% 触发",
            "SciGraph-RL · 多模态科研文献智能体 · 感谢观看",
        ],
    },
]

TABLE_QUESTION = (
    "In 'Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning' "
    "(2503.09516), according to table 'The number of retrieved passages study in Search-R1 training. "
    "(LLM: Qwen2.5-7b-base; RL: PPO)', what is the absolute difference in TriviaQA between 'topk=3' and 'topk=1'?"
)

VISION_QUESTION = (
    "Inspect figure 2504.20595::fig:fig1, image 2 (fig1b.pdf). "
    "What color fills the SearchEngine (SE) bars in the figure?"
)


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def get_duration(media_path: Path) -> float:
    proc = subprocess.run([FFMPEG, "-i", str(media_path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not m:
        raise RuntimeError(f"Could not read duration of {media_path}:\n{proc.stderr[-400:]}")
    h, mn, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600 + mn * 60 + s


def build_sample_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((56, 76), "Adaptive Cost-Aware Routing for Multimodal Scientific Agents", fontsize=16, fontname="helv")
    page.insert_text((56, 102), "Uploaded PDF Sample (2025) - Live PyMuPDF Graph Ingestion", fontsize=10, fontname="helv")
    body = (
        "Abstract. Scientific literature synthesis requires reasoning over structured tables, "
        "equations, figures, and cross-paper citations. While vision-language models provide "
        "strong pixel-level comprehension, invoking them indiscriminately increases latency by "
        "an order of magnitude. This uploaded PDF demonstrates live PyMuPDF fallback parsing "
        "into SciHeteroGraph nodes alongside native LaTeX arXiv sources.\n\n"
        "1. Experimental Observations.\n"
        "Across held-out benchmarks (MMLU, GPQA, TriviaQA), structured table execution lowers "
        "arithmetic error rates while preserving verifiable provenance traces."
    )
    page.insert_textbox(fitz.Rect(56, 132, 539, 420), body, fontsize=11, fontname="helv")
    doc.save(str(path))
    doc.close()


async def generate_narrations() -> dict[str, float]:
    durations: dict[str, float] = {}
    for seg in SEGMENTS:
        out_mp3 = WORK_DIR / f"{seg['id']}.mp3"
        comm = edge_tts.Communicate(seg["narration"], VOICE, rate=RATE)
        await comm.save(str(out_mp3))
        dur = get_duration(out_mp3)
        durations[seg["id"]] = dur
        print(f"[TTS] {seg['id']}: {dur:.2f}s ({out_mp3.stat().st_size} bytes)")
    return durations


def intro_html() -> str:
    return """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  width: 1920px; height: 1080px; overflow: hidden;
  font-family: "Noto Sans CJK SC", "Noto Sans SC", system-ui, sans-serif;
  background: radial-gradient(circle at 18% 18%, #e0f2fe 0%, #f8fafc 46%, #eef2ff 100%);
  color: #0f172a; display: flex; align-items: center; justify-content: center;
  padding-bottom: 58px;
}
.grid-bg {
  position: fixed; inset: 0;
  background-image: linear-gradient(rgba(15,23,42,0.035) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(15,23,42,0.035) 1px, transparent 1px);
  background-size: 48px 48px;
}
.card {
  position: relative; z-index: 2; width: 1480px; padding: 80px 96px;
  background: rgba(255,255,255,0.94); border: 1.5px solid #cbd5e1; border-radius: 28px;
  box-shadow: 0 32px 80px rgba(15,23,42,0.09);
  animation: fadeUp 0.7s ease-out both;
}
@keyframes fadeUp { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }
.eyebrow {
  display: inline-flex; align-items: center; gap: 10px; padding: 8px 18px; border-radius: 999px;
  background: #eff6ff; border: 1px solid #bfdbfe; color: #1d4ed8;
  font-size: 20px; font-weight: 700; letter-spacing: 0.06em; margin-bottom: 26px;
}
h1 { font-size: 88px; font-weight: 800; letter-spacing: -0.02em; line-height: 1.08; color: #0f172a; }
h1 span { color: #2563eb; }
.sub { margin-top: 20px; font-size: 36px; font-weight: 700; color: #1e293b; line-height: 1.38; }
.overview {
  margin-top: 38px; padding: 28px 34px; border-radius: 18px;
  background: #f8fafc; border-left: 6px solid #2563eb;
  font-size: 25px; line-height: 1.72; color: #334155; font-weight: 500;
}
.overview strong { color: #0f172a; font-weight: 700; }
.meta {
  margin-top: 42px; padding-top: 24px; border-top: 1px solid #e2e8f0;
  display: flex; justify-content: space-between; font-size: 20px; color: #64748b; font-weight: 600;
}
</style></head>
<body>
<div class="grid-bg"></div>
<div class="card">
  <div class="eyebrow">LIVE SYSTEM DEMO · 真机系统演示</div>
  <h1>SciGraph<span>-RL</span></h1>
  <div class="sub">面向多模态科研文献阅读、问答与综述的智能体系统</div>
  <div class="overview">
    <strong>SciGraph-RL</strong> 能够自动将多篇科研论文的正文、表格、公式、图表与引用关系解析为结构化知识图谱。
    面对复杂科研提问时，系统通过强化学习自主决策，按需选用<strong>图谱检索</strong>、<strong>代码算表</strong>或<strong>视觉读图</strong>——
    在保证答案准确与原文可溯源的前提下，大幅减少昂贵的视觉模型调用开销。
  </div>
  <div class="meta">
    <span>上传论文 · 自动构图 · 自由提问 · 原文溯源</span>
    <span>100% 真机实时推理演示</span>
  </div>
</div>
</body></html>"""


def innovations_html() -> str:
    return """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  width: 1920px; height: 1080px; overflow: hidden;
  font-family: "Noto Sans CJK SC", "Noto Sans SC", system-ui, sans-serif;
  background: radial-gradient(circle at 20% 20%, #eff6ff 0%, #f8fafc 48%, #f5f3ff 100%);
  color: #0f172a; display: flex; align-items: center; justify-content: center;
  padding-bottom: 64px;
}
.grid-bg {
  position: fixed; inset: 0;
  background-image: linear-gradient(rgba(15,23,42,0.032) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(15,23,42,0.032) 1px, transparent 1px);
  background-size: 48px 48px;
}
.wrap {
  position: relative; z-index: 2; width: 1600px; padding: 58px 74px;
  background: rgba(255,255,255,0.95); border: 1.5px solid #cbd5e1; border-radius: 28px;
  box-shadow: 0 32px 80px rgba(15,23,42,0.09);
  animation: fadeUp 0.65s ease-out both;
}
@keyframes fadeUp { from { opacity: 0; transform: translateY(16px); } to { opacity: 1; transform: translateY(0); } }
.eyebrow { font-size: 19px; font-weight: 700; letter-spacing: 0.08em; color: #2563eb; margin-bottom: 12px; }
h1 { font-size: 50px; font-weight: 800; color: #0f172a; margin-bottom: 36px; }
.cols { display: grid; grid-template-columns: repeat(3, 1fr); gap: 26px; }
.icard {
  padding: 34px 32px; border-radius: 20px; background: #f8fafc;
  border: 1.5px solid #e2e8f0; border-top: 7px solid;
  display: flex; flex-direction: column; gap: 16px;
}
.icard.g { border-top-color: #059669; }
.icard.b { border-top-color: #2563eb; }
.icard.v { border-top-color: #7c3aed; }
.tag {
  display: inline-flex; align-items: center; width: fit-content;
  padding: 6px 14px; border-radius: 999px; font-size: 17px; font-weight: 800; letter-spacing: 0.04em;
}
.icard.g .tag { background: #ecfdf5; color: #047857; }
.icard.b .tag { background: #eff6ff; color: #1d4ed8; }
.icard.v .tag { background: #f5f3ff; color: #6d28d9; }
.ititle { font-size: 27px; font-weight: 800; color: #0f172a; line-height: 1.32; }
.ien { font-size: 16px; font-weight: 600; color: #64748b; margin-top: -8px; }
.idesc { font-size: 20px; color: #334155; line-height: 1.66; font-weight: 500; }
.pts {
  margin-top: auto; padding-top: 16px; border-top: 1px dashed #cbd5e1;
  font-size: 18px; color: #475569; line-height: 1.6; font-weight: 600;
}
.foot {
  margin-top: 34px; padding-top: 20px; border-top: 1px solid #e2e8f0;
  display: flex; justify-content: space-between; align-items: center;
  font-size: 19px; font-weight: 600; color: #64748b;
}
</style></head>
<body>
<div class="grid-bg"></div>
<div class="wrap">
  <div class="eyebrow">KEY INNOVATIONS · 核心创新点</div>
  <h1>SciGraph-RL 三大核心创新</h1>
  <div class="cols">
    <div class="icard g">
      <div class="tag">创新 01 · 知识表示</div>
      <div class="ititle">零大模型多模态科学异构图</div>
      <div class="ien">Zero-LLM SciHeteroGraph</div>
      <div class="idesc">直接从论文源码确定性解析正文、公式、表格、图表与跨论文引用，彻底省去昂贵的大模型离线建图开销。</div>
      <div class="pts">• 保留文档内部引用与跨论文关联<br>• 为多跳检索与精确定位提供显式拓扑</div>
    </div>
    <div class="icard b">
      <div class="tag">创新 02 · 策略优化</div>
      <div class="ititle">门控成本非对称多轮强化学习</div>
      <div class="ien">Gated Cost-Asymmetric GRPO</div>
      <div class="idesc">仅在答案准确与证据召回同时达标后才解锁效率奖励，引导智能体学会“查表优先、看图按需”的自适应路由。</div>
      <div class="pts">• 避免盲目省算力导致的零工具乱猜<br>• 大幅压缩视觉调用且视觉必答题不塌缩</div>
    </div>
    <div class="icard v">
      <div class="tag">创新 03 · 可信溯源</div>
      <div class="ititle">防作弊轨迹签名与证据核验</div>
      <div class="ien">Authenticated Provenance & Verification</div>
      <div class="idesc">由执行环境对真实访问节点签名背书，结合引用与数值一致性校验，从机制上拦截编造引用与未访问猜测。</div>
      <div class="pts">• 未真实访问的引用自动拦截扣分<br>• 每条结论均可一键回溯论文原文证据</div>
    </div>
  </div>
  <div class="foot">
    <span>SciGraph-RL · 结构化知识图谱 × 成本敏感决策 × 可信溯源机制</span>
    <span>Method Innovations</span>
  </div>
</div>
</body></html>"""


def main_results_html() -> str:
    return """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  width: 1920px; height: 1080px; overflow: hidden;
  font-family: "Noto Sans CJK SC", "Noto Sans SC", system-ui, sans-serif;
  background: radial-gradient(circle at 82% 16%, #ecfdf5 0%, #f8fafc 48%, #eff6ff 100%);
  color: #0f172a; display: flex; align-items: center; justify-content: center;
  padding-bottom: 66px;
}
.grid-bg {
  position: fixed; inset: 0;
  background-image: linear-gradient(rgba(15,23,42,0.032) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(15,23,42,0.032) 1px, transparent 1px);
  background-size: 48px 48px;
}
.wrap {
  position: relative; z-index: 2; width: 1620px; padding: 48px 68px;
  background: rgba(255,255,255,0.96); border: 1.5px solid #cbd5e1; border-radius: 28px;
  box-shadow: 0 32px 80px rgba(15,23,42,0.09);
  animation: fadeUp 0.65s ease-out both;
}
@keyframes fadeUp { from { opacity: 0; transform: translateY(16px); } to { opacity: 1; transform: translateY(0); } }
.eyebrow { font-size: 18px; font-weight: 700; letter-spacing: 0.08em; color: #059669; margin-bottom: 10px; }
h1 { font-size: 44px; font-weight: 800; color: #0f172a; margin-bottom: 24px; }
table {
  width: 100%; border-collapse: separate; border-spacing: 0;
  border: 1.5px solid #cbd5e1; border-radius: 16px; overflow: hidden;
  font-size: 20px; margin-bottom: 26px;
}
thead th {
  background: #f1f5f9; color: #334155; font-weight: 800; text-align: center;
  padding: 15px 18px; border-bottom: 1.5px solid #cbd5e1;
}
thead th:first-child { text-align: left; padding-left: 26px; }
tbody td {
  padding: 14px 18px; text-align: center; color: #334155; font-weight: 600;
  border-bottom: 1px solid #e2e8f0; background: #ffffff;
}
tbody td:first-child { text-align: left; padding-left: 26px; color: #0f172a; font-weight: 700; }
tbody tr:last-child td { border-bottom: none; }
tbody tr.ours td {
  background: #eff6ff; color: #1e3a8a; font-weight: 800;
}
tbody tr.ours td:first-child { color: #1d4ed8; }
.pill-up {
  display: inline-block; margin-left: 6px; padding: 2px 9px; border-radius: 999px;
  background: #dcfce7; color: #166534; font-size: 15px; font-weight: 800;
}
.highlights { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; }
.hcard {
  padding: 20px 24px; border-radius: 16px; background: #f8fafc;
  border: 1.5px solid #e2e8f0; border-left: 7px solid;
}
.hcard.b { border-left-color: #2563eb; }
.hcard.r { border-left-color: #dc2626; }
.hcard.v { border-left-color: #7c3aed; }
.hnum { font-size: 28px; font-weight: 800; margin-bottom: 6px; white-space: nowrap; }
.hcard.b .hnum { color: #1d4ed8; }
.hcard.r .hnum { color: #b91c1c; }
.hcard.v .hnum { color: #6d28d9; }
.hdesc { font-size: 17px; color: #475569; line-height: 1.48; font-weight: 600; }
.foot {
  margin-top: 24px; padding-top: 18px; border-top: 1px solid #e2e8f0;
  display: flex; justify-content: space-between; align-items: center;
  font-size: 19px; font-weight: 700; color: #334155;
}
.thanks { color: #2563eb; font-size: 24px; }
</style></head>
<body>
<div class="grid-bg"></div>
<div class="wrap">
  <div class="eyebrow">MAIN EXPERIMENTAL RESULTS · 主要实验结果</div>
  <h1>多模态科研问答主实验对比（统一 7B 底座 · 真实延迟与调用实测）</h1>
  <table>
    <thead>
      <tr>
        <th>方法（7B 底座模型）</th>
        <th>问答准确率</th>
        <th>证据定位 F1</th>
        <th>平均延迟 / 题</th>
        <th>平均视觉调用 / 题</th>
        <th>格式合规率</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>传统全文检索（Flat RAG）</td>
        <td>23.2%</td>
        <td>0.498</td>
        <td>1.15 s</td>
        <td>0.00</td>
        <td>100.0%</td>
      </tr>
      <tr>
        <td>零样本多工具代理（Zero-Shot ReAct）</td>
        <td>26.1%</td>
        <td>0.029</td>
        <td>8.28 s</td>
        <td>0.36</td>
        <td>21.7%</td>
      </tr>
      <tr>
        <td>监督微调基线（SFT）</td>
        <td>66.7%</td>
        <td>0.918</td>
        <td>6.56 s</td>
        <td>0.57</td>
        <td>73.9%</td>
      </tr>
      <tr>
        <td>均匀成本强化学习（Uniform RL · 探索起点）</td>
        <td>63.8%</td>
        <td>0.920</td>
        <td>4.72 s</td>
        <td>0.25</td>
        <td>92.8%</td>
      </tr>
      <tr class="ours">
        <td>SciGraph-RL（Ours · 干净起点）</td>
        <td>65.2%</td>
        <td>0.908</td>
        <td>4.97 s <span class="pill-up">−24.2%</span></td>
        <td>0.23 <span class="pill-up">−59.0%</span></td>
        <td>94.2%</td>
      </tr>
      <tr class="ours">
        <td>SciGraph-RL（Ours · 探索起点均值）</td>
        <td>63.0%</td>
        <td>0.891</td>
        <td>4.20 s <span class="pill-up">−35.1%</span></td>
        <td>0.11 <span class="pill-up">−55.9% vs RL</span></td>
        <td>92.8%</td>
      </tr>
    </tbody>
  </table>
  <div class="highlights">
    <div class="hcard b">
      <div class="hnum">延迟 −24%~−35% · Token −25%~−31%</div>
      <div class="hdesc">较监督微调显著提速降本；探索起点下较均匀成本强化学习视觉调用再降 55.9%、成本降 36.5%</div>
    </div>
    <div class="hcard r">
      <div class="hnum">100% 视觉必答 · 0% 冗余调用</div>
      <div class="hdesc">必须看图的视觉题 100% 主动调用视觉模型，查表可解题目保持 0% 冗余视觉开销</div>
    </div>
    <div class="hcard v">
      <div class="hnum">图结构边 +7.25% · +0.217 F1</div>
      <div class="hdesc">移除论文内部与跨论文结构引用边后，准确率与证据定位质量均大幅下滑</div>
    </div>
  </div>
  <div class="foot">
    <span>SciGraph-RL · 多模态科研文献问答与综述智能体</span>
    <span class="thanks">感谢观看 · Thank You</span>
  </div>
</div>
</body></html>"""


CURSOR_JS = """
() => {
  if (!document.getElementById('demo-cursor')) {
    const c = document.createElement('div');
    c.id = 'demo-cursor';
    c.style.cssText = [
      'position:fixed', 'z-index:999999', 'width:24px', 'height:24px',
      'border-radius:50%', 'background:rgba(37,99,235,0.24)',
      'border:2.5px solid #2563eb', 'box-shadow:0 2px 12px rgba(37,99,235,0.40)',
      'pointer-events:none', 'transform:translate(-50%,-50%)',
      'transition:left 0.45s cubic-bezier(.22,1,.36,1), top 0.45s cubic-bezier(.22,1,.36,1), transform 0.14s ease',
      'left:960px', 'top:540px'
    ].join(';');
    document.body.appendChild(c);
  }
}
"""


def move_cursor_to(page: Page, selector: str, click: bool = False, wait_after: float = 0.5, nth: int = 0) -> None:
    loc = page.locator(selector).nth(nth)
    loc.scroll_into_view_if_needed()
    box = loc.bounding_box()
    if box:
        cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.evaluate(
            """([x, y]) => {
              const c = document.getElementById('demo-cursor');
              if (c) { c.style.left = x + 'px'; c.style.top = y + 'px'; }
            }""",
            [cx, cy],
        )
        time.sleep(0.48)
    if click:
        page.evaluate("""() => {
          const c = document.getElementById('demo-cursor');
          if (c) {
            c.style.transform = 'translate(-50%,-50%) scale(0.72)';
            c.style.background = 'rgba(220,38,38,0.38)';
            c.style.borderColor = '#dc2626';
          }
        }""")
        time.sleep(0.15)
        loc.click()
        page.evaluate("""() => {
          const c = document.getElementById('demo-cursor');
          if (c) {
            c.style.transform = 'translate(-50%,-50%) scale(1)';
            c.style.background = 'rgba(37,99,235,0.24)';
            c.style.borderColor = '#2563eb';
          }
        }""")
    time.sleep(wait_after)


def render_overlay_pngs(playwright: Any) -> dict[str, list[Path]]:
    """Render transparent 1920x1080 RGBA PNG overlays (chapter badge + bottom subtitle) via Chromium.

    Compositing these in FFmpeg guarantees 100% CSP immunity, crisp Noto CJK typography,
    and exact audio-synced subtitle timing unaffected by video speed-ramping!
    """
    browser = playwright.chromium.launch()
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    overlays: dict[str, list[Path]] = {}
    for seg in SEGMENTS:
        sid = seg["id"]
        ch = seg["chapter"]
        pngs: list[Path] = []
        for idx, sub in enumerate(seg["subtitles"]):
            ch_html = (
                f'<div class="ch">{ch}</div>' if ch else ""
            )
            html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><style>
* {{ box-sizing:border-box; margin:0; padding:0; }}
html, body {{ width:1920px; height:1080px; background:transparent; overflow:hidden;
  font-family:"Noto Sans CJK SC","Noto Sans SC",system-ui,sans-serif; }}
.ch {{
  position:fixed; top:14px; left:50%; transform:translateX(-50%);
  padding:7px 22px; border-radius:999px;
  background:rgba(15,23,42,0.90); color:#f8fafc;
  font-size:17px; font-weight:700; letter-spacing:0.03em;
  box-shadow:0 6px 20px rgba(15,23,42,0.22);
}}
.sub {{
  position:fixed; bottom:20px; left:50%; transform:translateX(-50%);
  max-width:1540px; padding:12px 28px; border-radius:14px;
  background:rgba(15,23,42,0.90); color:#ffffff;
  font-size:23px; font-weight:600; line-height:1.35; text-align:center;
  box-shadow:0 10px 28px rgba(15,23,42,0.28); white-space:nowrap;
}}
</style></head><body>{ch_html}<div class="sub">{sub}</div></body></html>"""
            page.set_content(html, wait_until="load")
            out_png = WORK_DIR / f"overlay_{sid}_{idx}.png"
            page.screenshot(path=str(out_png), omit_background=True)
            pngs.append(out_png)
        overlays[sid] = pngs
    browser.close()
    print(f"[OVERLAY] Rendered transparent subtitle/chapter PNGs for {len(SEGMENTS)} segments")
    return overlays


def record_static_card(playwright: Any, html_str: str, seg: dict[str, Any], target_dur: float) -> Path:
    browser = playwright.chromium.launch()
    context = browser.new_context(
        viewport={"width": 1920, "height": 1080},
        record_video_dir=str(WORK_DIR),
        record_video_size={"width": 1920, "height": 1080},
    )
    page = context.new_page()
    page.set_content(html_str, wait_until="networkidle")
    time.sleep(max(3.5, target_dur + 0.6))
    vid_path = Path(page.video.path())
    context.close()
    browser.close()
    dest = WORK_DIR / f"{seg['id']}_raw.webm"
    shutil.move(str(vid_path), str(dest))
    return dest


def record_live_scenes(playwright: Any, sample_pdf: Path) -> dict[str, Path]:
    results: dict[str, Path] = {}
    browser = playwright.chromium.launch()

    # --- Scene 2: Load ReasonIR & Search-R1 + Upload real PDF + Inspect Graph ---
    ctx2 = browser.new_context(
        viewport={"width": 1920, "height": 1080},
        record_video_dir=str(WORK_DIR),
        record_video_size={"width": 1920, "height": 1080},
    )
    page = ctx2.new_page()
    page.add_init_script("localStorage.setItem('scigraphTheme', 'light');")
    page.goto(APP_URL, wait_until="networkidle")
    page.wait_for_selector("#presets input", timeout=15000)
    page.evaluate(CURSOR_JS)
    time.sleep(1.5)

    # Hover status pills briefly to draw attention to live Policy 7B + VLM 7B Online
    move_cursor_to(page, "#policyStatus", click=False, wait_after=0.6)
    move_cursor_to(page, "#vlmStatus", click=False, wait_after=0.7)

    # Select ReasonIR + Search-R1 cleanly
    page.evaluate("""() => {
      for (const inp of document.querySelectorAll('#presets input')) {
        inp.checked = (inp.value === '2504.20595' || inp.value === '2503.09516');
      }
    }""")
    move_cursor_to(page, "#load", click=True, wait_after=0.6)
    page.wait_for_function("() => document.querySelectorAll('#papers .paper-item').length >= 2", timeout=30000)
    time.sleep(1.8)

    # Upload real local PDF paper
    move_cursor_to(page, "#dropzone", click=False, wait_after=0.7)
    page.set_input_files("#files", str(sample_pdf))
    page.wait_for_function("() => document.querySelectorAll('#papers .paper-item').length >= 3", timeout=30000)
    time.sleep(2.2)

    # Fit interactive SVG graph & click a node to show live Right Inspector
    move_cursor_to(page, "#fitGraph", click=True, wait_after=1.0)
    if page.locator("#graph .graph-node").count() > 0:
        move_cursor_to(page, "#graph .graph-node", click=True, wait_after=2.6)
    else:
        time.sleep(2.2)

    session_id = page.evaluate("() => sessionStorage.getItem('scigraphSession')")
    vid2 = Path(page.video.path())
    ctx2.close()
    dest2 = WORK_DIR / "seg02_upload_graph_raw.webm"
    shutil.move(str(vid2), str(dest2))
    results["seg02_upload_graph"] = dest2
    print(f"[REC] seg02_upload_graph recorded (session={session_id})")

    # --- Scene 3: Table Python Sandbox + Full-Text RAG Comparison ---
    ctx3 = browser.new_context(
        viewport={"width": 1920, "height": 1080},
        record_video_dir=str(WORK_DIR),
        record_video_size={"width": 1920, "height": 1080},
    )
    page = ctx3.new_page()
    page.add_init_script(f"localStorage.setItem('scigraphTheme', 'light'); sessionStorage.setItem('scigraphSession', {json.dumps(session_id)});")
    page.goto(APP_URL, wait_until="networkidle")
    page.wait_for_function("() => document.querySelectorAll('#papers .paper-item').length >= 2", timeout=20000)
    page.evaluate(CURSOR_JS)
    time.sleep(1.2)

    # Check Compare RAG
    move_cursor_to(page, "#compare", click=True, wait_after=0.7)
    # Smoothly type the question so viewers watch live interaction
    move_cursor_to(page, "#question", click=True, wait_after=0.3)
    page.locator("#question").press_sequentially(TABLE_QUESTION, delay=14)
    time.sleep(1.0)

    move_cursor_to(page, "#submit", click=True, wait_after=0.5)
    page.wait_for_selector("#answers .answer-card.ours", timeout=120000)
    page.wait_for_selector("#answers .answer-card.rag", timeout=60000)
    time.sleep(1.6)

    # Smoothly scroll down so Python code, Ours (0.024) + HMAC, and RAG (0.224) are ALL framed cleanly
    page.evaluate("() => { const a = document.getElementById('answers'); if (a) a.scrollIntoView({behavior: 'smooth', block: 'end'}); }")
    time.sleep(2.4)

    # Click citation pill to inspect real Search-R1 HTML table in Right Column!
    if page.locator("#answers .answer-card.ours button.citation").count() > 0:
        move_cursor_to(page, "#answers .answer-card.ours button.citation", click=True, wait_after=3.4)
    else:
        time.sleep(3.0)

    vid3 = Path(page.video.path())
    ctx3.close()
    dest3 = WORK_DIR / "seg03_table_rag_raw.webm"
    shutil.move(str(vid3), str(dest3))
    results["seg03_table_rag"] = dest3
    print("[REC] seg03_table_rag recorded")

    # --- Scene 4: Vision-Mandatory -> Live 7B VLM + Rendered fig1b Zoom + HMAC ---
    ctx4 = browser.new_context(
        viewport={"width": 1920, "height": 1080},
        record_video_dir=str(WORK_DIR),
        record_video_size={"width": 1920, "height": 1080},
    )
    page = ctx4.new_page()
    page.add_init_script(f"localStorage.setItem('scigraphTheme', 'light'); sessionStorage.setItem('scigraphSession', {json.dumps(session_id)});")
    page.goto(APP_URL, wait_until="networkidle")
    page.wait_for_function("() => document.querySelectorAll('#papers .paper-item').length >= 2", timeout=20000)
    page.evaluate(CURSOR_JS)
    time.sleep(1.2)

    move_cursor_to(page, "#compare", click=True, wait_after=0.6)
    move_cursor_to(page, "#question", click=True, wait_after=0.3)
    page.locator("#question").press_sequentially(VISION_QUESTION, delay=18)
    time.sleep(0.9)

    move_cursor_to(page, "#submit", click=True, wait_after=0.5)
    page.wait_for_selector("#answers .answer-card.ours", timeout=120000)
    page.wait_for_selector("#answers .answer-card.rag", timeout=60000)
    page.evaluate("() => { const a = document.getElementById('answers'); if (a) a.scrollIntoView({behavior: 'smooth', block: 'end'}); }")
    time.sleep(2.4)

    # Click citation pill to open real fig1 & fig1b rendered figures in Right Inspector
    if page.locator("#answers .answer-card.ours button.citation").count() > 0:
        move_cursor_to(page, "#answers .answer-card.ours button.citation", click=True, wait_after=1.8)
    try:
        page.wait_for_function(
            "() => { const imgs = [...document.querySelectorAll('#evidence img')]; return imgs.length >= 2 && imgs[1].complete && imgs[1].naturalWidth > 0; }",
            timeout=20000,
        )
        # Scroll Right Inspector to show fig1b bar chart, then open Lightbox on fig1b (nth=1)!
        move_cursor_to(page, "#evidence img", click=True, wait_after=3.4, nth=1)
        move_cursor_to(page, "#closeLightbox", click=True, wait_after=2.0)
    except Exception as exc:
        print("[WARN] fig1b lightbox fallback:", exc)
        time.sleep(2.5)

    vid4 = Path(page.video.path())
    ctx4.close()
    dest4 = WORK_DIR / "seg04_vision_vlm_raw.webm"
    shutil.move(str(vid4), str(dest4))
    results["seg04_vision_vlm"] = dest4
    print("[REC] seg04_vision_vlm recorded")

    browser.close()
    return results


def conform_and_overlay(raw_vid: Path, audio_mp3: Path, overlay_pngs: list[Path], out_mp4: Path) -> float:
    """Conform segment video smoothly to audio duration and composite timed RGBA subtitle/chapter overlays."""
    v_dur = get_duration(raw_vid)
    a_dur = get_duration(audio_mp3)
    target_dur = a_dur + 0.65

    # Compute smooth time scaling: allow subtle speed-up (up to 1.85x) or gentle slow-down (down to 0.78x)
    # so live actions fill the whole narration cleanly with minimal end freeze!
    ratio = target_dur / max(v_dur, 0.1)
    if ratio < 0.54:
        ratio = 0.54
    elif ratio > 1.28:
        ratio = 1.28

    effective_v = v_dur * ratio
    vf_base = f"setpts={ratio:.5f}*PTS,fps=30,scale=1920:1080:flags=lanczos"
    if effective_v < target_dur:
        pad = target_dur - effective_v
        vf_base += f",tpad=stop_mode=clone:stop_duration={pad:.3f}"
        final_dur = target_dur
    else:
        final_dur = effective_v

    # Build FFmpeg filter_complex with timed transparent PNG overlays for each subtitle beat
    inputs = ["-i", str(raw_vid), "-i", str(audio_mp3)]
    for png in overlay_pngs:
        inputs += ["-loop", "1", "-i", str(png)]

    n_sub = len(overlay_pngs)
    sub_span = (final_dur - 0.30) / max(n_sub, 1)
    chains = [f"[0:v]{vf_base},format=rgba[v0]"]
    cur = "[v0]"
    for idx in range(n_sub):
        t0 = 0.15 + idx * sub_span
        t1 = final_dur - 0.10 if idx == n_sub - 1 else (0.15 + (idx + 1) * sub_span)
        inp_idx = 2 + idx
        nxt = f"[vo{idx+1}]"
        chains.append(f"{cur}[{inp_idx}:v]overlay=0:0:enable='between(t,{t0:.3f},{t1:.3f})'{nxt}")
        cur = nxt
    chains.append(f"{cur}format=yuv420p[vout]")

    af = f"adelay=180|180,apad=whole_dur={final_dur:.3f},loudnorm=I=-16:TP=-1.5:LRA=11"
    cmd = [
        FFMPEG, "-y",
        *inputs,
        "-filter_complex", ";".join(chains),
        "-map", "[vout]", "-map", "1:a",
        "-af", af,
        "-t", f"{final_dur:.3f}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        str(out_mp4),
    ]
    run_cmd(cmd)
    actual = get_duration(out_mp4)
    print(f"[EDIT] {out_mp4.name}: raw={v_dur:.2f}s, audio={a_dur:.2f}s, ratio={ratio:.2f} -> conformed={actual:.2f}s")
    return actual


def stitch_with_crossfades(seg_files: list[tuple[Path, float]], final_mp4: Path) -> None:
    fade = 0.40
    inputs: list[str] = []
    for p, _ in seg_files:
        inputs += ["-i", str(p)]

    v_filters: list[str] = []
    a_filters: list[str] = []
    cur_v, cur_a = "[0:v]", "[0:a]"
    cum_dur = seg_files[0][1]
    for i in range(1, len(seg_files)):
        offset = max(0.1, cum_dur - fade)
        next_v, next_a = f"[v{i}]", f"[a{i}]"
        v_filters.append(f"{cur_v}[{i}:v]xfade=transition=fade:duration={fade:.2f}:offset={offset:.3f}{next_v}")
        a_filters.append(f"{cur_a}[{i}:a]acrossfade=d={fade:.2f}:c1=tri:c2=tri{next_a}")
        cur_v, cur_a = next_v, next_a
        cum_dur = offset + seg_files[i][1]

    cmd = [
        FFMPEG, "-y",
        *inputs,
        "-filter_complex", ";".join(v_filters + a_filters),
        "-map", cur_v, "-map", cur_a,
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
        "-r", "30", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        str(final_mp4),
    ]
    run_cmd(cmd)
    print(f"[FINAL] {final_mp4} ({final_mp4.stat().st_size / 1e6:.2f} MB, duration={get_duration(final_mp4):.2f}s)")


def extract_qa_frames(final_mp4: Path, seg_durs: list[float]) -> None:
    if QA_DIR.exists():
        shutil.rmtree(QA_DIR)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    total = get_duration(final_mp4)
    starts = [0.0]
    for d in seg_durs[:-1]:
        starts.append(starts[-1] + d - 0.40)
    stamps = [
        ("01_intro", starts[0] + 2.5),
        ("02_upload_graph", starts[1] + seg_durs[1] * 0.78),
        ("03_table_rag", starts[2] + seg_durs[2] * 0.85),
        ("04_vision_result", starts[3] + seg_durs[3] * 0.62),
        ("05_innovations", starts[4] + seg_durs[4] * 0.50),
        ("06_main_results", min(total - 2.0, starts[5] + seg_durs[5] * 0.50)),
    ]
    for name, ts in stamps:
        ts = min(max(0.2, ts), total - 0.3)
        out_png = QA_DIR / f"{name}.png"
        run_cmd([FFMPEG, "-y", "-ss", f"{ts:.2f}", "-i", str(final_mp4), "-frames:v", "1", "-q:v", "2", str(out_png)])
    print(f"[QA] Extracted {len(stamps)} keyframes to {QA_DIR}")


def main() -> None:
    import sys
    reuse_prefix = "--reuse-prefix" in sys.argv
    prefix_ids = {"seg01_intro", "seg02_upload_graph", "seg03_table_rag", "seg04_vision_vlm"}

    if not reuse_prefix:
        if WORK_DIR.exists():
            shutil.rmtree(WORK_DIR)
        WORK_DIR.mkdir(parents=True, exist_ok=True)
    else:
        WORK_DIR.mkdir(parents=True, exist_ok=True)

    sample_pdf = WORK_DIR / "SciGraph_Sample_Upload.pdf"
    if not sample_pdf.exists():
        build_sample_pdf(sample_pdf)

    # Generate TTS for needed segments
    async def gen_needed() -> dict[str, float]:
        durs: dict[str, float] = {}
        for seg in SEGMENTS:
            sid = seg["id"]
            mp3 = WORK_DIR / f"{sid}.mp3"
            if reuse_prefix and sid in prefix_ids and (WORK_DIR / f"{sid}_conformed.mp4").exists() and mp3.exists():
                durs[sid] = get_duration(mp3)
                print(f"[REUSE] {sid}: conformed={get_duration(WORK_DIR / f'{sid}_conformed.mp4'):.2f}s")
                continue
            comm = edge_tts.Communicate(seg["narration"], VOICE, rate=RATE)
            await comm.save(str(mp3))
            durs[sid] = get_duration(mp3)
            print(f"[TTS] {sid}: {durs[sid]:.2f}s ({mp3.stat().st_size} bytes)")
        return durs

    durations = asyncio.run(gen_needed())

    with sync_playwright() as p:
        overlays = render_overlay_pngs(p)
        raw_map: dict[str, Path] = {}
        if not (reuse_prefix and all((WORK_DIR / f"{sid}_conformed.mp4").exists() for sid in prefix_ids)):
            raw_map["seg01_intro"] = record_static_card(p, intro_html(), SEGMENTS[0], durations["seg01_intro"])
            raw_map.update(record_live_scenes(p, sample_pdf))
        raw_map["seg05_innovations"] = record_static_card(p, innovations_html(), SEGMENTS[4], durations["seg05_innovations"])
        raw_map["seg06_main_results"] = record_static_card(p, main_results_html(), SEGMENTS[5], durations["seg06_main_results"])

    conformed: list[tuple[Path, float]] = []
    for seg in SEGMENTS:
        sid = seg["id"]
        out_seg = WORK_DIR / f"{sid}_conformed.mp4"
        if reuse_prefix and sid in prefix_ids and out_seg.exists():
            conformed.append((out_seg, get_duration(out_seg)))
            continue
        dur = conform_and_overlay(raw_map[sid], WORK_DIR / f"{sid}.mp3", overlays[sid], out_seg)
        conformed.append((out_seg, dur))

    stitch_with_crossfades(conformed, OUT_MP4)
    extract_qa_frames(OUT_MP4, [d for _, d in conformed])


if __name__ == "__main__":
    main()
