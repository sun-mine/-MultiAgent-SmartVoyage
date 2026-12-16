"""旅行资料的父子分块、混合检索与引用生成。"""
import json
import logging
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import ollama
from rank_bm25 import BM25Okapi

from main_prompts import SmartVoyagePrompts

GUIDES = Path(__file__).with_name("guides.md")
EMBED_MODEL = os.getenv("SMARTVOYAGE_EMBED_MODEL", "bge-m3")
NO_MATCH = "暂无匹配的旅行资料，请补充城市或景点名称。"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Guide:
    city: str
    title: str
    passages: tuple[str, ...]
    url: str = ""

    @property
    def source(self):
        return f"{self.city}·{self.title}"

    @property
    def text(self):
        return self.source + "\n" + "\n".join(self.passages)


def split_guides(markdown):
    guides = []
    for section in re.split(r"(?m)^# ", markdown):
        if not section.strip():
            continue
        city, *sections = re.split(r"(?m)^## ", section)
        for block in sections:
            title, *lines = [line.strip() for line in block.splitlines() if line.strip()]
            if not lines:
                raise ValueError(f"{title} 缺少游览建议")
            guides.append(Guide(city.strip(), title, tuple(lines)))
    if not guides:
        raise ValueError("未找到旅行资料")
    return guides


def tokens(text):
    # 中文连续双字词保留景点名中的局部匹配，英文和数字按词切分。
    terms = []
    for word in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", text.lower()):
        if word.isascii() or len(word) == 1:
            terms.append(word)
        else:
            terms.extend(word[i:i + 2] for i in range(len(word) - 1))
    return terms


def embed(texts):
    vectors = []
    for start in range(0, len(texts), 32):
        vectors.extend(ollama.embed(model=EMBED_MODEL, input=texts[start:start+32]).embeddings)
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if len(matrix) != len(texts) or not np.all(norms > 0):
        raise ValueError("无效的旅行资料向量")
    return matrix / norms


class GuideIndex:
    def __init__(self, guides, encoder=embed):
        self.guides = guides
        self.encoder = encoder
        self.parents = []
        children = []
        for parent, guide in enumerate(guides):
            for passage in guide.passages:
                children.append(f"{guide.source} {passage}")
                self.parents.append(parent)
        self.bm25 = BM25Okapi([tokens(child) for child in children])
        self.vectors = encoder(children)

    def search(self, query, top_k=2):
        if not query.strip() or top_k <= 0:
            return []
        cities = {g.city for g in self.guides if g.city in query}
        lexical = self.bm25.get_scores(tokens(query))
        semantic = self.vectors @ self.encoder([query])[0]
        # 每路取前 10 个子块，按 RRF 融合。同一父块只保留最高分，避免长文占优。
        scores = defaultdict(float)
        for similarities, floor in ((lexical, 0), (semantic, 0.45)):
            rank = 0
            for child in np.argsort(-similarities, kind="stable"):
                if similarities[child] <= floor:
                    break
                parent = self.parents[child]
                if cities and self.guides[parent].city not in cities:
                    continue
                rank += 1
                scores[child] += 1 / (60 + rank)
                if rank == 10:
                    break
        results = []
        for child in sorted(scores, key=scores.get, reverse=True):
            guide = self.guides[self.parents[child]]
            if guide not in results:
                results.append(guide)
            if len(results) == top_k:
                break
        return results


def compact_vectors(texts):
    """小内存部署使用带同义词扩展的字词哈希向量。"""
    from zlib import crc32

    matrix = np.zeros((len(texts), 2048), dtype=np.float32)
    aliases = ("亲子 遛娃 孩子 小朋友 儿童", "长辈 老人 老年", "拍照 摄影 拍摄",
               "夜游 夜景 灯光", "登山 爬山 登高", "散步 漫步 慢走")
    for row, text in enumerate(texts):
        for group in aliases:
            if any(word in text for word in group.split()):
                text += " " + group
        for word in tokens(text):
            matrix[row, crc32(word.encode()) % matrix.shape[1]] += 1
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1)


@lru_cache(maxsize=1)
def catalog(markdown, places):
    records = {(g.city, g.title): g for g in split_guides(markdown)}
    for item in json.loads(places):
        key = item["city"], item["name"]
        original = records.get(key)
        passages = original.passages if original else ()
        records[key] = Guide(*key, passages + tuple(item["facts"]), item["url"])
    return tuple(records.values())


def all_guides():
    extra = GUIDES.with_name("places.json")
    places = extra.read_text(encoding="utf-8") if extra.exists() else "[]"
    return catalog(GUIDES.read_text(encoding="utf-8"), places)


@lru_cache(maxsize=1)
def build_index(guides):
    encoder = compact_vectors if os.getenv("SMARTVOYAGE_COMPACT") == "1" else embed
    return GuideIndex(guides, encoder)


def retrieve(query):
    guides = all_guides()
    matches = build_index(guides).search(query)
    cities = {g.city for g in guides if g.city in query}
    named = [g for g in guides if g.title in query and (not cities or g.city in cities)]
    return list(dict.fromkeys(named + matches))[:max(2, min(3, len(named)))]


def generate(query, guides, llm):
    if not guides:
        return NO_MATCH
    context = "\n\n".join(guide.text for guide in guides)
    chain = SmartVoyagePrompts.attraction_prompt() | llm
    return chain.invoke({"query": query, "context": context}).text.strip()


def recommend(query, llm, selected=None):
    try:
        guides = selected or retrieve(query)
        answer = generate(query, guides, llm)
    except Exception:
        logger.exception("旅行资料检索或生成失败")
        return "旅行资料服务暂不可用，请检查嵌入模型和对话模型。"
    if not guides or NO_MATCH in answer:
        return NO_MATCH
    sources = "、".join(f"[{g.source}]({g.url})" if g.url else g.source for g in guides)
    return f"{answer}\n\n检索资料：{sources}"


def plan(query, guides, llm):
    """生成可执行的游览顺序，返回 (文字回答, 站点列表)。"""
    if not guides:
        return NO_MATCH, []
    context = "\n\n".join(guide.text for guide in guides)
    summary = ""
    stops = []
    try:
        raw = (SmartVoyagePrompts.itinerary_prompt() | llm).invoke(
            {"query": query, "context": context}).text
        matched = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(matched.group() if matched else raw)
        summary = str(data.get("summary", "")).strip()
        for stop in (data.get("stops") or [])[:5]:
            name = re.sub(r"^[^·]{1,8}·", "", str(stop.get("name", "")).strip()).strip()
            if name:
                stops.append({"time": str(stop.get("time", "")).strip(), "name": name,
                              "stay": str(stop.get("stay", "")).strip(),
                              "tip": str(stop.get("tip", "")).strip()})
    except Exception:
        logger.exception("路线规划结果解析失败")
    if not summary:
        summary = generate(query, guides, llm)
        stops = []
    sources = "、".join(f"[{g.source}]({g.url})" if g.url else g.source for g in guides)
    return f"{summary}\n\n检索资料：{sources}", stops
