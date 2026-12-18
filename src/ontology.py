"""Chinese medical terminology ontology, clinical aliases, and synonym expansion."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# Canonical term -> (entity_type, tuple of clinical aliases / abbreviations / colloquialisms)
BUILTIN_ONTOLOGY: dict[str, tuple[str, tuple[str, ...]]] = {
    # Diseases (dis)
    "急性心肌梗死": ("dis", ("心梗", "急性心梗", "AMI", "STEMI", "NSTEMI", "心肌梗死", "心肌梗塞")),
    "冠状动脉粥样硬化性心脏病": ("dis", ("冠心病", "CHD", "缺血性心脏病")),
    "原发性高血压": ("dis", ("高血压", "高血压病", "血压升高")),
    "2型糖尿病": ("dis", ("糖尿病", "II型糖尿病", "T2DM", "DM", "消渴")),
    "慢性阻塞性肺疾病": ("dis", ("慢阻肺", "COPD", "阻塞性肺气肿")),
    "支气管哮喘": ("dis", ("哮喘", "喘息性支气管炎")),
    "社区获得性肺炎": ("dis", ("肺炎", "CAP", "肺部感染")),
    "缺血性脑卒中": ("dis", ("脑梗", "脑梗死", "脑梗塞", "缺血性中风")),
    "脑出血": ("dis", ("脑溢血", "出血性脑卒中", "ICH")),
    "慢性胰腺炎": ("dis", ("胰腺炎", "CP")),
    "急性胰腺炎": ("dis", ("胰腺炎", "AP")),
    "病毒性肝炎": ("dis", ("肝炎", "乙肝", "甲肝", "丙肝", "HBV感染")),
    "慢性肾脏病": ("dis", ("慢性肾病", "CKD", "肾功能不全")),
    "甲状腺功能亢进症": ("dis", ("甲亢", "甲状腺毒症")),
    "甲状腺功能减退症": ("dis", ("甲减", "甲状腺功能低下")),
    "类风湿关节炎": ("dis", ("类风湿", "RA")),
    "系统性红斑狼疮": ("dis", ("红斑狼疮", "SLE")),
    "胃食管反流病": ("dis", ("胃食管反流", "GERD", "反流性食管炎")),
    "消化性溃疡": ("dis", ("胃溃疡", "十二指肠溃疡")),
    "心力衰竭": ("dis", ("心衰", "心功能不全", "CHF")),
    "心房颤动": ("dis", ("房颤", "AF")),
    "深静脉血栓形成": ("dis", ("深静脉血栓", "DVT")),
    "肺栓塞": ("dis", ("肺动脉栓塞", "PE")),
    # Symptoms (sym)
    "呼吸困难": ("sym", ("气促", "气短", "喘憋", "呼吸急促")),
    "发热": ("sym", ("发烧", "体温升高", "高热", "低热")),
    "腹痛": ("sym", ("肚子痛", "腹部疼痛", "胃痛")),
    "胸痛": ("sym", ("心前区疼痛", "胸闷痛")),
    "咳嗽": ("sym", ("干咳", "咳痰", "剧咳")),
    "呼吸肌麻痹": ("sym", ("呼吸肌无力", "膈肌麻痹")),
    "恶心呕吐": ("sym", ("恶心", "呕吐", "反胃")),
    "水肿": ("sym", ("浮肿", "下肢水肿")),
    "黄疸": ("sym", ("皮肤黄染", "巩膜黄染")),
    "意识障碍": ("sym", ("昏迷", "嗜睡", "神志不清")),
    # Drugs (dru)
    "盐酸二甲双胍": ("dru", ("二甲双胍", "格华止", "Metformin")),
    "阿司匹林": ("dru", ("乙酰水杨酸", "拜阿司匹林", "ASA")),
    "阿莫西林": ("dru", ("羟氨苄青霉素",)),
    "头孢菌素": ("dru", ("头孢", "头孢类抗生素", "头孢曲松", "头孢呋辛")),
    "胰岛素": ("dru", ("Insulin", "门冬胰岛素", "甘精胰岛素")),
    "硝苯地平": ("dru", ("拜新同", "钙通道阻滞剂", "CCB")),
    "阿托伐他汀": ("dru", ("立普妥", "他汀类药物")),
    "氯吡格雷": ("dru", ("波立维",)),
    "奥美拉唑": ("dru", ("洛赛克", "质子泵抑制剂", "PPI")),
    # Tests / Items (ite)
    "全血细胞计数": ("ite", ("血常规", "CBC", "白细胞计数", "血红蛋白")),
    "糖化血红蛋白": ("ite", ("糖化", "HbA1c", "A1c")),
    "口服葡萄糖耐量试验": ("ite", ("糖耐量", "OGTT", "糖耐量试验")),
    "丙氨酸氨基转移酶": ("ite", ("谷丙转氨酶", "ALT", "转氨酶")),
    "天冬氨酸氨基转移酶": ("ite", ("谷草转氨酶", "AST")),
    "肌钙蛋白": ("ite", ("cTnI", "cTnT", "高敏肌钙蛋白")),
    "脑钠肽": ("ite", ("BNP", "NT-proBNP")),
    "尿常规": ("ite", ("尿液分析",)),
    "凝血功能": ("ite", ("PT", "APTT", "INR", "D-二聚体")),
    # Procedures / Equipment (pro / equ)
    "电子计算机断层扫描": ("pro", ("CT", "胸部CT", "头部CT", "CT检查", "X线计算机断层扫描")),
    "磁共振成像": ("pro", ("核磁", "核磁共振", "MRI", "MR检查")),
    "超声检查": ("pro", ("B超", "彩超", "超声", "多普勒超声")),
    "心电图": ("pro", ("ECG", "EKG", "十二导联心电图")),
    "胸部X线检查": ("pro", ("胸片", "X光", "胸部DR", "X线")),
    "经皮冠状动脉介入治疗": ("pro", ("PCI", "支架植入", "冠脉支架")),
    "呼吸机": ("equ", ("机械通气机", "无创呼吸机", "有创呼吸机")),
    # Body parts (bod)
    "呼吸肌": ("bod", ("膈肌", "肋间肌")),
    "冠状动脉": ("bod", ("冠脉",)),
    "胰腺": ("bod", ("胰体", "胰头", "胰尾")),
    "肺部": ("bod", ("肺", "双肺", "肺叶", "肺实质")),
    "肝脏": ("bod", ("肝", "肝实质")),
    "肾脏": ("bod", ("肾", "双肾")),
    # Departments (dep)
    "心血管内科": ("dep", ("心内科", "心脏内科")),
    "呼吸与危重症医学科": ("dep", ("呼吸科", "呼吸内科")),
    "神经内科": ("dep", ("神内", "脑病科")),
    "消化内科": ("dep", ("消化科", "胃肠科")),
    "内分泌科": ("dep", ("内分泌代谢科",)),
    "普通外科": ("dep", ("普外科", "普外")),
    "急诊科": ("dep", ("急诊", "急诊医学科")),
    "重症医学科": ("dep", ("ICU", "重症监护室")),
    # Microorganisms (mic)
    "幽门螺杆菌": ("mic", ("Hp", "H. pylori", "幽门螺旋杆菌")),
    "新型冠状病毒": ("mic", ("新冠病毒", "SARS-CoV-2", "COVID-19")),
    "金黄色葡萄球菌": ("mic", ("金葡菌", "MRSA")),
    "肺炎链球菌": ("mic", ("肺炎球菌",)),
    "乙型肝炎病毒": ("mic", ("乙肝病毒", "HBV")),
}


def load_ontology(extra_path: str | Path | None = None) -> dict[str, tuple[str, tuple[str, ...]]]:
    merged = {k: (v[0], tuple(v[1])) for k, v in BUILTIN_ONTOLOGY.items()}
    if extra_path and Path(extra_path).is_file():
        data = json.loads(Path(extra_path).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for canonical, entry in data.items():
                if isinstance(entry, dict) and entry.get("type") and isinstance(entry.get("aliases"), list):
                    existing = set(merged.get(canonical, (entry["type"], ()))[1])
                    merged[canonical] = (str(entry["type"]), tuple(sorted(existing | set(map(str, entry["aliases"])))))
    return merged


def _build_lookup(ontology: dict[str, tuple[str, tuple[str, ...]]]) -> tuple[dict[str, tuple[str, str]], dict[str, list[str]]]:
    surface_to_canonical: dict[str, tuple[str, str]] = {}
    canonical_to_aliases: dict[str, list[str]] = {}
    for canonical, (kind, aliases) in ontology.items():
        all_terms = [canonical, *aliases]
        canonical_to_aliases[canonical] = all_terms
        for term in all_terms:
            clean = term.strip()
            if clean:
                surface_to_canonical[clean.lower()] = (canonical, kind)
    return surface_to_canonical, canonical_to_aliases


_SURFACE_MAP, _SYNONYM_MAP = _build_lookup(BUILTIN_ONTOLOGY)
_TERM_PATTERN = re.compile(
    "|".join(re.escape(t) for t in sorted({k for k in _SURFACE_MAP if len(k) >= 2}, key=len, reverse=True)),
    re.I,
)


def canonicalize(term: str, ontology: dict[str, tuple[str, tuple[str, ...]]] | None = None) -> tuple[str, str | None]:
    clean = term.strip().lower()
    if ontology is None:
        hit = _SURFACE_MAP.get(clean)
        return hit if hit else (term.strip(), None)
    surface_map, _ = _build_lookup(ontology)
    hit = surface_map.get(clean)
    return hit if hit else (term.strip(), None)


def synonyms_for(term: str) -> list[str]:
    canonical, _ = canonicalize(term)
    return list(_SYNONYM_MAP.get(canonical, [term]))


def extract_ontology_entities(text: str) -> list[dict[str, Any]]:
    """Extract normalized medical ontology entities with exact inclusive character spans."""
    if not text:
        return []
    entities: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()
    for match in _TERM_PATTERN.finditer(text):
        surface = match.group()
        canonical, kind = canonicalize(surface)
        if not kind:
            continue
        # Guard against matching an ASCII abbreviation inside a larger ASCII word (e.g., 'ct' in 'effect').
        if surface.isascii():
            before = text[match.start() - 1] if match.start() > 0 else ""
            after = text[match.end()] if match.end() < len(text) else ""
            if before.isascii() and before.isalnum():
                continue
            if after.isascii() and after.isalnum():
                continue
        start, end = match.start(), match.end() - 1
        key = (kind, start, end)
        if key in seen:
            continue
        seen.add(key)
        entities.append(
            {
                "text": surface,
                "canonical": canonical,
                "type": kind,
                "start": start,
                "end": end,
            }
        )
    return entities


def expand_medical_terms(text: str, entities: list[dict[str, Any]] | None = None) -> list[str]:
    """Return canonical + alias terms for medical entity expansion without mutating cited text."""
    terms: list[str] = []
    seen: set[str] = set()
    found = list(entities or []) + extract_ontology_entities(text)
    for entity in found:
        surface = str(entity.get("text", "")).strip()
        if not surface:
            continue
        canonical, _ = canonicalize(surface)
        for candidate in synonyms_for(canonical):
            low = candidate.lower()
            if low not in seen and low != surface.lower():
                seen.add(low)
                terms.append(candidate)
    return terms
