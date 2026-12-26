import datetime
import gc
import os
import re
import shutil
import struct
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import faiss
import numpy as np
from pypdf import PdfReader

MODEL_REPO_ID = "sentence-transformers/all-MiniLM-L6-v2"
_EMBEDDER_LOCK = threading.Lock()
_EMBEDDER = None


@dataclass
class ResumeDocument:
    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class _OnnxMiniLMEmbedder:
    """Low-memory CPU embedder using ONNX Runtime + HuggingFace tokenizers."""

    def __init__(self, repo_id: str = MODEL_REPO_ID):
        import onnxruntime as ort
        import tokenizers as tokenizers_mod
        from huggingface_hub import hf_hub_download

        tok_path = hf_hub_download(repo_id, "tokenizer.json")
        tok = tokenizers_mod.Tokenizer.from_file(tok_path)
        if hasattr(tok, "enable_truncation"):
            # tokenizers < 1.0
            tok.enable_truncation(max_length=256)
            tok.enable_padding(pad_id=0, pad_token="[PAD]")
            self.tokenizer = tok
        else:
            # tokenizers >= 1.0 (e.g. 1.0.1 on Python 3.14)
            tok.truncation = tokenizers_mod.Truncation(max_length=256)
            tok.padding = tokenizers_mod.Padding(pad_id=0, pad_token="[PAD]", length=None)
            self.tokenizer = tok.compile()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = False
        opts.enable_cpu_mem_arena = False

        # Prefer ~23MB quantized INT8 model; fall back to standard FP32 ONNX if needed
        try:
            model_path = hf_hub_download(repo_id, "onnx/model_quint8_avx2.onnx")
            self.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        except Exception:
            model_path = hf_hub_download(repo_id, "onnx/model.onnx")
            self.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])

        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def encode(self, texts: List[str], batch_size: int = 16, normalize_embeddings: bool = True) -> np.ndarray:
        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        all_embeddings: List[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encodings = self.tokenizer.encode_batch(batch)
            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

            feed: Dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)

            token_embeddings = self.session.run(None, feed)[0]
            mask = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
            pooled = (token_embeddings * mask).sum(axis=1) / np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)

            if normalize_embeddings:
                norms = np.linalg.norm(pooled, axis=1, keepdims=True)
                pooled = pooled / np.clip(norms, a_min=1e-12, a_max=None)

            all_embeddings.append(pooled.astype(np.float32))

        return np.vstack(all_embeddings)


class _TorchMiniLMEmbedder:
    """Fallback embedder when sentence-transformers is installed locally without onnxruntime."""

    def __init__(self, repo_id: str = MODEL_REPO_ID):
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(1)
        self._torch = torch
        self._model = SentenceTransformer(repo_id)

    def encode(self, texts: List[str], batch_size: int = 16, normalize_embeddings: bool = True) -> np.ndarray:
        with self._torch.inference_mode():
            emb = self._model.encode(
                texts,
                normalize_embeddings=normalize_embeddings,
                batch_size=batch_size,
                show_progress_bar=False,
            )
        return np.asarray(emb, dtype=np.float32)


def get_embedder():
    """Thread-safe lazy singleton for the embedding model."""
    global _EMBEDDER
    if _EMBEDDER is not None:
        return _EMBEDDER
    with _EMBEDDER_LOCK:
        if _EMBEDDER is None:
            try:
                import onnxruntime  # noqa: F401
                _EMBEDDER = _OnnxMiniLMEmbedder(MODEL_REPO_ID)
            except ImportError:
                _EMBEDDER = _TorchMiniLMEmbedder(MODEL_REPO_ID)
    return _EMBEDDER


# Canonical skill -> regex patterns (word-boundary safe)
SKILL_PATTERNS: Dict[str, List[str]] = {
    "python": [r"\bpython\b"],
    "java": [r"\bjava\b(?!\s*script)"],
    "javascript": [r"\bjavascript\b", r"\bjs\b"],
    "typescript": [r"\btypescript\b", r"\bts\b"],
    "c++": [r"(?<!\w)c\+\+(?!\w)"],
    "c#": [r"(?<!\w)c#(?!\w)", r"\bc\s*sharp\b"],
    ".net": [r"(?<!\w)\.net\b", r"\basp\.net\b", r"\bdotnet\b"],
    "go": [r"\bgolang\b"],
    "php": [r"\bphp\b"],
    "ruby": [r"\bruby\b"],
    "html": [r"\bhtml5?\b"],
    "css": [r"\bcss3?\b", r"\bsass\b", r"\bscss\b", r"\btailwind\b"],
    "react": [r"\breact(?:\.js|js)?\b"],
    "angular": [r"\bangular(?:\.js|js)?\b"],
    "vue": [r"\bvue(?:\.js|js)?\b"],
    "node.js": [r"\bnode(?:\.js|js)?\b", r"\bexpress(?:\.js|js)?\b"],
    "django": [r"\bdjango\b"],
    "flask": [r"\bflask\b"],
    "fastapi": [r"\bfastapi\b"],
    "spring boot": [r"\bspring\s*boot\b", r"\bspring\s*mvc\b"],
    "manual testing": [r"\bmanual\s+testing\b", r"\bfunctional\s+testing\b", r"\bblack\s*box\s+testing\b"],
    "automation testing": [r"\bautomation\s+testing\b", r"\btest\s+automation\b", r"\bautomated\s+testing\b"],
    "selenium": [r"\bselenium\b", r"\bwebdriver\b"],
    "playwright": [r"\bplaywright\b"],
    "cypress": [r"\bcypress\b"],
    "appium": [r"\bappium\b"],
    "testng": [r"\btestng\b"],
    "junit": [r"\bjunit\b"],
    "cucumber": [r"\bcucumber\b", r"\bbdd\b"],
    "jmeter": [r"\bjmeter\b", r"\bload\s+testing\b", r"\bperformance\s+testing\b"],
    "postman": [r"\bpostman\b"],
    "api testing": [r"\bapi\s+testing\b", r"\bsoap\s*ui\b", r"\brest\s*assured\b"],
    "regression testing": [r"\bregression\s+testing\b", r"\bsmoke\s+testing\b", r"\bsanity\s+testing\b"],
    "jira": [r"\bjira\b", r"\bbugzilla\b", r"\bqc\b", r"\balm\b"],
    "qa": [r"\bqa\b", r"\bquality\s+assurance\b", r"\bsdet\b", r"\bsoftware\s+test(?:ing)?\b"],
    "sql": [r"\bsql\b", r"\btsql\b", r"\bpl/sql\b", r"\bplsql\b"],
    "rdbms": [r"\brdbms\b", r"\bdatabase\s+management\b"],
    "mysql": [r"\bmysql\b"],
    "postgresql": [r"\bpostgres(?:ql)?\b"],
    "oracle": [r"\boracle\b"],
    "mongodb": [r"\bmongodb\b"],
    "pandas": [r"\bpandas\b"],
    "numpy": [r"\bnumpy\b"],
    "scikit-learn": [r"\bscikit-learn\b", r"\bsklearn\b"],
    "tensorflow": [r"\btensorflow\b", r"\bkeras\b"],
    "pytorch": [r"\bpytorch\b"],
    "machine learning": [r"\bmachine\s+learning\b", r"\bdeep\s+learning\b", r"\bnlp\b", r"\brag\b", r"\bllm\b"],
    "data analysis": [r"\bdata\s+analysis\b", r"\bdata\s+analytics\b", r"\bpower\s*bi\b", r"\btableau\b"],
    "excel": [r"\bms\s*excel\b", r"\bmicrosoft\s*excel\b", r"\bexcel\b"],
    "aws": [r"\baws\b", r"\bamazon\s+web\s+services\b"],
    "azure": [r"\bazure\b"],
    "gcp": [r"\bgcp\b", r"\bgoogle\s+cloud\b"],
    "docker": [r"\bdocker\b"],
    "kubernetes": [r"\bkubernetes\b", r"\bk8s\b"],
    "ci/cd": [r"\bci/cd\b", r"\bjenkins\b", r"\bgithub\s+actions\b", r"\bgitlab\s+ci\b"],
    "git": [r"\bgit\b", r"\bgithub\b", r"\bgitlab\b", r"\bbitbucket\b"],
    "linux": [r"\blinux\b", r"\bubuntu\b", r"\bred\s*hat\b", r"\bshell\s+script(?:ing)?\b"],
    "windows admin": [r"\bwindows\s+admin(?:istrator|istration)?\b", r"\bactive\s+directory\b", r"\bwindows\s+server\b"],
    "networking": [r"\btcp/ip\b", r"\bdns\b", r"\bdhcp\b", r"\bnetworking\b"],
    "rest api": [r"\brest\s*api\b", r"\brestful\b", r"\bmicroservices\b"],
    "agile": [r"\bagile\b", r"\bscrum\b", r"\bsdcl\b", r"\bsdlc\b", r"\bstlc\b"],
}

COMPILED_SKILL_PATTERNS: Dict[str, List[re.Pattern]] = {
    skill: [re.compile(pat, re.IGNORECASE) for pat in patterns]
    for skill, patterns in SKILL_PATTERNS.items()
}

SKILL_ALIASES: Dict[str, str] = {
    "js": "javascript",
    "ts": "typescript",
    "reactjs": "react",
    "react.js": "react",
    "angularjs": "angular",
    "vuejs": "vue",
    "node": "node.js",
    "nodejs": "node.js",
    "postgres": "postgresql",
    "k8s": "kubernetes",
    "ml": "machine learning",
    "ai": "machine learning",
    "testing": "qa",
    "software testing": "qa",
    "quality assurance": "qa",
    "sdet": "qa",
    "jenkins": "ci/cd",
    "webdriver": "selenium",
    "soapui": "api testing",
    "rest assured": "api testing",
    "power bi": "data analysis",
    "tableau": "data analysis",
    "active directory": "windows admin",
    "windows server": "windows admin",
}

EDUCATION_LINE_RE = re.compile(
    r"\b(?:b\.?\s*tech|b\.?\s*e|m\.?\s*tech|m\.?\s*e|b\.?\s*sc|m\.?\s*sc|b\.?\s*c\.?\s*a|m\.?\s*c\.?\s*a|"
    r"bca|mca|bba|mba|b\.?\s*s\.?\s*b\.?\s*a|p\.?\s*u\.?\s*c|s\.?\s*s\.?\s*l\.?\s*c|"
    r"bachelor|master|university|college|school|institute|academy|diploma|ssc|hsc|"
    r"10th|12th|matriculation|intermediate|graduation|cgpa|gpa|percentage|board\s+of|"
    r"curriculum\s+vitae|academic|qualification|passed\s+in|year\s+of\s+passing)\b",
    re.IGNORECASE,
)

NON_WORK_DURATION_RE = re.compile(
    r"\b(?:training|course|certification|certificate|certified|workshop|bootcamp|"
    r"seminar|ncc|academic|part[- ]?time|project\s+duration|duration\s*[:\-]\s*\d+\s*month|"
    r"duration\s*[:\-]\s*\d+\s*week|college|university|school)\b",
    re.IGNORECASE,
)

WORK_CONTEXT_RE = re.compile(
    r"\b(?:exp|experience|worked|working|employed|engineer|developer|analyst|tester|"
    r"associate|manager|lead|consultant|admin|administrator|specialist|intern|internship|"
    r"full[- ]?time|role|designation|company|organization)\b",
    re.IGNORECASE,
)

SOFTWARE_YEAR_RE = re.compile(
    r"\b(?:windows|server|sql\s*server|office|vista|xp|nt|oracle|visual\s*studio|excel|word|"
    r"dob|date\s+of\s+birth|born)\s*[:\-]?\s*(?:19|20)\d{2}\b",
    re.IGNORECASE,
)

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def _current_year_float() -> float:
    today = datetime.date.today()
    return today.year + (today.month - 1) / 12.0


def normalize_skill_name(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw.strip().lower())
    return SKILL_ALIASES.get(cleaned, cleaned)


def extract_skills(text: str, extra_skills: Optional[List[str]] = None) -> List[str]:
    """Extract normalized skills using word-boundary regexes."""
    if not text:
        return []
    found = set()
    for skill, patterns in COMPILED_SKILL_PATTERNS.items():
        for pat in patterns:
            if pat.search(text):
                found.add(skill)
                break

    if extra_skills:
        for raw_skill in extra_skills:
            norm = normalize_skill_name(raw_skill)
            if not norm or norm in found:
                continue
            if norm in COMPILED_SKILL_PATTERNS:
                if any(p.search(text) for p in COMPILED_SKILL_PATTERNS[norm]):
                    found.add(norm)
            else:
                pat = re.compile(r"(?<!\w)" + re.escape(norm) + r"(?!\w)", re.IGNORECASE)
                if pat.search(text):
                    found.add(norm)

    return sorted(found)


def _parse_month_year(token: str) -> Optional[float]:
    token = token.strip().lower().replace("'", " ")
    if any(w in token for w in ("present", "current", "now", "till", "ongoing", "to date")):
        return _current_year_float()

    token = re.sub(r"^\d{1,2}(?:st|nd|rd|th)?\s+", "", token)

    # "Jan 2021" or "January, 2021" or "Mar-21"
    m = re.match(r"([a-z]+)[,.\s/-]+((?:19|20)?\d{2})$", token)
    if m and m.group(1) in MONTH_MAP:
        yr = int(m.group(2))
        if yr < 100:
            yr += 2000 if yr <= 35 else 1900
        return yr + (MONTH_MAP[m.group(1)] - 1) / 12.0

    m = re.match(r"(\d{1,2})[/-]((?:19|20)\d{2})$", token)
    if m and 1 <= int(m.group(1)) <= 12:
        return int(m.group(2)) + (int(m.group(1)) - 1) / 12.0

    m = re.match(r"^((?:19|20)\d{2})$", token)
    if m:
        return float(m.group(1))

    return None


def _is_open_ended_token(token: str) -> bool:
    t = token.strip().lower()
    return any(w in t for w in ("present", "current", "now", "till", "ongoing", "to date"))


def _merge_interval_years(intervals: List[Tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    sorted_iv = sorted(intervals)
    merged = [sorted_iv[0]]
    for cur_s, cur_e in sorted_iv[1:]:
        last_s, last_e = merged[-1]
        if cur_s <= last_e:
            merged[-1] = (last_s, max(last_e, cur_e))
        else:
            merged.append((cur_s, cur_e))
    return sum(e - s for s, e in merged)


def extract_experience_details(text: str) -> Tuple[float, str]:
    """Return (years, human_readable_evidence) while avoiding education/training false positives."""
    if not text:
        return 0.0, "Not stated"
    try:
        clean = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", text)
        lines = clean.splitlines()

        explicit_best = 0.0
        explicit_evidence = ""

        # Pattern families evaluated line-by-line so we skip education/training/part-time noise
        ym_re = re.compile(
            r"(\d+)\s*(?:yr|yrs|year|years)\s*(?:and\s*)?(\d+)\s*(?:month|mos|months)\b",
            re.IGNORECASE,
        )
        exp_after_re = re.compile(
            r"(?:over|nearly|more\s+than|almost|ar?round|total)?\s*"
            r"(\d+(?:\.\d+)?)\+?\s*(?:(?:yr|yrs|year|years)\s*)?(?:of\s+)?"
            r"(?:hands[- ]on\s+|work\s+|professional\s+|relevant\s+|it\s+|total\s+)?"
            r"(?:exp|experience)\b",
            re.IGNORECASE,
        )
        exp_before_re = re.compile(
            r"(?:experience|exp)\s*(?:of|:|-|\s+is|\s+around|\s+over)?\s*"
            r"(\d+(?:\.\d+)?)\+?\s*(?:yr|yrs|year|years)\b",
            re.IGNORECASE,
        )
        exp_months_re = re.compile(
            r"(\d+(?:\.\d+)?)\+?\s*(?:month|mos|months)\b",
            re.IGNORECASE,
        )

        closed_intervals: List[Tuple[float, float]] = []
        closed_labels: List[str] = []
        open_intervals: List[Tuple[float, float]] = []
        open_labels: List[str] = []
        training_months = 0.0

        date_token = (
            r"(?:(?:\d{1,2}(?:st|nd|rd|th)?\s+)?"
            r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*[,.\s'/-]+(?:19|20)?\d{2}"
            r"|\d{1,2}[/-](?:19|20)\d{2}"
            r"|(?:19|20)\d{2})"
        )
        end_token = rf"(?:{date_token}|(?:up\s+till|till\s+(?:date|now)|present|current(?:\s+date)?|now|ongoing))"
        range_re = re.compile(rf"({date_token})\s*(?:-|to|till)\s*({end_token})", re.IGNORECASE)

        for raw_line in lines:
            line = " ".join(raw_line.split()).strip()
            if not line:
                continue

            is_edu = bool(EDUCATION_LINE_RE.search(line))
            is_non_work = bool(NON_WORK_DURATION_RE.search(line))
            has_work_ctx = bool(WORK_CONTEXT_RE.search(line))

            # Explicit "X years Y months"
            if not is_non_work:
                for yrs_s, mos_s in ym_re.findall(line):
                    val = float(yrs_s) + float(mos_s) / 12.0
                    if 0 < val < 40 and val > explicit_best:
                        explicit_best = val
                        explicit_evidence = f"{yrs_s} yr {mos_s} mo (stated)"

            # Explicit "X+ yrs experience" (skip "part time" / pure training)
            if not is_non_work:
                for match in exp_after_re.finditer(line):
                    val = float(match.group(1))
                    if 0 < val < 40 and val > explicit_best:
                        explicit_best = val
                        explicit_evidence = f"{match.group(1)}+ yrs (stated)"

                for match in exp_before_re.finditer(line):
                    val = float(match.group(1))
                    if 0 < val < 40 and val > explicit_best:
                        explicit_best = val
                        explicit_evidence = f"{match.group(1)}+ yrs (stated)"

            # "X months" ONLY counts as work exp if it has work context and is not training/course/project
            for m_str in exp_months_re.findall(line):
                m_val = float(m_str)
                if 0 < m_val < 120:
                    if is_non_work or not has_work_ctx:
                        training_months = max(training_months, m_val)
                    else:
                        yr_val = m_val / 12.0
                        if yr_val > explicit_best:
                            explicit_best = yr_val
                            explicit_evidence = f"{int(m_val)} mo (stated)"

            # Work date ranges — skip education lines, training lines, and OS/software version years
            if is_edu or is_non_work:
                continue
            sanitized = SOFTWARE_YEAR_RE.sub(" ", line)
            for start_str, end_str in range_re.findall(sanitized):
                s = _parse_month_year(start_str)
                e = _parse_month_year(end_str)
                if s is not None and e is not None and 1985 <= s <= _current_year_float() and s <= e and (e - s) < 35:
                    label = f"{start_str.strip()}–{end_str.strip()}"
                    if _is_open_ended_token(end_str):
                        open_intervals.append((s, e))
                        open_labels.append(label)
                    else:
                        closed_intervals.append((s, e))
                        closed_labels.append(label)

        closed_yrs = _merge_interval_years(closed_intervals)
        open_yrs = _merge_interval_years(closed_intervals + open_intervals)

        if explicit_best > 0:
            if closed_yrs > explicit_best + 0.5:
                return round(min(closed_yrs, 40.0), 1), f"Date range ({closed_labels[0]})"
            return round(min(explicit_best, 40.0), 1), explicit_evidence

        if closed_yrs > 0:
            return round(min(closed_yrs, 40.0), 1), f"Date range ({closed_labels[0]})"

        if open_yrs > 0:
            return round(min(open_yrs, 40.0), 1), f"From {open_labels[0]} (est.)"

        if training_months > 0:
            return 0.0, f"Fresher ({int(training_months)} mo training/project)"

        if re.search(r"\b(?:fresher|entry[- ]?level|recent\s+graduate)\b", clean, re.IGNORECASE):
            return 0.0, "Fresher / Entry Level"

        return 0.0, "Not stated"
    except Exception as e:
        print(f"Error in extract_experience_details: {e}")
        return 0.0, "Not stated"


def extract_experience(text: str) -> float:
    """Estimate years of professional experience while filtering education/training noise."""
    yrs, _ = extract_experience_details(text)
    return yrs


def _clean_doc_text(text: str) -> str:
    text = re.sub(r'HYPERLINK\s+"[^"]*"', " ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x07", " ").replace("\x0b", "\n").replace("\x0c", "\n")
    text = "".join(ch for ch in text if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_ole_doc_text(file_path: str) -> str:
    """Pure-Python MS-DOC (OLE2) piece-table text extractor for legacy .doc files."""
    import olefile

    if not olefile.isOleFile(file_path):
        with open(file_path, "rb") as f:
            raw = f.read()
        decoded = raw.decode("utf-8", errors="ignore")
        if decoded.lstrip().startswith("{\\rtf"):
            decoded = re.sub(r"\\[a-z]+\d*\s?", " ", decoded)
            decoded = re.sub(r"[{}]", " ", decoded)
        return _clean_doc_text(decoded)

    with olefile.OleFileIO(file_path) as ole:
        if not ole.exists("WordDocument"):
            return ""
        wd = ole.openstream("WordDocument").read()
        if len(wd) < 0x01AA:
            return ""

        flags = struct.unpack_from("<H", wd, 0x000A)[0]
        table_name = "1Table" if (flags & 0x0200) else "0Table"
        ccp_text = struct.unpack_from("<I", wd, 0x004C)[0]
        fc_clx, lcb_clx = struct.unpack_from("<II", wd, 0x01A2)

        if ole.exists(table_name) and lcb_clx > 0:
            tbl = ole.openstream(table_name).read()
            if fc_clx + lcb_clx <= len(tbl):
                clx = tbl[fc_clx : fc_clx + lcb_clx]
                pos = 0
                while pos < len(clx):
                    clxt = clx[pos]
                    if clxt == 1:
                        cb = struct.unpack_from("<H", clx, pos + 1)[0]
                        pos += 3 + cb
                    elif clxt == 2:
                        lcb = struct.unpack_from("<I", clx, pos + 1)[0]
                        plc = clx[pos + 5 : pos + 5 + lcb]
                        n = (lcb - 4) // 12
                        cps = [struct.unpack_from("<I", plc, i * 4)[0] for i in range(n + 1)]
                        parts: List[str] = []
                        for i in range(n):
                            cp_start, cp_end = cps[i], cps[i + 1]
                            if cp_start >= ccp_text:
                                break
                            cp_end = min(cp_end, ccp_text)
                            pcd_off = (n + 1) * 4 + i * 8
                            fc_raw = struct.unpack_from("<I", plc, pcd_off + 2)[0]
                            is_compressed = bool(fc_raw & 0x40000000)
                            fc = fc_raw & 0x3FFFFFFF
                            char_count = cp_end - cp_start
                            if is_compressed:
                                byte_off = fc // 2
                                chunk = wd[byte_off : byte_off + char_count].decode("cp1252", errors="ignore")
                            else:
                                byte_off = fc
                                chunk = wd[byte_off : byte_off + char_count * 2].decode("utf-16-le", errors="ignore")
                            parts.append(chunk)
                        return _clean_doc_text("".join(parts))
                    else:
                        break
    return ""


def _load_single_file(file_path: str, filename: str) -> List[ResumeDocument]:
    ext = os.path.splitext(filename)[1].lower().lstrip(".")
    docs: List[ResumeDocument] = []

    if ext == "pdf":
        reader = PdfReader(file_path)
        for page_idx, page in enumerate(reader.pages):
            txt = page.extract_text() or ""
            if txt.strip():
                docs.append(ResumeDocument(page_content=txt, metadata={"page": page_idx}))
    elif ext == "txt":
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                txt = f.read()
        except UnicodeDecodeError:
            with open(file_path, "r", encoding="latin-1", errors="ignore") as f:
                txt = f.read()
        if txt.strip():
            docs.append(ResumeDocument(page_content=txt, metadata={}))
    elif ext == "docx":
        import docx as python_docx

        d = python_docx.Document(file_path)
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for table in d.tables:
            for row in table.rows:
                row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_txt:
                    parts.append(row_txt)
        text = "\n".join(parts)
        if text.strip():
            docs.append(ResumeDocument(page_content=text, metadata={}))
    elif ext == "doc":
        text = _extract_ole_doc_text(file_path)
        if not text and shutil.which("soffice"):
            # Rare non-OLE2 .doc fallback if LibreOffice happens to be installed
            import subprocess
            import tempfile

            with tempfile.TemporaryDirectory() as out_dir:
                subprocess.run(
                    ["soffice", "--headless", "--convert-to", "txt:Text", "--outdir", out_dir, file_path],
                    capture_output=True,
                    check=False,
                )
                stem = os.path.splitext(os.path.basename(file_path))[0]
                txt_out = os.path.join(out_dir, f"{stem}.txt")
                if os.path.exists(txt_out):
                    with open(txt_out, "r", encoding="utf-8", errors="ignore") as f:
                        text = f.read()
        if text.strip():
            docs.append(ResumeDocument(page_content=text, metadata={}))
    else:
        return []

    cleaned_docs: List[ResumeDocument] = []
    for doc in docs:
        cleaned = _clean_doc_text(doc.page_content)
        if cleaned:
            doc.page_content = cleaned
            doc.metadata["source"] = filename
            doc.metadata["file_type"] = ext
            cleaned_docs.append(doc)

    return cleaned_docs


def load_documents_with_report(data_path: str = "data") -> Tuple[List[ResumeDocument], List[str], List[Dict[str, str]]]:
    """Load supported resumes from a directory and report parsed/failed files."""
    documents: List[ResumeDocument] = []
    parsed_files: List[str] = []
    failed_files: List[Dict[str, str]] = []

    if not os.path.exists(data_path):
        return documents, parsed_files, failed_files

    supported_exts = {".pdf", ".txt", ".docx", ".doc"}

    for file in sorted(os.listdir(data_path)):
        file_path = os.path.join(data_path, file)
        if not os.path.isfile(file_path):
            continue
        ext = os.path.splitext(file)[1].lower()
        if ext not in supported_exts:
            continue

        try:
            docs = _load_single_file(file_path, file)
            if docs:
                documents.extend(docs)
                parsed_files.append(file)
            else:
                failed_files.append({"file": file, "reason": "No readable text extracted"})
        except Exception as e:
            print(f"Failed loading {file}: {e}")
            failed_files.append({"file": file, "reason": str(e)})

    return documents, parsed_files, failed_files


def load_documents(data_path: str = "data") -> List[ResumeDocument]:
    docs, _, _ = load_documents_with_report(data_path)
    return docs


def _split_text(text: str, chunk_size: int = 600, chunk_overlap: int = 120) -> List[str]:
    """Lightweight recursive character splitter without heavy framework dependencies."""
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking cleanly on paragraph, newline, sentence, or space
            split_at = -1
            for sep in ("\n\n", "\n", ". ", " "):
                pos = text.rfind(sep, start + chunk_size // 2, end)
                if pos != -1:
                    split_at = pos + len(sep)
                    break
            if split_at != -1:
                end = split_at

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        next_start = max(start + 1, end - chunk_overlap)
        start = next_start

    return chunks


def split_documents(documents: List[ResumeDocument], chunk_size: int = 600, chunk_overlap: int = 120) -> List[ResumeDocument]:
    if not documents:
        return []
    chunks: List[ResumeDocument] = []
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        file_type = doc.metadata.get("file_type", os.path.splitext(source)[1].lower().lstrip("."))
        for piece in _split_text(doc.page_content, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            chunks.append(
                ResumeDocument(
                    page_content=piece,
                    metadata={"source": source, "file_type": file_type},
                )
            )
    return chunks


def create_vector_store(chunks: List[ResumeDocument]):
    if not chunks:
        raise ValueError("No text chunks found to index.")

    texts: List[str] = []
    metadata: List[Dict[str, Any]] = []
    for doc in chunks:
        if doc.page_content and doc.page_content.strip():
            texts.append(doc.page_content)
            metadata.append(doc.metadata)

    if not texts:
        raise ValueError("All extracted documents are empty.")

    embedder = get_embedder()
    embeddings = embedder.encode(texts, batch_size=16, normalize_embeddings=True)

    if embeddings.ndim < 2:
        raise ValueError("Embedding generation failed.")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    del embeddings
    gc.collect()

    return index, texts, metadata


def build_resume_index(texts: List[str], metadata: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    resume_data: Dict[str, Dict[str, Any]] = {}

    for text, meta in zip(texts, metadata):
        source = meta["source"]
        if source not in resume_data:
            resume_data[source] = {
                "full_text": "",
                "skills": [],
                "experience": 0.0,
                "file_type": meta.get("file_type", os.path.splitext(source)[1].lower().lstrip(".")),
                "preview": "",
            }
        resume_data[source]["full_text"] += "\n" + text

    for source, info in resume_data.items():
        full_text = info["full_text"].strip()
        info["skills"] = extract_skills(full_text)
        exp_yrs, exp_ev = extract_experience_details(full_text)
        info["experience"] = exp_yrs
        info["experience_evidence"] = exp_ev
        preview = " ".join(full_text.split())
        info["preview"] = preview[:260] + ("..." if len(preview) > 260 else "")
        # Cap retained text per candidate to keep RAM small on large batches
        info["full_text"] = full_text[:20000]

    return resume_data


def _clip_unit(values: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)


def _compute_hybrid_features(
    query_text: str,
    candidate_rows: List[Dict[str, Any]],
    has_skills: bool,
    has_exp: bool,
) -> None:
    """Use scikit-learn ColumnTransformer over structured metrics and TF-IDF resume text."""
    if not candidate_rows:
        return

    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import FunctionTransformer

    feature_matrix = np.empty((len(candidate_rows), 4), dtype=object)
    for idx, row in enumerate(candidate_rows):
        feature_matrix[idx, 0] = row["_sem_ratio"]
        feature_matrix[idx, 1] = row["_skill_ratio"]
        feature_matrix[idx, 2] = row["_exp_ratio"]
        feature_matrix[idx, 3] = row["_full_text"]

    ct = ColumnTransformer(
        transformers=[
            ("structured_signals", FunctionTransformer(_clip_unit, validate=False), [0, 1, 2]),
            ("lexical_tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=3000), 3),
        ],
        sparse_threshold=0.0,
    )

    try:
        transformed = ct.fit_transform(feature_matrix)
        tfidf = ct.named_transformers_["lexical_tfidf"]
        query_tfidf = tfidf.transform([query_text]).toarray()
        tfidf_matrix = np.asarray(transformed[:, 3:], dtype=np.float32)
        lexical_sims = (tfidf_matrix @ query_tfidf.T).ravel()
    except ValueError:
        # Empty vocabulary fallback if documents contain only stop words
        transformed = np.asarray(feature_matrix[:, :3], dtype=np.float32)
        lexical_sims = np.zeros(len(candidate_rows), dtype=np.float32)

    for idx, row in enumerate(candidate_rows):
        sem_pct = float(np.clip(transformed[idx, 0], 0.0, 1.0)) * 100.0
        skill_pct = float(np.clip(transformed[idx, 1], 0.0, 1.0)) * 100.0
        exp_pct = float(np.clip(transformed[idx, 2], 0.0, 1.0)) * 100.0
        lexical_pct = float(np.clip(lexical_sims[idx], 0.0, 1.0)) * 100.0

        if has_skills and has_exp:
            final_score = 0.40 * sem_pct + 0.30 * skill_pct + 0.20 * exp_pct + 0.10 * lexical_pct
        elif has_skills:
            final_score = 0.48 * sem_pct + 0.40 * skill_pct + 0.12 * lexical_pct
        elif has_exp:
            final_score = 0.55 * sem_pct + 0.30 * exp_pct + 0.15 * lexical_pct
        else:
            final_score = 0.80 * sem_pct + 0.20 * lexical_pct

        row["lexical_pct"] = round(lexical_pct, 1)
        row["final_score"] = round(final_score, 1)
        row.pop("_sem_ratio", None)
        row.pop("_skill_ratio", None)
        row.pop("_exp_ratio", None)
        row.pop("_full_text", None)


def retrieve(
    query: str,
    index,
    texts: List[str],
    metadata: List[Dict[str, Any]],
    resume_data: Dict[str, Dict[str, Any]],
    k: int = 25,
    min_experience: Optional[float] = None,
    required_skills_override: Optional[List[str]] = None,
    skill_match_mode: str = "any",
    file_types: Optional[List[str]] = None,
    sort_by: str = "relevance",
) -> List[Dict[str, Any]]:
    """Retrieve and rank unique candidate resumes using HuggingFace embeddings + ColumnTransformer."""
    try:
        if index is None or index.ntotal == 0 or not resume_data:
            return []

        query_text = (query or "").strip() or "candidate resume skills experience"
        embedder = get_embedder()
        query_embedding = embedder.encode([query_text], batch_size=1, normalize_embeddings=True)

        similarities, indices = index.search(query_embedding, index.ntotal)

        candidate_chunks: Dict[str, List[Tuple[float, str]]] = {}
        for pos, chunk_idx in enumerate(indices[0]):
            if chunk_idx == -1:
                continue
            sim = float(similarities[0][pos])
            source = metadata[chunk_idx].get("source", "Unknown")
            candidate_chunks.setdefault(source, []).append((sim, texts[chunk_idx]))

        query_years = extract_experience(query_text)
        target_years = max(query_years, float(min_experience or 0.0))

        explicit_skills = [normalize_skill_name(s) for s in (required_skills_override or []) if s.strip()]
        prompt_skills = extract_skills(query_text, extra_skills=explicit_skills)
        required_skills = sorted(set(prompt_skills) | set(explicit_skills))

        allowed_types = {ft.strip().lower().lstrip(".") for ft in (file_types or []) if ft.strip()}

        results: List[Dict[str, Any]] = []
        for source, info in resume_data.items():
            file_type = info.get("file_type", "")
            if allowed_types and file_type not in allowed_types:
                continue

            candidate_years = float(info.get("experience", 0.0))
            if min_experience is not None and candidate_years < float(min_experience):
                continue

            candidate_skills = (
                extract_skills(info.get("full_text", ""), extra_skills=explicit_skills)
                if explicit_skills
                else list(info.get("skills", []))
            )

            matched_skills = [s for s in required_skills if s in candidate_skills]
            missing_skills = [s for s in required_skills if s not in candidate_skills]

            if explicit_skills and skill_match_mode == "all":
                if any(s not in candidate_skills for s in explicit_skills):
                    continue
            elif explicit_skills and skill_match_mode == "any":
                if not any(s in candidate_skills for s in explicit_skills):
                    continue

            chunks_for_cand = candidate_chunks.get(source, [])
            if chunks_for_cand:
                chunks_for_cand.sort(key=lambda item: item[0], reverse=True)
                max_sim = chunks_for_cand[0][0]
                top2_avg = sum(s for s, _ in chunks_for_cand[:2]) / min(2, len(chunks_for_cand))
                raw_semantic = 0.7 * max_sim + 0.3 * top2_avg
                best_excerpt = " ".join(chunks_for_cand[0][1].split())
            else:
                raw_semantic = 0.0
                best_excerpt = info.get("preview", "")

            semantic_score = max(0.0, min(1.0, raw_semantic))
            semantic_pct = round(semantic_score * 100.0, 1)

            skill_ratio = (len(matched_skills) / len(required_skills)) if required_skills else 1.0
            skill_pct = round(skill_ratio * 100.0, 1)

            exp_ratio = min(1.0, candidate_years / target_years) if target_years > 0 else 1.0
            exp_pct = round(exp_ratio * 100.0, 1)

            lacking_experience = max(0.0, round(target_years - candidate_years, 1))

            results.append(
                {
                    "text": best_excerpt,
                    "source": source,
                    "file_type": file_type,
                    "candidate_skills": candidate_skills,
                    "matched_skills": matched_skills,
                    "missing_skills": missing_skills,
                    "candidate_experience": round(candidate_years, 1),
                    "experience_evidence": info.get("experience_evidence", "Not stated"),
                    "required_experience": round(target_years, 1),
                    "lacking_experience": lacking_experience,
                    "skill_match_pct": skill_pct,
                    "experience_match_pct": exp_pct,
                    "semantic_score": round(semantic_score, 3),
                    "semantic_pct": semantic_pct,
                    "_sem_ratio": semantic_score,
                    "_skill_ratio": skill_ratio,
                    "_exp_ratio": exp_ratio,
                    "_full_text": info.get("full_text", "") or best_excerpt,
                }
            )

        _compute_hybrid_features(
            query_text=query_text,
            candidate_rows=results,
            has_skills=bool(required_skills),
            has_exp=bool(target_years > 0),
        )

        if sort_by == "experience":
            results.sort(key=lambda x: (x["candidate_experience"], x["final_score"]), reverse=True)
        elif sort_by == "skills":
            results.sort(key=lambda x: (x["skill_match_pct"], x["final_score"]), reverse=True)
        elif sort_by == "semantic":
            results.sort(key=lambda x: (x["semantic_pct"], x["final_score"]), reverse=True)
        else:
            results.sort(key=lambda x: (x["final_score"], x["skill_match_pct"], x["candidate_experience"]), reverse=True)

        if k and k > 0:
            return results[:k]
        return results

    except Exception as e:
        return [{"error": str(e)}]
