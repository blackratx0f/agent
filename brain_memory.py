"""وحدة الذكاء المحلي والذاكرة الدلالية (Local LLM & RAG) للمدرس الذكي.

تعمل محليًا بالكامل على Linux Mint (CPU فقط) دون أي اعتماد على PySide6 أو السحابة:
1. ``TutorRAGMemory``: ذاكرة مزدوجة (مصادر دراسة PDF/MD/TXT + ذاكرة الطالب الشخصية)
   مبنية على ChromaDB ونموذج التضمين العربي ``intfloat/multilingual-e5-small`` على CPU.
2. ``TutorBrain``: واجهة استدعاء نموذج ``qwen3:0.6b`` المحلي عبر Ollama مع
   ``num_ctx=2048`` ومحلل JSON آمن مهيأ للنماذج الصغيرة.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

try:
    import chromadb
except Exception:  # pragma: no cover - يعتمد على تثبيت المكتبة
    chromadb = None  # type: ignore[assignment]

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - يعتمد على تثبيت المكتبة
    SentenceTransformer = None  # type: ignore[assignment,misc]

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover - يعتمد على تثبيت المكتبة
    PdfReader = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL: Final[str] = "intfloat/multilingual-e5-small"
VALID_EMOTIONS: Final[frozenset[str]] = frozenset(
    {"sad", "happy", "angry", "thinking", "neutral"}
)
VALID_ACTIONS: Final[frozenset[str]] = frozenset({"blink", "laugh", "watch"})
_THINK_BLOCK_RE: Final[re.Pattern[str]] = re.compile(
    r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE
)
_CODE_FENCE_RE: Final[re.Pattern[str]] = re.compile(
    r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE
)
_TRAILING_COMMA_RE: Final[re.Pattern[str]] = re.compile(r",\s*([}\]])")


class TutorRAGMemory:
    """ذاكرة متجهية محلية تجمع مصادر الدراسة وذاكرة تقدم الطالب."""

    def __init__(
        self,
        *,
        persist_dir: str | Path = "data/tutor_chroma",
        collection_name: str = "tutor_memory",
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str = "cpu",
        chunk_size: int = 650,
        chunk_overlap: int = 100,
    ) -> None:
        """تهيئة قاعدة المتجهات المحلية ونموذج التضمين العربي.

        Args:
            persist_dir: مجلد حفظ قاعدة بيانات ChromaDB محليًا.
            collection_name: اسم المجموعة داخل ChromaDB.
            embedding_model_name: اسم نموذج التضمين (الافتراضي
                ``intfloat/multilingual-e5-small``).
            device: جهاز التشغيل لنموذج التضمين (``"cpu"``).
            chunk_size: الحد الأقصى لعدد الأحرف في كل قطعة نصية.
            chunk_overlap: مقدار التداخل بين القطع النصية المتتالية.
        """
        self._persist_dir: Path = Path(persist_dir).expanduser()
        self._collection_name: str = collection_name
        self._embedding_model_name: str = embedding_model_name
        self._device: str = device
        self._chunk_size: int = max(150, chunk_size)
        self._chunk_overlap: int = max(0, min(chunk_overlap, self._chunk_size // 2))

        self._lock: threading.Lock = threading.Lock()
        self._embedder: Any | None = None
        self._collection: Any | None = None

    def _ensure_embedder(self) -> Any:
        """تحميل نموذج التضمين العربي مرة واحدة على CPU."""
        if self._embedder is not None:
            return self._embedder

        with self._lock:
            if self._embedder is not None:
                return self._embedder

            if SentenceTransformer is None:
                raise RuntimeError(
                    "مكتبة sentence-transformers غير مثبتة. "
                    "ثبّتها لتشغيل intfloat/multilingual-e5-small محليًا."
                )

            logger.info(
                "جاري تحميل نموذج التضمين المحلي %s على %s...",
                self._embedding_model_name,
                self._device,
            )
            self._embedder = SentenceTransformer(
                self._embedding_model_name,
                device=self._device,
            )
            return self._embedder

    def _ensure_collection(self) -> Any:
        """فتح أو إنشاء مجموعة ChromaDB المحلية."""
        if self._collection is not None:
            return self._collection

        with self._lock:
            if self._collection is not None:
                return self._collection

            if chromadb is None:
                raise RuntimeError(
                    "مكتبة chromadb غير مثبتة. ثبّتها لتخزين ذاكرة RAG محليًا."
                )

            self._persist_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self._persist_dir))
            self._collection = client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            return self._collection

    def _embed_passages(self, texts: list[str]) -> list[list[float]]:
        """تضمين المقاطع باستخدام البادئة القياسية لنموذج E5."""
        model = self._ensure_embedder()
        prefixed = [f"passage: {t}" for t in texts]
        vectors = model.encode(prefixed, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    def _embed_query(self, query: str) -> list[float]:
        """تضمين الاستعلام باستخدام البادئة القياسية لنموذج E5."""
        model = self._ensure_embedder()
        vector = model.encode(
            [f"query: {query}"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector[0].tolist()

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        """البحث الدلالي في مصادر الدراسة وذاكرة الطالب.

        Args:
            query: نص السؤال أو وصف السياق البرمجي.
            top_k: عدد النتائج الأعلى المطلوب إرجاعها.

        Returns:
            قائمة قواميس، كل قاموس يحتوي على ``text`` و``category``
            و``metadata`` و``score``.
        """
        cleaned = (query or "").strip()
        if not cleaned or top_k <= 0:
            return []

        try:
            collection = self._ensure_collection()
            total = collection.count()
            if total == 0:
                return []

            n_results = min(top_k, total)
            query_vec = self._embed_query(cleaned)
            raw = collection.query(
                query_embeddings=[query_vec],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.error("تعذّر البحث في TutorRAGMemory: %s", exc)
            return []

        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: list[dict] = []
        for doc, meta, dist in zip(docs, metas, dists):
            safe_meta = dict(meta) if isinstance(meta, dict) else {}
            score = max(0.0, 1.0 - float(dist)) if dist is not None else 0.0
            results.append(
                {
                    "text": str(doc),
                    "category": str(safe_meta.get("category", "general")),
                    "metadata": safe_meta,
                    "score": round(score, 4),
                }
            )
        return results

    def save_memory(
        self,
        data: str,
        category: str = "student_progress",
        metadata: dict | None = None,
    ) -> None:
        """حفظ معلومة شخصية عن الطالب أو ملاحظة تعليمية في الذاكرة.

        Args:
            data: النص المراد حفظه (مثل مستوى الطالب أو خطأ متكرر).
            category: تصنيف المعلومة (الافتراضي ``"student_progress"``).
            metadata: بيانات وصفية إضافية اختيارية.
        """
        cleaned = (data or "").strip()
        if not cleaned:
            return

        try:
            collection = self._ensure_collection()
            embedding = self._embed_passages([cleaned])[0]

            merged_meta: dict[str, Any] = {
                "category": str(category or "student_progress"),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            if metadata:
                for key, value in metadata.items():
                    if isinstance(value, (str, int, float, bool)):
                        merged_meta[str(key)] = value
                    else:
                        merged_meta[str(key)] = str(value)

            doc_id = f"mem_{uuid.uuid4().hex}"
            collection.add(
                ids=[doc_id],
                documents=[cleaned],
                embeddings=[embedding],
                metadatas=[merged_meta],
            )
        except Exception as exc:
            logger.error("تعذّر حفظ المعلومة في TutorRAGMemory: %s", exc)

    def ingest_source_file(self, file_path: str) -> int:
        """استيراد ملف دراسة (PDF / Markdown / TXT) وتقطيعه وتخزينه متجهيًا.

        Args:
            file_path: المسار المحلي للملف.

        Returns:
            عدد المقاطع النصية التي تم حفظها فعليًا داخل قاعدة المتجهات.
        """
        path = Path(file_path).expanduser()
        if not path.is_file():
            logger.warning("الملف غير موجود: %s", path)
            return 0

        text = self._read_source_text(path)
        if not text.strip():
            logger.warning("الملف فارغ أو تعذّر استخراج النص منه: %s", path)
            return 0

        chunks = self._split_into_chunks(text)
        if not chunks:
            return 0

        try:
            collection = self._ensure_collection()
            embeddings = self._embed_passages(chunks)
            file_hash = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:12]
            now_iso = datetime.now(timezone.utc).isoformat()

            ids: list[str] = []
            metadatas: list[dict[str, Any]] = []
            for idx, _chunk in enumerate(chunks):
                ids.append(f"src_{file_hash}_{idx}")
                metadatas.append(
                    {
                        "category": "study_source",
                        "source_file": path.name,
                        "source_path": str(path.resolve()),
                        "chunk_index": idx,
                        "timestamp": now_iso,
                    }
                )

            collection.upsert(
                ids=ids,
                documents=chunks,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            return len(chunks)
        except Exception as exc:
            logger.error("تعذّر استيراد الملف %s إلى RAG: %s", path, exc)
            return 0

    @staticmethod
    def _read_source_text(path: Path) -> str:
        """قراءة نص ملف TXT أو Markdown أو PDF."""
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md", ".markdown"}:
            return path.read_text(encoding="utf-8", errors="replace")

        if suffix == ".pdf":
            if PdfReader is None:
                logger.error("مكتبة pypdf غير مثبتة لقراءة ملفات PDF.")
                return ""
            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(pages)

        logger.warning("صيغة ملف غير مدعومة حاليًا: %s (المدعوم: PDF/MD/TXT)", suffix)
        return ""

    def _split_into_chunks(self, text: str) -> list[str]:
        """تقطيع النص إلى فقرات متداخلة مناسبة للبحث الدلالي."""
        normalized = re.sub(r"\r\n?", "\n", text).strip()
        if not normalized:
            return []

        chunks: list[str] = []
        start = 0
        length = len(normalized)
        while start < length:
            end = min(length, start + self._chunk_size)
            if end < length:
                split_at = normalized.rfind("\n", start, end)
                if split_at <= start + self._chunk_size // 3:
                    split_at = normalized.rfind(" ", start, end)
                if split_at > start + self._chunk_size // 3:
                    end = split_at

            chunk = normalized[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= length:
                break
            start = max(end - self._chunk_overlap, start + 1)

        return chunks


class TutorBrain:
    """عقل المدرس الذكي المتصل بنموذج ``qwen3:0.6b`` محليًا عبر Ollama."""

    def __init__(
        self,
        model_name: str = "qwen3:0.6b",
        *,
        ollama_host: str = "http://127.0.0.1:11434",
        num_ctx: int = 2048,
        timeout: float = 120.0,
    ) -> None:
        """تهيئة عقل المدرس الذكي.

        Args:
            model_name: اسم النموذج داخل Ollama (الافتراضي ``"qwen3:0.6b"``).
            ollama_host: عنوان خادم Ollama المحلي.
            num_ctx: حجم نافذة السياق (الافتراضي ``2048`` لتسريع CPU وتقليل استهلاك RAM).
            timeout: مهلة انتظار الرد بالثواني.
        """
        self.model_name: str = model_name
        self._ollama_host: str = ollama_host.rstrip("/")
        self._num_ctx: int = int(num_ctx)
        self._timeout: float = float(timeout)

    def respond(
        self,
        user_text: str,
        input_source: str,
        code_context: str,
        rag: TutorRAGMemory,
    ) -> dict:
        """توليد رد تعليمي مهيكل (JSON) مع استرجاع الذاكرة وحفظ الملاحظات المهمة.

        Args:
            user_text: سؤال أو رسالة الطالب.
            input_source: مصدر الإدخال (مثل ``"chat"`` أو ``"voice"``).
            code_context: مقتطف الكود الحالي من VS Code (إن وجد).
            rag: كائن ``TutorRAGMemory`` للاسترجاع والحفظ التلقائي.

        Returns:
            قاموس نظيف يحتوي على المفاتيح:
            ``text``, ``emotion``, ``actions``, ``save_to_memory``.
        """
        cleaned_user_text = (user_text or "").strip()
        cleaned_code = (code_context or "").strip()

        if not cleaned_user_text and not cleaned_code:
            return self._default_response(
                "أهلًا بك يا بني، اكتب سؤالك أو شاركني الكود الذي تعمل عليه وسأساعدك خطوة بخطوة.",
                emotion="neutral",
                actions=["blink"],
            )

        # 1) استعلام الذاكرة ومصادر الدراسة
        rag_query = cleaned_user_text
        if cleaned_code:
            rag_query = f"{cleaned_user_text}\n{cleaned_code[:300]}".strip()

        memory_items = rag.search(rag_query, top_k=4) if rag is not None else []

        # 2) بناء الـ Prompt المقتضب والمناسب لنافذة num_ctx=2048
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(
            user_text=cleaned_user_text,
            input_source=input_source,
            code_context=cleaned_code,
            memory_items=memory_items,
        )

        # 3) استدعاء Ollama المحلي وتحليل JSON بأمان
        raw_output = self._call_ollama_chat(system_prompt, user_prompt)
        parsed = self._parse_and_sanitize_response(raw_output)

        # 4) حفظ المعلومة المهمة تلقائيًا في ذاكرة الطالب
        note_to_save = parsed.get("save_to_memory")
        if rag is not None and isinstance(note_to_save, str) and note_to_save.strip():
            rag.save_memory(
                note_to_save.strip(),
                category="student_progress",
                metadata={"source": input_source or "chat"},
            )

        return parsed

    @staticmethod
    def _build_system_prompt() -> str:
        """تعريف شخصية المدرس وصيغة JSON الإلزامية."""
        return (
            "أنت مدرس برمجة وعلوم حاسوب خبير عمرك 54 سنة، هادئ ووقور ومشجع، "
            "تشرح بالعربية الواضحة بأسلوب تلميذ وأستاذ، وتفضّل التلميحات الذكية "
            "على إعطاء الحل الكامل فورًا عند وجود كود.\n"
            "أرجع JSON صالح فقط دون أي نص خارجه وبهذا الشكل الحرفي:\n"
            "{\n"
            '  "text": "الرد التعليمي أو التلميح بالعربية",\n'
            '  "emotion": "happy | sad | angry | thinking | neutral",\n'
            '  "actions": ["blink"],\n'
            '  "save_to_memory": "نص معلومة مهمة عن مستوى الطالب أو null"\n'
            "}\n"
            "القيم المسموحة لـ emotion هي فقط: happy, sad, angry, thinking, neutral.\n"
            "القيم المسموحة داخل actions هي فقط: blink, laugh, watch."
        )

    @staticmethod
    def _build_user_prompt(
        *,
        user_text: str,
        input_source: str,
        code_context: str,
        memory_items: list[dict],
    ) -> str:
        """تجميع نتائج الذاكرة وسياق الكود وسؤال الطالب بحجم مقتضب."""
        parts: list[str] = []

        if memory_items:
            mem_lines: list[str] = []
            for item in memory_items:
                cat = item.get("category", "general")
                snippet = str(item.get("text", "")).strip()[:280]
                if snippet:
                    mem_lines.append(f"- [{cat}] {snippet}")
            if mem_lines:
                parts.append("نتائج الذاكرة ومصادر الدراسة:\n" + "\n".join(mem_lines))

        if code_context:
            parts.append(f"سياق الكود الحالي من VS Code:\n```\n{code_context[:900]}\n```")

        source_tag = "صوت" if input_source == "voice" else "نص"
        parts.append(f"رسالة الطالب ({source_tag}): {user_text or 'انظر إلى الكود أعلاه'}")
        parts.append("أجب الآن بكائن JSON فقط.")

        return "\n\n".join(parts)

    def _call_ollama_chat(self, system_prompt: str, user_prompt: str) -> str:
        """استدعاء خادم Ollama المحلي عبر HTTP دون مكتبات سحابية."""
        url = f"{self._ollama_host}/api/chat"
        payload = {
            "model": self.model_name,
            "stream": False,
            "format": "json",
            "options": {
                "num_ctx": self._num_ctx,
                "num_predict": 384,
                "temperature": 0.3,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as resp:
                raw_bytes = resp.read()
            data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            message = data.get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                return content
            return str(data.get("response") or "")
        except urllib.error.URLError as exc:
            logger.error("تعذّر الاتصال بـ Ollama المحلي (%s): %s", self._ollama_host, exc)
            return ""
        except Exception as exc:
            logger.error("حدث خطأ أثناء استدعاء النموذج المحلي %s: %s", self.model_name, exc)
            return ""

    def _parse_and_sanitize_response(self, raw_text: str) -> dict:
        """تحليل مخرجات النموذج الصغير (0.6B) بأمان وإرجاع dict منظم."""
        cleaned = _THINK_BLOCK_RE.sub("", raw_text or "").strip()
        if not cleaned:
            return self._default_response(
                "عذرًا، لم أتمكن من الوصول إلى النموذج المحلي حاليًا. تأكد من تشغيل Ollama والمحاولة مرة أخرى.",
                emotion="thinking",
                actions=["blink"],
            )

        parsed_obj = self._try_extract_json_dict(cleaned)
        if parsed_obj is None:
            # Fallback آمن: عرض النص مباشرةً دون كسر التطبيق
            plain = re.sub(r"```.*?```", "", cleaned, flags=re.DOTALL).strip()
            if len(plain) > 600:
                plain = plain[:600].rstrip() + "..."
            return self._default_response(
                plain or "دعنا نراجع سؤالك خطوة بخطوة، هل يمكنك توضيح الجزء الأصعب؟",
                emotion="thinking",
                actions=["blink"],
            )

        # تنظيف الحقل text
        text_val = parsed_obj.get("text")
        if not isinstance(text_val, str) or not text_val.strip():
            text_val = "أحسنت في سؤالك. حاول تقسيم المشكلة إلى خطوات صغيرة وأخبرني ماذا يظهر لديك."
        else:
            text_val = text_val.strip()

        # تنظيف الحقل emotion
        raw_emotion = str(parsed_obj.get("emotion", "neutral")).strip().lower()
        emotion = raw_emotion if raw_emotion in VALID_EMOTIONS else "neutral"

        # تنظيف الحقل actions
        raw_actions = parsed_obj.get("actions", [])
        actions: list[str] = []
        if isinstance(raw_actions, str):
            raw_actions = [raw_actions]
        if isinstance(raw_actions, list):
            for act in raw_actions:
                norm_act = str(act).strip().lower()
                if norm_act in VALID_ACTIONS and norm_act not in actions:
                    actions.append(norm_act)
        if not actions:
            actions = ["blink"]

        # تنظيف الحقل save_to_memory
        raw_mem = parsed_obj.get("save_to_memory")
        save_to_memory: str | None = None
        if isinstance(raw_mem, str):
            mem_clean = raw_mem.strip()
            if mem_clean and mem_clean.lower() not in {"null", "none", "n/a", "لا يوجد"}:
                save_to_memory = mem_clean

        return {
            "text": text_val,
            "emotion": emotion,
            "actions": actions,
            "save_to_memory": save_to_memory,
        }

    @staticmethod
    def _try_extract_json_dict(text: str) -> dict[str, Any] | None:
        """محاولات متدرجة لاستخراج JSON صالح من خرج النموذج الصغير."""
        candidates: list[str] = [text]

        for match in _CODE_FENCE_RE.finditer(text):
            candidates.append(match.group(1).strip())

        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidates.append(text[first_brace : last_brace + 1])

        for candidate in candidates:
            if not candidate:
                continue
            fixed = _TRAILING_COMMA_RE.sub(r"\1", candidate)
            try:
                obj = json.loads(fixed)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue

        return None

    @staticmethod
    def _default_response(
        text: str,
        *,
        emotion: str = "neutral",
        actions: list[str] | None = None,
        save_to_memory: str | None = None,
    ) -> dict:
        """بناء استجابة احتياطية مضمونة الهيكل."""
        return {
            "text": text,
            "emotion": emotion if emotion in VALID_EMOTIONS else "neutral",
            "actions": actions if actions is not None else ["blink"],
            "save_to_memory": save_to_memory,
        }