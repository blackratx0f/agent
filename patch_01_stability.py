#!/usr/bin/env python3
"""
Patch 01: إصلاح تعارض الصوت، مزامنة النطق، إغلاق الخيوط، وضبط الموارد.
- يعتمد على مطابقة الكتل والدوال (Anchor-based) لتفادي الاعتماد على أرقام الأسطر.
- ينشئ نسخة احتياطية .bak لكل ملف ويسجل الحزم المطبقة في .applied_patches.json.
"""

from __future__ import annotations

import json
import py_compile
import shutil
from datetime import datetime, timezone
from pathlib import Path

PATCH_ID = "patch_01_stability"
STATE_FILE = Path(".applied_patches.json")


def load_state() -> dict:
    if STATE_FILE.is_file():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"applied": []}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def replace_block(source: str, old_block: str, new_block: str, label: str) -> str:
    if new_block in source:
        print(f"  [تخطي] {label} مطبّق مسبقاً.")
        return source
    count = source.count(old_block)
    if count != 1:
        raise RuntimeError(f"فشل مطابقة '{label}' (عدد التطابقات={count}). لم يُعدّل الملف.")
    print(f"  [تم] {label}")
    return source.replace(old_block, new_block, 1)


def patch_audio_engine(path: Path) -> None:
    src = path.read_text(encoding="utf-8")

    # 1) إضافة مقبض مجرى إخراج خاص بـ TTS بدل sd.stop() العام
    src = replace_block(
        src,
        """        self._active_process: subprocess.Popen[bytes] | None = None
        self._active_thread: threading.Thread | None = None""",
        """        self._active_process: subprocess.Popen[bytes] | None = None
        self._active_thread: threading.Thread | None = None
        self._active_out_stream: Any | None = None""",
        "audio_engine: إضافة _active_out_stream",
    )

    # 2) إيقاف مجرى الإخراج الخاص فقط دون قطع InputStream الخاص بالميكروفون
    src = replace_block(
        src,
        """            if sd is not None:
                try:
                    sd.stop()
                except Exception:
                    pass""",
        """            out_stream = self._active_out_stream
            self._active_out_stream = None
            if out_stream is not None:
                try:
                    out_stream.abort()
                    out_stream.close()
                except Exception:
                    pass""",
        "audio_engine: عزل إيقاف مجرى TTS عن الميكروفون",
    )

    # 3) دعم callback عند انتهاء النطق الفعلي لمزامنة speaking_state
    src = replace_block(
        src,
        """    def text_to_speech(self, text: str) -> None:
        \"\"\"تحويل نص عربي إلى صوت ونطقه محليًا دون حجب الردود الجديدة.

        إذا كان هناك صوت قيد التشغيل، فسيتم إيقافه فورًا ثم بدء نطق النص الجديد.

        Args:
            text: النص العربي المراد نطقه.
        \"\"\"
        cleaned = (text or "").strip()
        if not cleaned:
            return

        # إيقاف أي نطق سابق فورًا قبل بدء الرد الجديد
        self.stop_speaking()

        # إعادة تهيئة إشارة الإيقاف للتشغيل الجديد
        self._stop_event.clear()

        thread = threading.Thread(
            target=self._speak_worker,
            args=(cleaned,),
            name="VoiceEngine-TTS",
            daemon=True,
        )
        with self._playback_lock:
            self._active_thread = thread
        thread.start()

    def _speak_worker(self, text: str) -> None:""",
        """    def text_to_speech(self, text: str, on_finished: Any | None = None) -> None:
        \"\"\"تحويل نص عربي إلى صوت ونطقه محليًا مع إشعار عند الانتهاء الفعلي.\"\"\"
        cleaned = (text or "").strip()
        if not cleaned:
            if callable(on_finished):
                on_finished()
            return

        self.stop_speaking()
        self._stop_event.clear()

        thread = threading.Thread(
            target=self._speak_worker,
            args=(cleaned, on_finished),
            name="VoiceEngine-TTS",
            daemon=True,
        )
        with self._playback_lock:
            self._active_thread = thread
        thread.start()

    def _speak_worker(self, text: str, on_finished: Any | None = None) -> None:""",
        "audio_engine: إضافة on_finished إلى text_to_speech",
    )

    src = replace_block(
        src,
        """        finally:
            if temp_wav is not None:
                self._safe_delete_file(temp_wav)""",
        """        finally:
            if temp_wav is not None:
                self._safe_delete_file(temp_wav)
            if callable(on_finished):
                try:
                    on_finished()
                except Exception:
                    pass""",
        "audio_engine: استدعاء on_finished عند انتهاء _speak_worker",
    )

    # 4) استخدام OutputStream مخصص بدل sd.play / sd.stop العام
    src = replace_block(
        src,
        """                sd.play(audio, samplerate=sample_rate, blocking=False)
                duration = audio.shape[0] / float(sample_rate)
                # انتظار قابل للمقاطعة الفورية عند وصول رد جديد
                self._stop_event.wait(timeout=duration + 0.08)
                sd.stop()
                return""",
        """                channels = audio.shape[1] if audio.ndim > 1 else 1
                pcm = audio.reshape(-1, channels)
                stream = sd.OutputStream(samplerate=sample_rate, channels=channels, dtype="float32")
                with self._playback_lock:
                    self._active_out_stream = stream
                try:
                    stream.start()
                    chunk_size = max(512, sample_rate // 10)
                    for idx in range(0, pcm.shape[0], chunk_size):
                        if self._stop_event.is_set():
                            break
                        stream.write(pcm[idx : idx + chunk_size])
                finally:
                    with self._playback_lock:
                        if self._active_out_stream is stream:
                            self._active_out_stream = None
                    try:
                        stream.stop()
                        stream.close()
                    except Exception:
                        pass
                return""",
        "audio_engine: تشغيل WAV عبر OutputStream قابل للمقاطعة",
    )

    path.write_text(src, encoding="utf-8")


def patch_brain_memory(path: Path) -> None:
    src = path.read_text(encoding="utf-8")

    # تحديد سقف للتوليد num_predict لتسريع استجابة qwen3:0.6b على CPU
    src = replace_block(
        src,
        """            "options": {
                "num_ctx": self._num_ctx,
                "temperature": 0.3,
            },""",
        """            "options": {
                "num_ctx": self._num_ctx,
                "num_predict": 384,
                "temperature": 0.3,
            },""",
        "brain_memory: إضافة num_predict=384 في Ollama",
    )

    path.write_text(src, encoding="utf-8")


def patch_main(path: Path) -> None:
    src = path.read_text(encoding="utf-8")

    # 1) مزامنة speaking_state مع انتهاء الصوت الفعلي
    src = replace_block(
        src,
        """        try:
            self.speaking_state.emit(True)
            self.voice_engine.text_to_speech(text)
        except Exception as exc:
            logger.exception("خطأ أثناء توليد/تشغيل الصوت العربي")
            self.error_occurred.emit(str(exc))
        finally:
            self.speaking_state.emit(False)""",
        """        try:
            self.speaking_state.emit(True)
            self.voice_engine.text_to_speech(
                text,
                on_finished=lambda: self.speaking_state.emit(False),
            )
        except Exception as exc:
            logger.exception("خطأ أثناء توليد/تشغيل الصوت العربي")
            self.error_occurred.emit(str(exc))
            self.speaking_state.emit(False)""",
        "main: ربط speaking_state(False) بانتهاء النطق الفعلي",
    )

    # 2) بدء WebSocket قبل ترتيب نوافذ X11 حتى لا يتأخر الربط
    src = replace_block(
        src,
        """            # ترتيب النوافذ: المعلم 30% أعلى اليمين، VS Code 70%
            self.bridge.arrange_windows_x11()
            # تشغيل خادم WebSocket (blocking داخل هذا الخيط الفرعي فقط)
            self.bridge.start_server()""",
        """            # تشغيل خادم WebSocket أولاً ليكون جاهزاً فوراً
            self.bridge.start_server()
            # ترتيب النوافذ: المعلم 30% أعلى اليمين، VS Code 70%
            self.bridge.arrange_windows_x11()""",
        "main: تشغيل WebSocket قبل arrange_windows_x11",
    )

    # 3) ضبط VoiceEngine على tiny + lazy_load لتخفيف الضغط على 8GB RAM
    src = replace_block(
        src,
        """        self.voice_engine = VoiceEngine()""",
        """        self.voice_engine = VoiceEngine(whisper_model_size="tiny", lazy_load=True)""",
        "main: ضبط VoiceEngine على tiny و lazy_load=True",
    )

    # 4) إيقاف جسر المزامنة بأمان عبر إشارة بدل استدعاء مباشر عبر الخيوط
    src = replace_block(
        src,
        """class TutorAppOrchestrator(QObject):
    \"\"\"يربط الواجهة والخيوط الثلاثة ويدير الإقلاع والإغلاق النظيف.\"\"\"

    def __init__(self) -> None:""",
        """class TutorAppOrchestrator(QObject):
    \"\"\"يربط الواجهة والخيوط الثلاثة ويدير الإقلاع والإغلاق النظيف.\"\"\"

    stop_ws_requested = Signal()

    def __init__(self) -> None:""",
        "main: إضافة إشارة stop_ws_requested",
    )

    src = replace_block(
        src,
        """        # تشغيل خادم المزامنة فور بدء خيطه
        self.ws_thread.started.connect(self.ws_worker.start_bridge)""",
        """        # تشغيل وإيقاف خادم المزامنة داخل خيطه المخصص
        self.ws_thread.started.connect(self.ws_worker.start_bridge)
        self.stop_ws_requested.connect(self.ws_worker.stop_bridge)""",
        "main: ربط stop_ws_requested مع ws_worker.stop_bridge",
    )

    src = replace_block(
        src,
        """    def shutdown(self) -> None:
        logger.info("إغلاق الخيوط والخدمات بشكل آمن...")
        self.ws_worker.stop_bridge()

        for thread in (self.ws_thread, self.voice_thread, self.brain_thread):""",
        """    def shutdown(self) -> None:
        logger.info("إغلاق الخيوط والخدمات بشكل آمن...")
        self.voice_engine.stop_speaking()
        self.stop_ws_requested.emit()
        self.bridge.stop_server()

        for thread in (self.ws_thread, self.voice_thread, self.brain_thread):""",
        "main: إغلاق آمن للصوت وجسر WebSocket في shutdown",
    )

    path.write_text(src, encoding="utf-8")


def main() -> None:
    state = load_state()
    if PATCH_ID in state.get("applied", []):
        print(f"الحزمة '{PATCH_ID}' مطبقة مسبقاً.")
        return

    targets = {
        "audio_engine.py": patch_audio_engine,
        "brain_memory.py": patch_brain_memory,
        "main.py": patch_main,
    }

    for filename in targets:
        p = Path(filename)
        if not p.is_file():
            raise FileNotFoundError(f"الملف غير موجود في المجلد الحالي: {filename}")
        shutil.copy2(p, p.with_suffix(p.suffix + ".bak"))

    for filename, patch_fn in targets.items():
        print(f"تطبيق التعديلات على {filename}...")
        patch_fn(Path(filename))
        py_compile.compile(filename, doraise=True)

    state.setdefault("applied", []).append(PATCH_ID)
    state["last_updated"] = datetime.now(timezone.utc).isoformat()
    save_state(state)
    print(f"\nتم تطبيق {PATCH_ID} بنجاح والتحقق من سلامة الصياغة.")


if __name__ == "__main__":
    main()