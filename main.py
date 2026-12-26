"""
main.py — نقطة التجميع والتشغيل المركزية (Orchestrator)
=========================================================
البيئة المستهدفة: Python 3.12 | Linux Mint (X11) | PySide6 6.12.1

الهدف من هذا الملف:
- ربط الوحدات الأربع التي ستبنيها النماذج الأخرى عبر عقود (Interfaces/Signals) موحدة.
- إبقاء واجهة PySide6 على الخيط الرئيسي (Main Thread) حصراً لمنع الانهيار.
- تشغيل النموذج اللغوي (LLM)، الذاكرة (RAG)، الصوت (TTS/STT)، وخادم المزامنة (WebSocket/X11)
  في خيوط خلفية آمنة عبر Signals & Slots (QueuedConnection).

ملاحظة:
هذا الملف لا يحتوي على منطق الكلاسات الداخلية.
ضع كل ملف ناتج من البرومتات الأربعة داخل نفس المجلد بالأسماء التالية:
  1. ui_avatar.py       -> كلاس TutorAvatarWindow
  2. window_sync.py     -> كلاس LiveWorkspaceBridge
  3. audio_engine.py    -> كلاس VoiceEngine
  4. brain_memory.py    -> كلاس TutorBrain , كلاس TutorRAGMemory
"""

from __future__ import annotations

import logging
import sys
import threading
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

# ---------------------------------------------------------------------------
# استيراد الوحدات الأربع (تُبنى بالبرومتات المنفصلة)
# ---------------------------------------------------------------------------
from audio_engine import VoiceEngine
from brain_memory import TutorBrain, TutorRAGMemory
from ui_avatar import TutorAvatarWindow
from window_sync import LiveWorkspaceBridge

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(threadName)s: %(message)s",
)
logger = logging.getLogger("AITutorMain")


# ---------------------------------------------------------------------------
# عامل النموذج والذاكرة في خيط منفصل (LLM + RAG Worker)
# ---------------------------------------------------------------------------
class BrainWorker(QObject):
    """يستقبل رسائل الطالب وسياق الكود من VS Code ويرسل الرد وحالة الوجه للواجهة."""

    reply_ready = Signal(str, str, list)   # (text_reply, emotion, actions)
    speak_requested = Signal(str)          # إرسال النص إلى خيط الصوت بشكل غير متزامن
    status_changed = Signal(str)           # حالة التحميل/التفكير
    error_occurred = Signal(str)

    def __init__(self, rag: TutorRAGMemory, brain: TutorBrain) -> None:
        super().__init__()
        self.rag = rag
        self.brain = brain
        self._latest_code_context: str = ""
        self._code_lock = threading.Lock()

    @Slot(str)
    def update_code_context(self, code_snapshot: str) -> None:
        """تحديث آخر لقطة كود قادمة من VS Code عبر WebSocket."""
        with self._code_lock:
            self._latest_code_context = code_snapshot

    @Slot(str, str)
    def process_user_input(self, source: str, content: str) -> None:
        """
        source: 'chat' أو 'voice' أو 'code_hint'
        content: نص رسالة المستخدم
        """
        if not content.strip():
            return

        try:
            self.status_changed.emit("thinking")

            with self._code_lock:
                code_ctx = self._latest_code_context

            # العقل يبحث في RAG، يتخذ قرار الحفظ إن لزم، ثم يعيد رداً مهيكلاً
            response: dict[str, Any] = self.brain.respond(
                user_text=content,
                input_source=source,
                code_context=code_ctx,
                rag=self.rag,
            )

            reply_text: str = str(response.get("text", "")).strip()
            emotion: str = str(response.get("emotion", "happy"))
            actions: list[str] = list(response.get("actions", ["blink"]))

            self.reply_ready.emit(reply_text, emotion, actions)
            if reply_text:
                self.speak_requested.emit(reply_text)

        except Exception as exc:
            logger.exception("خطأ أثناء معالجة رسالة المستخدم في BrainWorker")
            self.error_occurred.emit(str(exc))
            self.status_changed.emit("sad")


# ---------------------------------------------------------------------------
# عامل الصوت (TTS + STT) في خيط منفصل
# ---------------------------------------------------------------------------
class VoiceWorker(QObject):
    """يتولى تحويل الصوت إلى نص (STT) وتحويل رد المعلم إلى صوت عربي (TTS)."""

    transcript_ready = Signal(str, str)    # ("voice", transcribed_text)
    speaking_state = Signal(bool)          # True أثناء التحدث لتحريك الفم/الانتباه
    error_occurred = Signal(str)

    def __init__(self, voice_engine: VoiceEngine) -> None:
        super().__init__()
        self.voice_engine = voice_engine

    @Slot(object)
    def transcribe_audio(self, audio_payload: Any) -> None:
        """يستلم بيانات الصوت المسجل من sounddevice ويحولها إلى نص."""
        try:
            text = self.voice_engine.speech_to_text(audio_payload)
            if text and text.strip():
                self.transcript_ready.emit("voice", text.strip())
        except Exception as exc:
            logger.exception("خطأ أثناء تحويل الصوت إلى نص")
            self.error_occurred.emit(str(exc))

    @Slot(str)
    def speak_text(self, text: str) -> None:
        """ينطق رد المعلم باللغة العربية دون تجميد الواجهة."""
        if not text.strip():
            return
        try:
            self.speaking_state.emit(True)
            self.voice_engine.text_to_speech(
                text,
                on_finished=lambda: self.speaking_state.emit(False),
            )
        except Exception as exc:
            logger.exception("خطأ أثناء توليد/تشغيل الصوت العربي")
            self.error_occurred.emit(str(exc))
            self.speaking_state.emit(False)


# ---------------------------------------------------------------------------
# عامل مزامنة VS Code وتنسيق نوافذ X11
# ---------------------------------------------------------------------------
class WorkspaceWorker(QObject):
    """يدير خادم WebSocket للتواصل مع إضافة VS Code وترتيب النوافذ على X11."""

    code_updated = Signal(str)
    connection_status = Signal(bool)
    error_occurred = Signal(str)

    def __init__(self, bridge: LiveWorkspaceBridge) -> None:
        super().__init__()
        self.bridge = bridge

    @Slot()
    def start_bridge(self) -> None:
        try:
            self.bridge.on_code_update = self.code_updated.emit
            self.bridge.on_connection_change = self.connection_status.emit
            # تشغيل خادم WebSocket أولاً ليكون جاهزاً فوراً
            self.bridge.start_server()
            # ترتيب النوافذ: المعلم 30% أعلى اليمين، VS Code 70%
            self.bridge.arrange_windows_x11()
        except Exception as exc:
            logger.exception("خطأ في خادم المزامنة WorkspaceWorker")
            self.error_occurred.emit(str(exc))

    @Slot()
    def stop_bridge(self) -> None:
        try:
            self.bridge.stop_server()
        except Exception:
            logger.exception("خطأ أثناء إيقاف خادم المزامنة")


# ---------------------------------------------------------------------------
# منسّق التطبيق الرئيسي (Application Orchestrator)
# ---------------------------------------------------------------------------
class TutorAppOrchestrator(QObject):
    """يربط الواجهة والخيوط الثلاثة ويدير الإقلاع والإغلاق النظيف."""

    stop_ws_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.app = QApplication(sys.argv)

        # 1) إنشاء الكائنات الأساسية (تعمل في خيوطها المخصصة)
        self.ui = TutorAvatarWindow()
        self.rag = TutorRAGMemory()
        self.brain = TutorBrain(model_name="qwen3:0.6b")
        self.voice_engine = VoiceEngine(whisper_model_size="tiny", lazy_load=True)
        self.bridge = LiveWorkspaceBridge(
            tutor_width_ratio=0.30,
            vscode_width_ratio=0.70,
            tutor_window_title=self.ui.windowTitle(),
        )

        # 2) ضبط موضع نافذة المعلم (30% أعلى يمين الشاشة)
        self._position_tutor_window_top_right(width_ratio=0.30)

        # 3) إنشاء الخيوط والعمّال
        self.brain_thread = QThread()
        self.brain_worker = BrainWorker(self.rag, self.brain)
        self.brain_worker.moveToThread(self.brain_thread)

        self.voice_thread = QThread()
        self.voice_worker = VoiceWorker(self.voice_engine)
        self.voice_worker.moveToThread(self.voice_thread)

        self.ws_thread = QThread()
        self.ws_worker = WorkspaceWorker(self.bridge)
        self.ws_worker.moveToThread(self.ws_thread)

        # 4) ربط الإشارات والمقابس (Signals & Slots)
        self._connect_signals()

    def _position_tutor_window_top_right(self, width_ratio: float = 0.30) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        tutor_w = int(geo.width() * width_ratio)
        tutor_h = geo.height()
        tutor_x = geo.x() + geo.width() - tutor_w
        tutor_y = geo.y()
        self.ui.setGeometry(tutor_x, tutor_y, tutor_w, tutor_h)

    def _connect_signals(self) -> None:
        # الواجهة -> العقل (مدخل نصي chat)
        self.ui.text_submitted.connect(self.brain_worker.process_user_input)

        # الواجهة -> الصوت (تسجيل صوت خام من sounddevice)
        self.ui.voice_recorded.connect(self.voice_worker.transcribe_audio)

        # الصوت -> العقل (بعد تحويل الصوت لنص)
        self.voice_worker.transcript_ready.connect(
            self.brain_worker.process_user_input
        )

        # VS Code -> العقل (لقطات الكود المباشرة)
        self.ws_worker.code_updated.connect(self.brain_worker.update_code_context)

        # حالة التفكير -> الواجهة (لتغيير تعبير الشخصية مباشرة)
        self.brain_worker.status_changed.connect(self.ui.set_emotion)

        # رد العقل -> الواجهة (على الخيط الرئيسي)
        self.brain_worker.reply_ready.connect(self._on_reply_ready)

        # رد العقل -> خيط الصوت (آمن عبر الإشارة، لا يجمّد الواجهة)
        self.brain_worker.speak_requested.connect(self.voice_worker.speak_text)

        # حالة التحدث -> الواجهة (تفاعل بصري أثناء النطق)
        self.voice_worker.speaking_state.connect(self.ui.set_speaking)

        # معالجة الأخطاء في السجل والواجهة
        self.brain_worker.error_occurred.connect(self._on_error)
        self.voice_worker.error_occurred.connect(self._on_error)
        self.ws_worker.error_occurred.connect(self._on_error)

        # تشغيل وإيقاف خادم المزامنة داخل خيطه المخصص
        self.ws_thread.started.connect(self.ws_worker.start_bridge)
        self.stop_ws_requested.connect(self.ws_worker.stop_bridge)

        # إغلاق نظيف عند إنهاء التطبيق
        self.app.aboutToQuit.connect(self.shutdown)

    @Slot(str, str, list)
    def _on_reply_ready(self, text: str, emotion: str, actions: list[str]) -> None:
        self.ui.set_emotion(emotion)
        for action in actions:
            self.ui.trigger_action(action)
        self.ui.display_reply(text)

    @Slot(str)
    def _on_error(self, message: str) -> None:
        logger.error("خطأ في النظام: %s", message)
        self.ui.show_error(message)

    def run(self) -> int:
        self.brain_thread.start()
        self.voice_thread.start()
        self.ws_thread.start()
        self.ui.show()
        return self.app.exec()

    def shutdown(self) -> None:
        logger.info("إغلاق الخيوط والخدمات بشكل آمن...")
        self.voice_engine.stop_speaking()
        self.stop_ws_requested.emit()
        self.bridge.stop_server()

        for thread in (self.ws_thread, self.voice_thread, self.brain_thread):
            if thread.isRunning():
                thread.quit()
                thread.wait(3000)


if __name__ == "__main__":
    orchestrator = TutorAppOrchestrator()
    sys.exit(orchestrator.run())