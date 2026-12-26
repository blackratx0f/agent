"""محرك معالجة صوتيات عربية محلي بالكامل (100% Offline TTS & STT).

يعمل هذا الملف على Linux Mint (CPU فقط) دون أي اعتماد على الإنترنت أو PySide6:
- تحويل النص إلى صوت (TTS): عبر ``piper-tts`` محليًا مع احتياطي ``espeak-ng -v ar``.
- تحويل الصوت إلى نص (STT): عبر ``faster-whisper`` بإعدادات ``cpu`` و``int8``.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - يعتمد على بيئة الصوت
    sd = None  # type: ignore[assignment]

try:
    from faster_whisper import WhisperModel
except Exception:  # pragma: no cover - يعتمد على تثبيت المكتبة
    WhisperModel = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)


DEFAULT_SAMPLE_RATE: int = 16000
DEFAULT_PIPER_MODEL_PATHS: tuple[str, ...] = (
    "models/ar_JO-kareem-medium.onnx",
    "models/ar_JO-kareem-low.onnx",
    "ar_JO-kareem-medium.onnx",
    "ar_JO-kareem-low.onnx",
)


class VoiceEngine:
    """محرك TTS وSTT عربي محلي (CPU فقط) دون أي استدعاءات سحابية.

    يتوافق تنسيق دخل ``speech_to_text`` مباشرةً مع الخرج القادم من
    ``TutorAvatarWindow.voice_recorded`` وهو قاموس:
    ``{"audio": np.ndarray, "sample_rate": int}``.
    """

    def __init__(
        self,
        *,
        whisper_model_size: str = "base",
        piper_model_path: str | Path | None = None,
        piper_executable: str = "piper",
        espeak_executable: str = "espeak-ng",
        lazy_load: bool = True,
        silence_threshold: float = 0.004,
        cpu_threads: int = 0,
    ) -> None:
        """تهيئة محرك الصوت المحلي.

        Args:
            whisper_model_size: حجم نموذج Whisper المحلي (مثل ``"tiny"``,
                ``"base"``, ``"small"``). الافتراضي ``"base"``.
            piper_model_path: المسار إلى ملف نموذج Piper (``.onnx``). إذا تُرك
                ``None`` فسيتم البحث في المسارات الافتراضية المحلية.
            piper_executable: اسم أو مسار أمر ``piper`` التنفيذي.
            espeak_executable: اسم أو مسار أمر ``espeak-ng`` الاحتياطي.
            lazy_load: عند ``True`` يُحمَّل نموذج Whisper عند أول استخدام فقط
                لتسريع بدء التشغيل؛ عند ``False`` يُحمَّل فورًا في ``__init__``.
            silence_threshold: حد طاقة الإشارة (RMS) لاعتبار التسجيل صمتًا.
            cpu_threads: عدد خيوط CPU المخصصة لـ faster-whisper (``0`` = تلقائي).
        """
        self._whisper_model_size: str = whisper_model_size
        self._piper_model_path: Path | None = self._resolve_piper_model(piper_model_path)
        self._piper_executable: str = piper_executable
        self._espeak_executable: str = espeak_executable
        self._silence_threshold: float = silence_threshold
        self._cpu_threads: int = cpu_threads

        self._whisper_model: Any | None = None
        self._whisper_lock: threading.Lock = threading.Lock()

        # قفل وأدوات إيقاف التشغيل الصوتي الحالي فورًا عند وصول رد جديد
        self._playback_lock: threading.Lock = threading.Lock()
        self._stop_event: threading.Event = threading.Event()
        self._active_process: subprocess.Popen[bytes] | None = None
        self._active_thread: threading.Thread | None = None
        self._active_out_stream: Any | None = None

        if not lazy_load:
            self._ensure_whisper_model()

    @staticmethod
    def _resolve_piper_model(explicit_path: str | Path | None) -> Path | None:
        """التحقق من مسار نموذج Piper المحلي."""
        if explicit_path is not None:
            candidate = Path(explicit_path).expanduser()
            return candidate if candidate.is_file() else None

        for raw_path in DEFAULT_PIPER_MODEL_PATHS:
            candidate = Path(raw_path).expanduser()
            if candidate.is_file():
                return candidate
        return None

    def _ensure_whisper_model(self) -> Any:
        """تحميل نموذج faster-whisper مرة واحدة فقط وبشكل آمن للخيوط."""
        if self._whisper_model is not None:
            return self._whisper_model

        with self._whisper_lock:
            if self._whisper_model is not None:
                return self._whisper_model

            if WhisperModel is None:
                raise RuntimeError(
                    "مكتبة faster-whisper غير مثبتة. ثبّتها محليًا باستخدام pip."
                )

            logger.info(
                "جاري تحميل نموذج faster-whisper المحلي (%s) على CPU (int8)...",
                self._whisper_model_size,
            )
            self._whisper_model = WhisperModel(
                self._whisper_model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=self._cpu_threads,
            )
            return self._whisper_model

    def stop_speaking(self) -> None:
        """إيقاف أي تشغيل صوتي جارٍ فورًا."""
        self._stop_event.set()
        with self._playback_lock:
            proc = self._active_process
            self._active_process = None
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass

            out_stream = self._active_out_stream
            self._active_out_stream = None
            if out_stream is not None:
                try:
                    out_stream.abort()
                    out_stream.close()
                except Exception:
                    pass

    def text_to_speech(self, text: str, on_finished: Any | None = None) -> None:
        """تحويل نص عربي إلى صوت ونطقه محليًا مع إشعار عند الانتهاء الفعلي."""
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

    def _speak_worker(self, text: str, on_finished: Any | None = None) -> None:
        """توليد ملف WAV مؤقت محليًا وتشغيله ثم حذفه بأمان."""
        temp_wav: Path | None = None
        try:
            if self._stop_event.is_set():
                return

            if self._can_use_piper():
                temp_wav = self._synthesize_with_piper(text)
                if temp_wav is not None and not self._stop_event.is_set():
                    self._play_wav_file(temp_wav)
                return

            # الاحتياطي فقط في حال عدم توفر نموذج Piper
            logger.warning(
                "تحذير: لم يُعثر على نموذج Piper العربي المحلي أو أداة '%s'. "
                "سيتم استخدام الاحتياطي 'espeak-ng -v ar'.",
                self._piper_executable,
            )
            self._speak_with_espeak(text)
        except Exception as exc:
            logger.error("تعذّر تشغيل TTS المحلي: %s", exc)
        finally:
            if temp_wav is not None:
                self._safe_delete_file(temp_wav)
            if callable(on_finished):
                try:
                    on_finished()
                except Exception:
                    pass

    def _can_use_piper(self) -> bool:
        """فحص توفر ملف نموذج Piper والأمر التنفيذي محليًا."""
        if self._piper_model_path is None or not self._piper_model_path.is_file():
            return False
        return shutil.which(self._piper_executable) is not None

    def _synthesize_with_piper(self, text: str) -> Path | None:
        """توليد ملف WAV عربي باستخدام piper-tts محليًا."""
        assert self._piper_model_path is not None

        fd, raw_path = tempfile.mkstemp(prefix="tutor_tts_", suffix=".wav")
        os.close(fd)
        wav_path = Path(raw_path)

        cmd = [
            self._piper_executable,
            "--model",
            str(self._piper_model_path),
            "--output_file",
            str(wav_path),
        ]

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            with self._playback_lock:
                self._active_process = proc

            _, stderr = proc.communicate(input=text.encode("utf-8"))
        finally:
            with self._playback_lock:
                self._active_process = None

        if self._stop_event.is_set():
            self._safe_delete_file(wav_path)
            return None

        if proc.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size == 0:
            err_msg = stderr.decode("utf-8", errors="replace").strip()
            logger.error("فشل توليد الصوت عبر Piper: %s", err_msg or f"code={proc.returncode}")
            self._safe_delete_file(wav_path)
            return None

        return wav_path

    def _play_wav_file(self, wav_path: Path) -> None:
        """تشغيل ملف WAV عبر sounddevice مع احتياطي aplay على Linux."""
        if self._stop_event.is_set():
            return

        if sd is not None:
            try:
                audio, sample_rate = self._read_wav_as_float32(wav_path)
                if audio.size == 0 or self._stop_event.is_set():
                    return

                channels = audio.shape[1] if audio.ndim > 1 else 1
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
                return
            except Exception as exc:
                logger.warning("تعذّر التشغيل عبر sounddevice (%s)، سيتم تجربة aplay.", exc)

        if self._stop_event.is_set():
            return

        aplay_bin = shutil.which("aplay")
        if aplay_bin is None:
            logger.error("لم يُعثر على sounddevice أو aplay لتشغيل ملف WAV.")
            return

        try:
            proc = subprocess.Popen(
                [aplay_bin, "-q", str(wav_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            with self._playback_lock:
                self._active_process = proc
            proc.wait()
        finally:
            with self._playback_lock:
                self._active_process = None

    def _speak_with_espeak(self, text: str) -> None:
        """تشغيل النطق الاحتياطي باستخدام espeak-ng -v ar."""
        espeak_bin = shutil.which(self._espeak_executable)
        if espeak_bin is None:
            logger.error(
                "تعذّر استخدام الاحتياطي: الأمر '%s' غير مثبت على النظام.",
                self._espeak_executable,
            )
            return

        try:
            proc = subprocess.Popen(
                [espeak_bin, "-v", "ar", text],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            with self._playback_lock:
                self._active_process = proc
            proc.wait()
        finally:
            with self._playback_lock:
                self._active_process = None

    @staticmethod
    def _read_wav_as_float32(wav_path: Path) -> tuple[np.ndarray, int]:
        """قراءة ملف WAV محلي وتحويله إلى numpy float32 ومعدل العينة."""
        with wave.open(str(wav_path), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            raw_frames = wf.readframes(wf.getnframes())

        if not raw_frames:
            return np.empty(0, dtype=np.float32), sample_rate

        if sample_width == 2:
            data = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sample_width == 4:
            data = np.frombuffer(raw_frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sample_width == 1:
            data = (np.frombuffer(raw_frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"عرض العينة غير مدعوم في ملف WAV: {sample_width} bytes")

        if channels > 1:
            data = data.reshape(-1, channels)

        return data, sample_rate

    @staticmethod
    def _safe_delete_file(path: Path) -> None:
        """حذف ملف مؤقت بأمان دون إثارة استثناءات."""
        try:
            if path.exists():
                path.unlink()
        except OSError as exc:
            logger.debug("تعذّر حذف الملف المؤقت %s: %s", path, exc)

    def speech_to_text(self, audio_payload: Any) -> str:
        """تحويل الصوت المسجل محليًا إلى نص عربي باستخدام faster-whisper.

        يقبل الدالة أحد التنسيقات التالية:
        - قاموس ``{"audio": np.ndarray, "sample_rate": int}`` (من ``TutorAvatarWindow``).
        - ثنائي ``(np.ndarray, int)``.
        - مصفوفة ``np.ndarray`` مباشرة (يفترض معدل 16000Hz).

        Args:
            audio_payload: بيانات الصوت الخام القادمة من ``sounddevice``.

        Returns:
            النص العربي المستخرج، أو سلسلة فارغة ``""`` عند الصمت أو غياب الصوت.
        """
        audio, sample_rate = self._extract_audio_payload(audio_payload)
        if audio.size == 0 or sample_rate <= 0:
            return ""

        mono = self._to_mono_float32(audio)
        if mono.size == 0:
            return ""

        # تنظيف القيم غير المنتهية (NaN / Inf)
        mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)

        # كشف الصمت لتفادي الهلوسة أو الاستهلاك غير الضروري للـ CPU
        rms = float(np.sqrt(np.mean(np.square(mono))))
        if rms < self._silence_threshold:
            logger.debug("تم تجاهل المقطع الصوتي لأنه صامت (RMS=%.6f).", rms)
            return ""

        # إعادة أخذ العينات إلى 16000Hz تلقائيًا إذا اختلف معدل العينة
        if sample_rate != DEFAULT_SAMPLE_RATE:
            mono = self._resample_audio(mono, sample_rate, DEFAULT_SAMPLE_RATE)

        if mono.size == 0:
            return ""

        try:
            model = self._ensure_whisper_model()
            segments, _info = model.transcribe(
                mono,
                language="ar",
                beam_size=1,
                vad_filter=True,
                without_timestamps=True,
            )
            text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
            return text.strip()
        except Exception as exc:
            logger.error("حدث خطأ أثناء تحويل الصوت إلى نص محليًا: %s", exc)
            return ""

    @staticmethod
    def _extract_audio_payload(audio_payload: Any) -> tuple[np.ndarray, int]:
        """استخراج مصفوفة الصوت ومعدل العينة بأمان من الحمولة الواردة."""
        if audio_payload is None:
            return np.empty(0, dtype=np.float32), DEFAULT_SAMPLE_RATE

        if isinstance(audio_payload, dict):
            raw_audio = audio_payload.get("audio")
            raw_rate = audio_payload.get("sample_rate", DEFAULT_SAMPLE_RATE)
        elif isinstance(audio_payload, (tuple, list)) and len(audio_payload) >= 2:
            raw_audio = audio_payload[0]
            raw_rate = audio_payload[1]
        else:
            raw_audio = audio_payload
            raw_rate = DEFAULT_SAMPLE_RATE

        if raw_audio is None:
            return np.empty(0, dtype=np.float32), DEFAULT_SAMPLE_RATE

        try:
            audio = np.asarray(raw_audio)
            sample_rate = int(raw_rate)
        except Exception:
            return np.empty(0, dtype=np.float32), DEFAULT_SAMPLE_RATE

        return audio, sample_rate

    @staticmethod
    def _to_mono_float32(audio: np.ndarray) -> np.ndarray:
        """تحويل مصفوفة الصوت إلى قناة واحدة (mono) بصيغة float32 في المدى [-1, 1]."""
        if audio.size == 0:
            return np.empty(0, dtype=np.float32)

        data = audio
        # تحويل الأنواع الصحيحة إلى float32 مع التطبيع
        if np.issubdtype(data.dtype, np.integer):
            info = np.iinfo(data.dtype)
            scale = float(max(abs(info.min), info.max))
            data = data.astype(np.float32) / scale
        else:
            data = data.astype(np.float32, copy=False)

        if data.ndim == 2:
            # دمج القنوات المتعددة إلى قناة أحادية
            data = data.mean(axis=1)
        elif data.ndim > 2:
            data = data.reshape(data.shape[0], -1).mean(axis=1)

        return np.clip(data, -1.0, 1.0).astype(np.float32, copy=False)

    @staticmethod
    def _resample_audio(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
        """إعادة أخذ العينات خطيًا عبر NumPy دون الحاجة لمكتبات خارجية ثقيلة."""
        if src_rate == dst_rate or audio.size == 0:
            return audio.astype(np.float32, copy=False)

        duration = audio.shape[0] / float(src_rate)
        target_length = max(1, int(round(duration * dst_rate)))
        if target_length == audio.shape[0]:
            return audio.astype(np.float32, copy=False)

        src_positions = np.linspace(0.0, float(audio.shape[0] - 1), num=audio.shape[0])
        dst_positions = np.linspace(0.0, float(audio.shape[0] - 1), num=target_length)
        resampled = np.interp(dst_positions, src_positions, audio)
        return resampled.astype(np.float32, copy=False)