"""جسر مزامنة النوافذ على Linux Mint (X11) وخادم WebSocket للقراءة المباشرة من VS Code.

يوفّر الكلاس ``LiveWorkspaceBridge``:
- ترتيب نافذة المدرس (30% يمين الشاشة) ونافذة VS Code (70% يسار الشاشة) عبر ``wmctrl`` أو ``xdotool``.
- خادم ``websockets`` محلي يعمل داخل خيط خلفي مع event loop خاص به دون حجب PySide6.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Callable

try:
    import websockets
except Exception:  # pragma: no cover - يعتمد على تثبيت المكتبة
    websockets = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


class LiveWorkspaceBridge:
    """يربط نافذة المدرس الذكي بمساحة عمل VS Code على بيئة X11."""

    def __init__(
        self,
        tutor_width_ratio: float = 0.30,
        vscode_width_ratio: float = 0.70,
        tutor_window_title: str = "AI Tutor",
        host: str = "127.0.0.1",
        port: int = 8765,
    ) -> None:
        """تهيئة جسر مزامنة النوافذ وخادم WebSocket.

        Args:
            tutor_width_ratio: نسبة عرض نافذة المدرس من الشاشة (الافتراضي 0.30).
            vscode_width_ratio: نسبة عرض نافذة VS Code من الشاشة (الافتراضي 0.70).
            tutor_window_title: عنوان نافذة المدرس كما يظهر لمدير نوافذ X11.
            host: عنوان استضافة خادم WebSocket المحلي.
            port: منفذ خادم WebSocket المحلي.
        """
        total_ratio = max(0.01, float(tutor_width_ratio) + float(vscode_width_ratio))
        self.tutor_width_ratio: float = float(tutor_width_ratio) / total_ratio
        self.vscode_width_ratio: float = float(vscode_width_ratio) / total_ratio
        self.tutor_window_title: str = tutor_window_title
        self.host: str = host
        self.port: int = int(port)

        # دوال الاستدعاء الراجِع (Callbacks) يربطها main.py
        self.on_code_update: Callable[[str], None] | None = None
        self.on_connection_change: Callable[[bool], None] | None = None

        # حالة خادم WebSocket والـ event loop الخلفي
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server_thread: threading.Thread | None = None
        self._stop_event: asyncio.Event | None = None
        self._started_event: threading.Event = threading.Event()
        self._state_lock: threading.Lock = threading.Lock()
        self._active_clients: int = 0
        self._is_running: bool = False

    # ------------------------------------------------------------------
    # تنسيق النوافذ على X11
    # ------------------------------------------------------------------
    def arrange_windows_x11(self) -> None:
        """ترتيب نافذة المدرس (30% أعلى اليمين) وVS Code (70% المتبقية) على X11.

        تفتح الدالة VS Code تلقائيًا إن لم يكن مفتوحًا، وتتعامل بأمان في حال
        عدم توفر ``wmctrl`` أو ``xdotool`` على النظام.
        """
        wmctrl_bin = shutil.which("wmctrl")
        xdotool_bin = shutil.which("xdotool")

        if wmctrl_bin is None and xdotool_bin is None:
            logger.warning(
                "لم يُعثر على wmctrl أو xdotool لترتيب نوافذ X11. "
                "يمكن تثبيتهما عبر: sudo apt install wmctrl xdotool"
            )
            return

        wa_x, wa_y, wa_w, wa_h = self._get_work_area(wmctrl_bin, xdotool_bin)
        if wa_w <= 0 or wa_h <= 0:
            logger.warning("تعذّر تحديد أبعاد الشاشة المتاحة على X11.")
            return

        vscode_w = int(round(wa_w * self.vscode_width_ratio))
        tutor_w = wa_w - vscode_w
        tutor_x = wa_x + vscode_w

        # البحث عن نافذة VS Code أو فتحها تلقائيًا إن لم تكن مفتوحة
        vscode_win_id = self._find_vscode_window(wmctrl_bin, xdotool_bin)
        if vscode_win_id is None:
            self._launch_vscode()
            for _ in range(16):
                time.sleep(0.5)
                vscode_win_id = self._find_vscode_window(wmctrl_bin, xdotool_bin)
                if vscode_win_id is not None:
                    break

        tutor_win_id = self._find_window_by_title(
            self.tutor_window_title, wmctrl_bin, xdotool_bin
        )

        # ترتيب VS Code في 70% اليسرى
        if vscode_win_id is not None:
            self._move_resize_window(
                vscode_win_id,
                x=wa_x,
                y=wa_y,
                width=vscode_w,
                height=wa_h,
                wmctrl_bin=wmctrl_bin,
                xdotool_bin=xdotool_bin,
            )
        else:
            logger.warning("لم يتم العثور على نافذة VS Code لترتيبها.")

        # ترتيب نافذة المدرس في 30% أعلى يمين الشاشة
        if tutor_win_id is not None:
            self._move_resize_window(
                tutor_win_id,
                x=tutor_x,
                y=wa_y,
                width=tutor_w,
                height=wa_h,
                wmctrl_bin=wmctrl_bin,
                xdotool_bin=xdotool_bin,
            )
        else:
            logger.warning("لم يتم العثور على نافذة المدرس (%s).", self.tutor_window_title)

    @staticmethod
    def _launch_vscode() -> None:
        """تشغيل VS Code في الخلفية إن كان أمر ``code`` متاحًا."""
        code_bin = shutil.which("code")
        if code_bin is None:
            logger.warning("أمر 'code' غير متوفر في PATH لفتح VS Code تلقائيًا.")
            return
        try:
            subprocess.Popen(
                [code_bin],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception as exc:
            logger.error("تعذّر فتح VS Code تلقائيًا: %s", exc)

    @staticmethod
    def _get_work_area(
        wmctrl_bin: str | None,
        xdotool_bin: str | None,
    ) -> tuple[int, int, int, int]:
        """استرجاع مساحة العمل المتاحة (x, y, width, height) على X11."""
        if wmctrl_bin is not None:
            try:
                out = subprocess.check_output(
                    [wmctrl_bin, "-d"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                for line in out.splitlines():
                    if " * " in line:
                        match = re.search(r"WA:\s*(\d+),(\d+)\s+(\d+)x(\d+)", line)
                        if match:
                            return (
                                int(match.group(1)),
                                int(match.group(2)),
                                int(match.group(3)),
                                int(match.group(4)),
                            )
                        dg_match = re.search(r"DG:\s*(\d+)x(\d+)", line)
                        if dg_match:
                            return 0, 0, int(dg_match.group(1)), int(dg_match.group(2))
            except Exception as exc:
                logger.debug("تعذّر قراءة مساحة العمل عبر wmctrl: %s", exc)

        if xdotool_bin is not None:
            try:
                out = subprocess.check_output(
                    [xdotool_bin, "getdisplaygeometry"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                ).strip()
                parts = out.split()
                if len(parts) == 2:
                    return 0, 0, int(parts[0]), int(parts[1])
            except Exception as exc:
                logger.debug("تعذّر قراءة أبعاد الشاشة عبر xdotool: %s", exc)

        return 0, 0, 1920, 1080

    def _find_vscode_window(
        self,
        wmctrl_bin: str | None,
        xdotool_bin: str | None,
    ) -> str | None:
        """البحث عن معرّف نافذة VS Code النشطة."""
        for candidate in ("Visual Studio Code", "Code - OSS", "VSCodium"):
            win_id = self._find_window_by_title(candidate, wmctrl_bin, xdotool_bin)
            if win_id is not None:
                return win_id
        return None

    @staticmethod
    def _find_window_by_title(
        title_fragment: str,
        wmctrl_bin: str | None,
        xdotool_bin: str | None,
    ) -> str | None:
        """البحث عن أول معرّف نافذة يطابق جزءًا من العنوان."""
        needle = title_fragment.lower()

        if wmctrl_bin is not None:
            try:
                out = subprocess.check_output(
                    [wmctrl_bin, "-l"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                for line in out.splitlines():
                    parts = line.split(None, 3)
                    if len(parts) >= 4 and needle in parts[3].lower():
                        return parts[0]
            except Exception as exc:
                logger.debug("تعذّر سرد النوافذ عبر wmctrl: %s", exc)

        if xdotool_bin is not None:
            try:
                out = subprocess.check_output(
                    [xdotool_bin, "search", "--name", title_fragment],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                ).strip()
                first = out.splitlines()[0].strip() if out else ""
                if first:
                    return first
            except Exception:
                return None

        return None

    @staticmethod
    def _move_resize_window(
        win_id: str,
        *,
        x: int,
        y: int,
        width: int,
        height: int,
        wmctrl_bin: str | None,
        xdotool_bin: str | None,
    ) -> None:
        """إلغاء التكبير ثم تحريك النافذة وتغيير حجمها بدقة على X11."""
        is_hex = win_id.lower().startswith("0x")

        if wmctrl_bin is not None and is_hex:
            try:
                # إلغاء وضع ملء الشاشة/التكبير أولًا ليقبل مدير النوافذ الأبعاد الجديدة
                subprocess.run(
                    [
                        wmctrl_bin,
                        "-i",
                        "-r",
                        win_id,
                        "-b",
                        "remove,maximized_vert,maximized_horz",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                subprocess.run(
                    [
                        wmctrl_bin,
                        "-i",
                        "-r",
                        win_id,
                        "-e",
                        f"0,{x},{y},{width},{height}",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                return
            except Exception as exc:
                logger.debug("تعذّر تحريك النافذة %s عبر wmctrl: %s", win_id, exc)

        if xdotool_bin is not None:
            try:
                dec_id = str(int(win_id, 16)) if is_hex else win_id
                subprocess.run(
                    [xdotool_bin, "windowsize", dec_id, str(width), str(height)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                subprocess.run(
                    [xdotool_bin, "windowmove", dec_id, str(x), str(y)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
            except Exception as exc:
                logger.debug("تعذّر تحريك النافذة %s عبر xdotool: %s", win_id, exc)

    # ------------------------------------------------------------------
    # خادم WebSocket للقراءة المباشرة للكود
    # ------------------------------------------------------------------
    def start_server(self) -> None:
        """تشغيل خادم WebSocket داخل خيط خلفي مع event loop خاص به."""
        with self._state_lock:
            if self._is_running:
                return
            if websockets is None:
                logger.error("مكتبة websockets غير مثبتة. ثبّتها عبر: pip install websockets")
                return
            self._is_running = True
            self._started_event.clear()

            thread = threading.Thread(
                target=self._run_server_loop,
                name="LiveWorkspaceBridge-WS",
                daemon=True,
            )
            self._server_thread = thread
            thread.start()

        self._started_event.wait(timeout=3.0)

    def stop_server(self) -> None:
        """إيقاف خادم WebSocket وإغلاق الخيط الخلفي بأمان."""
        with self._state_lock:
            if not self._is_running:
                return
            loop = self._loop
            stop_event = self._stop_event
            thread = self._server_thread
            self._is_running = False

        if loop is not None and stop_event is not None and loop.is_running():
            loop.call_soon_threadsafe(stop_event.set)

        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

        with self._state_lock:
            self._loop = None
            self._stop_event = None
            self._server_thread = None

    def _run_server_loop(self) -> None:
        """تشغيل حلقة asyncio مستقلة عن حلقة أحداث PySide6."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        stop_event = asyncio.Event()

        with self._state_lock:
            self._loop = loop
            self._stop_event = stop_event

        try:
            loop.run_until_complete(self._serve_forever(stop_event))
        except Exception as exc:
            logger.error("توقف خادم WebSocket بسبب خطأ: %s", exc)
        finally:
            with self._state_lock:
                self._is_running = False
            self._started_event.set()
            try:
                loop.close()
            except Exception:
                pass

    async def _serve_forever(self, stop_event: asyncio.Event) -> None:
        """إبقاء خادم WebSocket قيد الاستماع حتى استدعاء ``stop_server``."""
        assert websockets is not None
        async with websockets.serve(
            self._handle_client,
            self.host,
            self.port,
            max_size=2 * 1024 * 1024,
        ):
            logger.info("خادم LiveWorkspaceBridge يعمل على ws://%s:%d", self.host, self.port)
            self._started_event.set()
            await stop_event.wait()

    async def _handle_client(self, websocket: Any, *args: Any) -> None:
        """إدارة اتصال عميل إضافة VS Code واستقبال تحديثات الكود."""
        del args
        self._notify_client_connected()
        try:
            async for raw_message in websocket:
                if not isinstance(raw_message, str):
                    continue
                snapshot = self._format_code_message(raw_message)
                if snapshot and self.on_code_update is not None:
                    try:
                        self.on_code_update(snapshot)
                    except Exception as exc:
                        logger.error("خطأ في callback on_code_update: %s", exc)
        except Exception as exc:
            logger.debug("انقطع اتصال عميل VS Code: %s", exc)
        finally:
            self._notify_client_disconnected()

    def _notify_client_connected(self) -> None:
        should_notify = False
        with self._state_lock:
            self._active_clients += 1
            if self._active_clients == 1:
                should_notify = True
        if should_notify and self.on_connection_change is not None:
            try:
                self.on_connection_change(True)
            except Exception as exc:
                logger.error("خطأ في callback on_connection_change(True): %s", exc)

    def _notify_client_disconnected(self) -> None:
        should_notify = False
        with self._state_lock:
            self._active_clients = max(0, self._active_clients - 1)
            if self._active_clients == 0:
                should_notify = True
        if should_notify and self.on_connection_change is not None:
            try:
                self.on_connection_change(False)
            except Exception as exc:
                logger.error("خطأ في callback on_connection_change(False): %s", exc)

    @staticmethod
    def _format_code_message(raw_message: str) -> str:
        """تحويل رسالة JSON القادمة من VS Code إلى لقطة نصية منظمة."""
        try:
            payload = json.loads(raw_message)
        except json.JSONDecodeError:
            return raw_message.strip()

        if not isinstance(payload, dict):
            return ""

        file_name = str(
            payload.get("fileName")
            or payload.get("filename")
            or payload.get("file")
            or "unknown"
        ).strip()
        language = str(
            payload.get("language")
            or payload.get("languageId")
            or "text"
        ).strip()
        selection = str(payload.get("selection") or "").strip()
        content = str(
            payload.get("code")
            if payload.get("code") is not None
            else (payload.get("content") or "")
        )

        header = f"الملف: {file_name} | اللغة: {language}"
        if selection:
            return f"{header}\nالجزء المحدد:\n{selection}"
        if content.strip():
            return f"{header}\nالكود الحالي:\n{content}"
        return ""