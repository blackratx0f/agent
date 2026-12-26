"""واجهة مستخدم رسومية قابلة للتضمين لمدرس ذكي (AI Tutor) مبنية بـ PySide6.

توفر هذه الوحدة الكلاس ``TutorAvatarWindow(QWidget)`` المصمم للعمل على
Linux Mint (X11) مع فصل تام بين منطق الواجهة وأي منطق خلفي (LLM/RAG/STT).
تُعرض شخصية رجل وقور بعمر 54 سنة باستخدام رسم متجهي نظيف عبر ``QPainter``
دون الاعتماد على أي ملفات صور أو SVG خارجية.
"""

from __future__ import annotations

import math
import random
import threading
from typing import Final

import numpy as np
from PySide6.QtCore import (
    QPointF,
    QRectF,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - يعتمد على توفر بيئة الصوت
    sd = None  # type: ignore[assignment]


VALID_EMOTIONS: Final[frozenset[str]] = frozenset(
    {"sad", "happy", "angry", "thinking", "neutral"}
)
VALID_ACTIONS: Final[frozenset[str]] = frozenset({"blink", "laugh", "watch"})


class _AvatarCanvas(QWidget):
    """لوحة رسم متجهية داخلية (خاصة بالواجهة فقط) للشخصية المتحركة."""

    def __init__(self, show_glasses: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._show_glasses: bool = show_glasses
        self._emotion: str = "neutral"
        self._is_speaking: bool = False
        self._is_recording: bool = False

        # الزمن والحركة المستمرة
        self._elapsed: float = 0.0
        self._dt: float = 0.033  # ~30 FPS

        # حالات الحركات اللحظية (بالثواني المتبقية)
        self._blink_progress: float = -1.0  # [0..1] عند الرمش، -1 غير نشط
        self._next_auto_blink: float = random.uniform(2.8, 5.5)
        self._laugh_timer: float = 0.0
        self._watch_timer: float = 0.0

        # قيم مخمّدة للانتقال السلس بين المشاعر
        self._brow_tilt: float = 0.0
        self._brow_raise: float = 0.0
        self._brow_asym: float = 0.0
        self._mouth_curve: float = 0.15
        self._mouth_open: float = 0.0
        self._eye_narrow: float = 0.0
        self._gaze_x: float = 0.0
        self._gaze_y: float = 0.0

        self._timer: QTimer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    def set_glasses_visible(self, visible: bool) -> None:
        """إظهار أو إخفاء النظارة."""
        self._show_glasses = bool(visible)
        self.update()

    def set_emotion(self, emotion: str) -> None:
        """تعيين الحالة العاطفية المستهدفة."""
        self._emotion = emotion
        self.update()

    def set_speaking(self, is_speaking: bool) -> None:
        """تعيين حالة التحدث لتحريك الفم وإيماءة الرأس."""
        self._is_speaking = bool(is_speaking)
        self.update()

    def set_recording(self, is_recording: bool) -> None:
        """تحديث المؤشر البصري لحالة تسجيل الصوت."""
        self._is_recording = bool(is_recording)
        self.update()

    def trigger_action(self, action: str) -> None:
        """تشغيل حركة لحظية (blink, laugh, watch)."""
        if action == "blink":
            self._blink_progress = 0.0
        elif action == "laugh":
            self._laugh_timer = 1.9
        elif action == "watch":
            self._watch_timer = 2.4
        self.update()

    def _on_tick(self) -> None:
        self._elapsed += self._dt

        # الرمش التلقائي أو اللحظي
        if self._blink_progress >= 0.0:
            self._blink_progress += self._dt / 0.22
            if self._blink_progress >= 1.0:
                self._blink_progress = -1.0
        else:
            self._next_auto_blink -= self._dt
            if self._next_auto_blink <= 0.0:
                self._blink_progress = 0.0
                self._next_auto_blink = random.uniform(3.2, 6.2)

        if self._laugh_timer > 0.0:
            self._laugh_timer = max(0.0, self._laugh_timer - self._dt)
        if self._watch_timer > 0.0:
            self._watch_timer = max(0.0, self._watch_timer - self._dt)

        # أهداف الملامح وفق العاطفة
        target_brow_tilt = 0.0
        target_brow_raise = 0.0
        target_brow_asym = 0.0
        target_mouth_curve = 0.14
        target_eye_narrow = 0.0
        target_gaze_x = 0.0
        target_gaze_y = 0.0

        if self._emotion == "happy":
            target_brow_raise = -0.35
            target_mouth_curve = 0.95
            target_eye_narrow = 0.18
        elif self._emotion == "sad":
            target_brow_tilt = -0.65
            target_brow_raise = 0.15
            target_mouth_curve = -0.80
            target_eye_narrow = 0.22
            target_gaze_y = 0.25
        elif self._emotion == "angry":
            target_brow_tilt = 0.85
            target_brow_raise = 0.35
            target_mouth_curve = -0.62
            target_eye_narrow = 0.32
        elif self._emotion == "thinking":
            target_brow_raise = -0.15
            target_brow_asym = 0.85
            target_mouth_curve = -0.08
            target_gaze_x = 0.55
            target_gaze_y = -0.45

        if self._laugh_timer > 0.0:
            target_mouth_curve = 1.0
            target_eye_narrow = 0.58
            target_brow_raise = -0.45

        if self._watch_timer > 0.0:
            target_eye_narrow = 0.36
            target_brow_tilt = 0.22
            target_gaze_x = math.sin(self._elapsed * 1.4) * 0.28
            target_gaze_y = 0.05

        # تنعيم الانتقال (Lerp)
        k = 0.16
        self._brow_tilt += (target_brow_tilt - self._brow_tilt) * k
        self._brow_raise += (target_brow_raise - self._brow_raise) * k
        self._brow_asym += (target_brow_asym - self._brow_asym) * k
        self._mouth_curve += (target_mouth_curve - self._mouth_curve) * k
        self._eye_narrow += (target_eye_narrow - self._eye_narrow) * k
        self._gaze_x += (target_gaze_x - self._gaze_x) * k
        self._gaze_y += (target_gaze_y - self._gaze_y) * k

        # فتح الفم عند التحدث أو الضحك
        if self._laugh_timer > 0.0:
            target_open = 0.65 + 0.30 * abs(math.sin(self._elapsed * 14.0))
        elif self._is_speaking:
            wave = (
                0.55 * abs(math.sin(self._elapsed * 9.5))
                + 0.30 * abs(math.sin(self._elapsed * 15.3 + 0.7))
                + 0.15 * abs(math.sin(self._elapsed * 5.2))
            )
            target_open = min(1.0, max(0.08, wave))
        else:
            target_open = 0.0

        self._mouth_open += (target_open - self._mouth_open) * 0.35
        self.update()

    def _current_blink_factor(self) -> float:
        """إرجاع معامل إغلاق الجفن من 0 (مفتوح) إلى 1 (مغلق)."""
        if self._blink_progress < 0.0:
            return 0.0
        # منحنى مثلثي ناعم
        p = self._blink_progress
        return math.sin(p * math.pi)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        w = float(self.width())
        h = float(self.height())

        # 1. خلفية متدرجة هادئة واحترافية
        bg = QRadialGradient(w * 0.5, h * 0.42, max(w, h) * 0.72)
        bg.setColorAt(0.0, QColor("#243447"))
        bg.setColorAt(0.65, QColor("#18222F"))
        bg.setColorAt(1.0, QColor("#101720"))
        painter.fillRect(self.rect(), bg)

        # هالة ضوئية خلف الرأس
        glow = QRadialGradient(w * 0.5, h * 0.44, min(w, h) * 0.45)
        if self._is_recording:
            glow.setColorAt(0.0, QColor(239, 68, 68, 70))
        elif self._is_speaking:
            glow.setColorAt(0.0, QColor(56, 189, 248, 72))
        else:
            glow.setColorAt(0.0, QColor(99, 134, 173, 45))
        glow.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.fillRect(self.rect(), glow)

        # حساب المقياس والإزاحة (تنفس + ضحك + مراقبة + تحدث)
        scale = min(w / 460.0, h / 430.0)
        if self._watch_timer > 0.0:
            scale *= 1.055

        breath = math.sin(self._elapsed * 1.9) * 2.5
        laugh_bounce = (
            math.sin(self._elapsed * 18.0) * 4.5 if self._laugh_timer > 0.0 else 0.0
        )
        speak_nod = (
            math.sin(self._elapsed * 4.2) * 2.2 if self._is_speaking else 0.0
        )
        head_tilt = 0.0
        if self._emotion == "thinking":
            head_tilt = -3.8
        elif self._is_speaking:
            head_tilt = math.sin(self._elapsed * 2.4) * 1.6
        elif self._laugh_timer > 0.0:
            head_tilt = math.sin(self._elapsed * 12.0) * 2.4

        painter.save()
        painter.translate(w * 0.5, h * 0.52 + breath)
        painter.scale(scale, scale)

        # رسم الجسد والكتفين والسترة
        self._draw_shoulders_and_suit(painter, laugh_bounce * 0.45)

        # حركة الرأس
        painter.save()
        painter.translate(0.0, -32.0 + laugh_bounce + speak_nod)
        painter.rotate(head_tilt)

        self._draw_neck(painter)
        self._draw_ears(painter)
        self._draw_head(painter)
        self._draw_hair(painter)
        self._draw_beard_and_mustache(painter)
        self._draw_facial_lines(painter)
        self._draw_eyes(painter)
        self._draw_eyebrows(painter)
        self._draw_nose(painter)
        self._draw_mouth(painter)
        if self._show_glasses:
            self._draw_glasses(painter)

        painter.restore()
        painter.restore()

        # مؤشر حالة التحدث / التسجيل أعلى اللوحة
        self._draw_status_badge(painter, w)

    def _draw_shoulders_and_suit(self, p: QPainter, y_off: float) -> None:
        p.save()
        p.translate(0.0, y_off)

        # ظل السترة
        suit_path = QPainterPath()
        suit_path.moveTo(-162, 185)
        suit_path.quadTo(-148, 86, -64, 62)
        suit_path.lineTo(64, 62)
        suit_path.quadTo(148, 86, 162, 185)
        suit_path.closeSubpath()

        suit_grad = QLinearGradient(0, 58, 0, 185)
        suit_grad.setColorAt(0.0, QColor("#2B3A4D"))
        suit_grad.setColorAt(1.0, QColor("#18222F"))
        p.setPen(QPen(QColor("#111827"), 2))
        p.setBrush(suit_grad)
        p.drawPath(suit_path)

        # قميص داخلي فاتح
        shirt = QPainterPath()
        shirt.moveTo(-40, 62)
        shirt.lineTo(0, 152)
        shirt.lineTo(40, 62)
        shirt.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#E6ECF2"))
        p.drawPath(shirt)

        # ياقة القميص
        p.setBrush(QColor("#F8FAFC"))
        p.setPen(QPen(QColor("#CBD5E1"), 1.2))
        left_collar = QPainterPath()
        left_collar.moveTo(-36, 56)
        left_collar.lineTo(-4, 88)
        left_collar.lineTo(-24, 102)
        left_collar.closeSubpath()
        p.drawPath(left_collar)

        right_collar = QPainterPath()
        right_collar.moveTo(36, 56)
        right_collar.lineTo(4, 88)
        right_collar.lineTo(24, 102)
        right_collar.closeSubpath()
        p.drawPath(right_collar)

        # ربطة عنق وقورة
        p.setPen(QPen(QColor("#1E3A5F"), 1))
        tie_grad = QLinearGradient(0, 82, 0, 170)
        tie_grad.setColorAt(0.0, QColor("#2D5A88"))
        tie_grad.setColorAt(1.0, QColor("#1C3B5B"))
        p.setBrush(tie_grad)
        tie = QPainterPath()
        tie.moveTo(-9, 84)
        tie.lineTo(9, 84)
        tie.lineTo(14, 165)
        tie.lineTo(0, 180)
        tie.lineTo(-14, 165)
        tie.closeSubpath()
        p.drawPath(tie)

        # عقدة الربطة
        p.drawRoundedRect(QRectF(-10, 77, 20, 14), 4, 4)

        # طيات السترة (Lapels)
        p.setBrush(QColor("#32445A"))
        p.setPen(QPen(QColor("#1A2533"), 1.5))
        left_lapel = QPainterPath()
        left_lapel.moveTo(-38, 60)
        left_lapel.lineTo(-76, 104)
        left_lapel.lineTo(-44, 118)
        left_lapel.lineTo(-12, 164)
        left_lapel.closeSubpath()
        p.drawPath(left_lapel)

        right_lapel = QPainterPath()
        right_lapel.moveTo(38, 60)
        right_lapel.lineTo(76, 104)
        right_lapel.lineTo(44, 118)
        right_lapel.lineTo(12, 164)
        right_lapel.closeSubpath()
        p.drawPath(right_lapel)

        p.restore()

    def _draw_neck(self, p: QPainter) -> None:
        neck_grad = QLinearGradient(0, 42, 0, 102)
        neck_grad.setColorAt(0.0, QColor("#BA8868"))
        neck_grad.setColorAt(0.45, QColor("#CFA07E"))
        neck_grad.setColorAt(1.0, QColor("#C1906E"))
        p.setPen(QPen(QColor("#9A6D50"), 1.5))
        p.setBrush(neck_grad)
        p.drawRoundedRect(QRectF(-30, 44, 60, 56), 14, 14)

        # ظل الذقن على الرقبة
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(82, 48, 30, 75))
        p.drawEllipse(QRectF(-29, 50, 58, 22))

    def _draw_ears(self, p: QPainter) -> None:
        p.setPen(QPen(QColor("#A37355"), 1.8))
        p.setBrush(QColor("#D2A482"))
        p.drawEllipse(QRectF(-82, -26, 22, 42))
        p.drawEllipse(QRectF(60, -26, 22, 42))

        p.setPen(QPen(QColor("#AE7C5D"), 1.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(QRectF(-77, -18, 12, 24), 70 * 16, 200 * 16)
        p.drawArc(QRectF(65, -18, 12, 24), -90 * 16, 200 * 16)

    def _draw_head(self, p: QPainter) -> None:
        head = QPainterPath()
        head.moveTo(0, -110)
        head.cubicTo(56, -110, 74, -68, 72, -16)
        head.cubicTo(70, 32, 48, 66, 0, 74)
        head.cubicTo(-48, 66, -70, 32, -72, -16)
        head.cubicTo(-74, -68, -56, -110, 0, -110)
        head.closeSubpath()

        skin = QRadialGradient(-16, -42, 130)
        skin.setColorAt(0.0, QColor("#E4BC9E"))
        skin.setColorAt(0.65, QColor("#D5A684"))
        skin.setColorAt(1.0, QColor("#BC8968"))

        p.setPen(QPen(QColor("#9D6E52"), 2.0))
        p.setBrush(skin)
        p.drawPath(head)

    def _draw_hair(self, p: QPainter) -> None:
        # شعر رمادي/أسود (ملح وفلفل) مناسب لعمر 54 سنة
        hair = QPainterPath()
        hair.moveTo(-72, -18)
        hair.cubicTo(-78, -62, -62, -116, 0, -118)
        hair.cubicTo(62, -116, 78, -62, 72, -18)
        hair.cubicTo(68, -46, 54, -76, 22, -82)
        hair.cubicTo(-2, -88, -28, -82, -52, -70)
        hair.cubicTo(-64, -60, -68, -38, -72, -18)
        hair.closeSubpath()

        grad = QLinearGradient(0, -118, 0, -32)
        grad.setColorAt(0.0, QColor("#4A5058"))
        grad.setColorAt(0.55, QColor("#646C76"))
        grad.setColorAt(1.0, QColor("#8D959E"))
        p.setPen(QPen(QColor("#363B42"), 1.6))
        p.setBrush(grad)
        p.drawPath(hair)

        # خصلات فضية عند الصدغين
        silver_pen = QPen(QColor(214, 220, 228, 175), 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(silver_pen)
        p.drawArc(QRectF(-68, -62, 22, 46), 110 * 16, 120 * 16)
        p.drawArc(QRectF(46, -62, 22, 46), -50 * 16, 120 * 16)

        # خطوط تمشيط خفيفة
        comb_pen = QPen(QColor(200, 206, 214, 90), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(comb_pen)
        p.drawArc(QRectF(-40, -108, 72, 34), 30 * 16, 115 * 16)
        p.drawArc(QRectF(-26, -102, 68, 28), 25 * 16, 110 * 16)

    def _draw_beard_and_mustache(self, p: QPainter) -> None:
        # لحية قصيرة مهذبة بلون ملح وفلفل
        beard = QPainterPath()
        beard.moveTo(-64, 10)
        beard.cubicTo(-64, 52, -36, 76, 0, 78)
        beard.cubicTo(36, 76, 64, 52, 64, 10)
        beard.cubicTo(56, 28, 42, 40, 26, 44)
        beard.cubicTo(14, 48, -14, 48, -26, 44)
        beard.cubicTo(-42, 40, -56, 28, -64, 10)
        beard.closeSubpath()

        beard_grad = QLinearGradient(0, 12, 0, 78)
        beard_grad.setColorAt(0.0, QColor(92, 98, 106, 155))
        beard_grad.setColorAt(0.5, QColor(126, 134, 144, 185))
        beard_grad.setColorAt(1.0, QColor(168, 175, 184, 210))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(beard_grad)
        p.drawPath(beard)

        # شارب مهذب فوق الفم
        mustache = QPainterPath()
        mustache.moveTo(0, 20)
        mustache.cubicTo(-12, 16, -24, 21, -28, 28)
        mustache.cubicTo(-18, 25, -8, 26, 0, 26)
        mustache.cubicTo(8, 26, 18, 25, 28, 28)
        mustache.cubicTo(24, 21, 12, 16, 0, 20)
        mustache.closeSubpath()
        p.setBrush(QColor(110, 118, 126, 215))
        p.drawPath(mustache)

    def _draw_facial_lines(self, p: QPainter) -> None:
        # تجاعيد وقور لطيفة (الجبهة + جوانب العين + الخدين)
        line_pen = QPen(QColor(135, 92, 68, 95), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(line_pen)
        p.setBrush(Qt.BrushStyle.NoBrush)

        # الجبهة
        p.drawArc(QRectF(-34, -74, 68, 14), 15 * 16, 150 * 16)
        p.drawArc(QRectF(-26, -65, 52, 11), 15 * 16, 150 * 16)

        # خطوط الابتسامة / الوقار بجانب الأنف
        p.drawArc(QRectF(-44, 2, 20, 32), 95 * 16, 85 * 16)
        p.drawArc(QRectF(24, 2, 20, 32), 0 * 16, 85 * 16)

    def _draw_eyes(self, p: QPainter) -> None:
        blink = self._current_blink_factor()
        open_ratio = max(0.06, 1.0 - max(blink, self._eye_narrow * 0.72))

        eye_centers = [QPointF(-28, -22), QPointF(28, -22)]
        eye_w = 24.0
        eye_h = 15.0 * open_ratio

        for center in eye_centers:
            rect = QRectF(
                center.x() - eye_w * 0.5,
                center.y() - eye_h * 0.5,
                eye_w,
                eye_h,
            )

            # بياض العين
            if open_ratio > 0.16:
                p.setPen(QPen(QColor("#5C3D2E"), 1.6))
                p.setBrush(QColor("#F8FAFC"))
                p.drawEllipse(rect)

                # قص منطقة البؤبؤ داخل العين
                clip = QPainterPath()
                clip.addEllipse(rect)
                p.save()
                p.setClipPath(clip)

                gx = self._gaze_x * 4.0
                gy = self._gaze_y * 2.5
                iris_center = QPointF(center.x() + gx, center.y() + gy)

                # القزحية البنية الدافئة
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#5A3E2B"))
                p.drawEllipse(iris_center, 5.8, 5.8)

                # البؤبؤ
                p.setBrush(QColor("#111827"))
                p.drawEllipse(iris_center, 3.0, 3.0)

                # لمعة العين
                p.setBrush(QColor(255, 255, 255, 230))
                p.drawEllipse(QPointF(iris_center.x() - 1.8, iris_center.y() - 1.8), 1.4, 1.4)
                p.restore()
            else:
                # خط رمش مغلق أو ضحك
                p.setPen(QPen(QColor("#4A3124"), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                if self._laugh_timer > 0.0:
                    p.drawArc(
                        QRectF(center.x() - 12, center.y() - 4, 24, 12),
                        10 * 16,
                        160 * 16,
                    )
                else:
                    p.drawLine(
                        QPointF(center.x() - 11, center.y()),
                        QPointF(center.x() + 11, center.y()),
                    )

            # خط الجفن العلوي
            p.setPen(QPen(QColor("#3D271C"), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(
                QRectF(center.x() - eye_w * 0.52, center.y() - eye_h * 0.58, eye_w * 1.04, eye_h * 1.15),
                12 * 16,
                156 * 16,
            )

    def _draw_eyebrows(self, p: QPainter) -> None:
        pen = QPen(QColor("#4D545E"), 5.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(pen)

        # الحاجب الأيسر
        ly_base = -39.0 + self._brow_raise * 7.0 - self._brow_asym * 6.0
        tilt_px = self._brow_tilt * 7.0
        p.drawLine(
            QPointF(-42, ly_base - tilt_px * 0.5),
            QPointF(-14, ly_base + tilt_px),
        )

        # الحاجب الأيمن
        ry_base = -39.0 + self._brow_raise * 7.0 + self._brow_asym * 3.0
        p.drawLine(
            QPointF(14, ry_base + tilt_px),
            QPointF(42, ry_base - tilt_px * 0.5),
        )

    def _draw_nose(self, p: QPainter) -> None:
        p.setPen(QPen(QColor("#A37254"), 1.9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        nose = QPainterPath()
        nose.moveTo(-2, -14)
        nose.lineTo(-4, 6)
        nose.quadTo(0, 14, 7, 8)
        p.drawPath(nose)

        # ظل لطيف أسفل الأنف
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(130, 86, 62, 55))
        p.drawEllipse(QRectF(-7, 7, 14, 6))

    def _draw_mouth(self, p: QPainter) -> None:
        y_center = 35.0
        half_w = 19.0 + (4.0 if self._laugh_timer > 0.0 else 0.0)
        curve = self._mouth_curve * 12.0
        open_h = self._mouth_open * 16.0

        if open_h > 1.8:
            mouth = QPainterPath()
            mouth.moveTo(-half_w, y_center)
            mouth.quadTo(0, y_center + curve * 0.45 - open_h * 0.35, half_w, y_center)
            mouth.quadTo(0, y_center + curve * 0.9 + open_h, -half_w, y_center)
            mouth.closeSubpath()

            p.setPen(QPen(QColor("#6E3A2E"), 1.8))
            p.setBrush(QColor("#5C2124"))
            p.drawPath(mouth)

            # أسنان علوية خفيفة عند التحدث أو الضحك
            p.save()
            p.setClipPath(mouth)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#F1F5F9"))
            p.drawRect(QRectF(-half_w * 0.72, y_center - 3.0, half_w * 1.44, 6.2))
            p.setBrush(QColor("#C85A64"))
            p.drawEllipse(QRectF(-10, y_center + open_h * 0.32, 20, 12))
            p.restore()
        else:
            path = QPainterPath()
            path.moveTo(-half_w, y_center)
            path.quadTo(0, y_center + curve, half_w, y_center)
            p.setPen(QPen(QColor("#783E31"), 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)

    def _draw_glasses(self, p: QPainter) -> None:
        frame_pen = QPen(QColor("#202938"), 2.8)
        p.setPen(frame_pen)
        p.setBrush(QColor(220, 238, 255, 36))

        left_lens = QRectF(-47, -33, 38, 24)
        right_lens = QRectF(9, -33, 38, 24)
        p.drawRoundedRect(left_lens, 7, 7)
        p.drawRoundedRect(right_lens, 7, 7)

        # الجسر والأذرع
        p.drawLine(QPointF(-9, -22), QPointF(9, -22))
        p.drawLine(QPointF(-47, -23), QPointF(-67, -20))
        p.drawLine(QPointF(47, -23), QPointF(67, -20))

        # انعكاس زجاجي بسيط
        p.setPen(QPen(QColor(255, 255, 255, 95), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(-41, -28), QPointF(-33, -15))
        p.drawLine(QPointF(15, -28), QPointF(23, -15))

    def _draw_status_badge(self, p: QPainter, width: float) -> None:
        if self._is_recording:
            text = "● جاري تسجيل الصوت..."
            dot_color = QColor("#EF4444")
        elif self._is_speaking:
            text = "● يتحدث..."
            dot_color = QColor("#38BDF8")
        elif self._watch_timer > 0.0:
            text = "● يراقب بتمعن"
            dot_color = QColor("#FBBF24")
        elif self._laugh_timer > 0.0:
            text = "● يضحك"
            dot_color = QColor("#34D399")
        else:
            emotion_labels = {
                "neutral": "هادئ",
                "happy": "سعيد",
                "sad": "حزين",
                "angry": "غاضب",
                "thinking": "يفكر",
            }
            text = f"الحالة: {emotion_labels.get(self._emotion, self._emotion)}"
            dot_color = QColor("#94A3B8")

        p.save()
        badge_rect = QRectF(width - 178, 14, 164, 30)
        p.setPen(QPen(QColor(255, 255, 255, 36), 1.0))
        p.setBrush(QColor(15, 23, 42, 165))
        p.drawRoundedRect(badge_rect, 15, 15)

        p.setFont(QFont("Sans Serif", 9, QFont.Weight.DemiBold))
        p.setPen(dot_color if (self._is_recording or self._is_speaking) else QColor("#E2E8F0"))
        p.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, text)
        p.restore()


class TutorAvatarWindow(QWidget):
    """نافذة واجهة المدرس الذكي القابلة للتضمين على Linux Mint (X11).

    توفر فصلًا تامًا بين العرض والمنطق عبر الإشارات والدوال المحددة مسبقًا.

    Signals:
        text_submitted(str, str): تُرسل ``("chat", text)`` عند الضغط على زر "إرسال".
        voice_recorded(object): تُرسل قاموسًا يحتوي على الصوت الخام المسجل:
            ``{"audio": np.ndarray, "sample_rate": int}`` عند إيقاف التسجيل.
    """

    text_submitted = Signal(str, str)
    voice_recorded = Signal(object)

    def __init__(
        self,
        *,
        show_glasses: bool = True,
        sample_rate: int = 16000,
        parent: QWidget | None = None,
    ) -> None:
        """تهيئة نافذة المدرس الذكي.

        Args:
            show_glasses: إظهار النظارة على الشخصية افتراضيًا.
            sample_rate: معدل أخذ العينات لتسجيل الصوت بالهرتز.
            parent: الودجت الأب الاختياري عند التضمين داخل نافذة أخرى.
        """
        super().__init__(parent)
        self.setWindowTitle("AI Tutor")
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.resize(780, 680)
        self.setMinimumSize(480, 460)

        self._sample_rate: int = sample_rate
        self._is_recording: bool = False
        self._audio_lock: threading.Lock = threading.Lock()
        self._audio_chunks: list[np.ndarray] = []
        self._stream: object | None = None

        self._build_ui(show_glasses=show_glasses)
        self._apply_styles()

    def _build_ui(self, *, show_glasses: bool) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # المنطقة العلوية (80%): الشخصية + مساحة عرض الردود/الأخطاء
        top_container = QWidget(self)
        top_layout = QVBoxLayout(top_container)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(0)

        self._avatar_canvas = _AvatarCanvas(show_glasses=show_glasses, parent=top_container)
        top_layout.addWidget(self._avatar_canvas, stretch=1)

        self._reply_label = QLabel("", top_container)
        self._reply_label.setObjectName("replyBanner")
        self._reply_label.setWordWrap(True)
        self._reply_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._reply_label.setVisible(False)
        top_layout.addWidget(self._reply_label, stretch=0)

        self._error_label = QLabel("", top_container)
        self._error_label.setObjectName("errorBanner")
        self._error_label.setWordWrap(True)
        self._error_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._error_label.setVisible(False)
        top_layout.addWidget(self._error_label, stretch=0)

        # المنطقة السفلية (20%): إدخال النص + زر إرسال + زر تسجيل صوت
        bottom_container = QWidget(self)
        bottom_container.setObjectName("controlBar")
        bottom_layout = QHBoxLayout(bottom_container)
        bottom_layout.setContentsMargins(16, 14, 16, 14)
        bottom_layout.setSpacing(10)

        self._text_input = QLineEdit(bottom_container)
        self._text_input.setObjectName("messageInput")
        self._text_input.setPlaceholderText("اكتب سؤالك هنا...")
        self._text_input.setAcceptDrops(False)
        self._text_input.setClearButtonEnabled(True)
        self._text_input.returnPressed.connect(self._on_send_clicked)

        self._send_button = QPushButton("إرسال", bottom_container)
        self._send_button.setObjectName("sendButton")
        self._send_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._send_button.clicked.connect(self._on_send_clicked)

        self._voice_button = QPushButton("تسجيل صوت", bottom_container)
        self._voice_button.setObjectName("voiceButton")
        self._voice_button.setCheckable(True)
        self._voice_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._voice_button.clicked.connect(self._on_voice_toggled)

        bottom_layout.addWidget(self._text_input, stretch=1)
        bottom_layout.addWidget(self._send_button, stretch=0)
        bottom_layout.addWidget(self._voice_button, stretch=0)

        # نسبة 80% / 20%
        root_layout.addWidget(top_container, stretch=8)
        root_layout.addWidget(bottom_container, stretch=2)

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            TutorAvatarWindow {
                background-color: #101720;
                color: #F1F5F9;
                font-family: "Noto Sans Arabic", "DejaVu Sans", sans-serif;
            }
            #controlBar {
                background-color: #16202C;
                border-top: 1px solid #2A394A;
            }
            #messageInput {
                background-color: #0F1722;
                color: #F8FAFC;
                border: 1px solid #33465B;
                border-radius: 10px;
                padding: 10px 14px;
                font-size: 14px;
            }
            #messageInput:focus {
                border: 1px solid #38BDF8;
            }
            #sendButton {
                background-color: #0284C7;
                color: #FFFFFF;
                border: none;
                border-radius: 10px;
                padding: 10px 22px;
                font-size: 14px;
                font-weight: 600;
            }
            #sendButton:hover {
                background-color: #0369A1;
            }
            #sendButton:pressed {
                background-color: #075985;
            }
            #voiceButton {
                background-color: #273647;
                color: #F1F5F9;
                border: 1px solid #3C5068;
                border-radius: 10px;
                padding: 10px 18px;
                font-size: 14px;
                font-weight: 600;
            }
            #voiceButton:hover {
                background-color: #32455A;
            }
            #voiceButton:checked {
                background-color: #DC2626;
                border-color: #EF4444;
                color: #FFFFFF;
            }
            #replyBanner {
                background-color: rgba(15, 23, 42, 230);
                color: #E2E8F0;
                border-top: 1px solid #2D4359;
                padding: 10px 16px;
                font-size: 14px;
            }
            #errorBanner {
                background-color: rgba(127, 29, 29, 235);
                color: #FEE2E2;
                border-top: 1px solid #EF4444;
                padding: 8px 16px;
                font-size: 13px;
            }
            """
        )

    @Slot()
    def _on_send_clicked(self) -> None:
        text = self._text_input.text().strip()
        if not text:
            return
        self._error_label.setVisible(False)
        self._text_input.clear()
        self.text_submitted.emit("chat", text)

    @Slot(bool)
    def _on_voice_toggled(self, checked: bool) -> None:
        if checked:
            self._start_recording()
        else:
            self._stop_recording_and_emit()

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: object,
    ) -> None:
        del frames, time_info, status
        with self._audio_lock:
            self._audio_chunks.append(indata.copy())

    def _start_recording(self) -> None:
        if sd is None:
            self._voice_button.setChecked(False)
            self.show_error("مكتبة sounddevice غير متوفرة في البيئة الحالية.")
            return

        if self._is_recording:
            return

        self._error_label.setVisible(False)
        with self._audio_lock:
            self._audio_chunks.clear()

        try:
            stream = sd.InputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="float32",
                callback=self._audio_callback,
            )
            stream.start()
        except Exception as exc:
            self._voice_button.setChecked(False)
            self.show_error(f"تعذّر بدء تسجيل الصوت: {exc}")
            return

        self._stream = stream
        self._is_recording = True
        self._voice_button.setText("إيقاف التسجيل")
        self._avatar_canvas.set_recording(True)

    def _stop_recording_and_emit(self) -> None:
        if not self._is_recording:
            self._voice_button.setText("تسجيل صوت")
            return

        stream = self._stream
        self._stream = None
        self._is_recording = False
        self._voice_button.setText("تسجيل صوت")
        self._avatar_canvas.set_recording(False)

        if stream is not None:
            try:
                stream.stop()  # type: ignore[attr-defined]
                stream.close()  # type: ignore[attr-defined]
            except Exception as exc:
                self.show_error(f"حدث خطأ أثناء إيقاف التسجيل: {exc}")

        with self._audio_lock:
            chunks = list(self._audio_chunks)
            self._audio_chunks.clear()

        if not chunks:
            self.show_error("لم يتم التقاط أي بيانات صوتية.")
            return

        audio_data = np.concatenate(chunks, axis=0)
        payload = {
            "audio": audio_data,
            "sample_rate": self._sample_rate,
        }
        self.voice_recorded.emit(payload)

    @Slot(str)
    def set_emotion(self, emotion: str) -> None:
        """تعيين الحالة العاطفية للشخصية.

        Args:
            emotion: إحدى القيم: ``"sad"``, ``"happy"``, ``"angry"``,
                ``"thinking"``, ``"neutral"``.
        """
        normalized = emotion.strip().lower()
        if normalized not in VALID_EMOTIONS:
            self.show_error(f"حالة عاطفية غير مدعومة: {emotion}")
            return
        self._avatar_canvas.set_emotion(normalized)

    @Slot(str)
    def trigger_action(self, action: str) -> None:
        """تنفيذ حركة لحظية على الشخصية.

        Args:
            action: إحدى القيم: ``"blink"``, ``"laugh"``, ``"watch"``.
        """
        normalized = action.strip().lower()
        if normalized not in VALID_ACTIONS:
            self.show_error(f"حركة غير مدعومة: {action}")
            return
        self._avatar_canvas.trigger_action(normalized)

    @Slot(bool)
    def set_speaking(self, is_speaking: bool) -> None:
        """تشغيل أو إيقاف حركة الفم وإيماءة التحدث.

        Args:
            is_speaking: ``True`` أثناء نطق الرد، ``False`` عند التوقف.
        """
        self._avatar_canvas.set_speaking(bool(is_speaking))

    @Slot(str)
    def display_reply(self, text: str) -> None:
        """عرض نص رد المدرس في شريط العرض العلوي.

        Args:
            text: النص المراد عرضه للمستخدم.
        """
        cleaned = text.strip()
        if not cleaned:
            self._reply_label.clear()
            self._reply_label.setVisible(False)
            return
        self._error_label.setVisible(False)
        self._reply_label.setText(cleaned)
        self._reply_label.setVisible(True)

    @Slot(str)
    def show_error(self, message: str) -> None:
        """عرض رسالة خطأ واضحة للمستخدم داخل الواجهة.

        Args:
            message: نص رسالة الخطأ.
        """
        cleaned = message.strip()
        if not cleaned:
            self._error_label.clear()
            self._error_label.setVisible(False)
            return
        self._error_label.setText(f"خطأ: {cleaned}")
        self._error_label.setVisible(True)

    def set_glasses_visible(self, visible: bool) -> None:
        """إظهار أو إخفاء النظارة اختياريًا.

        Args:
            visible: ``True`` لإظهار النظارة، ``False`` لإخفائها.
        """
        self._avatar_canvas.set_glasses_visible(visible)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        """إغلاق مجرى الصوت بأمان عند إغلاق النافذة."""
        if self._stream is not None:
            try:
                self._stream.stop()  # type: ignore[attr-defined]
                self._stream.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            self._stream = None
            self._is_recording = False
        super().closeEvent(event)