# main.py
import faulthandler, sys, os, wave, shutil, random, re
faulthandler.enable()
os.environ.setdefault("QT_FATAL_WARNINGS", "1")
from enum import Enum, auto
from pathlib import Path
from datetime import datetime
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QFont, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QPushButton, QLabel, QVBoxLayout,
    QHBoxLayout, QProgressBar, QFrame, QSizePolicy, QMessageBox, QSpacerItem
)

from model_voiced import (
    load_model_cached, predict_user, train_voice_model
)

try:
    import whisper
except ImportError:
    whisper = None

BASE_DATASET_DIR = Path("dataset")
TRAIN_DIR = BASE_DATASET_DIR / "train"
VAL_DIR = BASE_DATASET_DIR / "val"
ATTEMPTS_DIR = Path("password_attempts")
for p in [TRAIN_DIR, VAL_DIR, ATTEMPTS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

PASSWORD_VARIANTS = {
    "пуки каки", "пуки каки.", "пуки-каки", "пуки-каки.",
    "Пуки каки", "Пуки каки.", "Пуки-каки", "Пуки-каки."
}

def _normalize_pass(s: str) -> str:
    s = s.lower().replace('-', ' ')
    s = re.sub(r"[^\w\sа-яё]", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s

NORMALIZED_PASSWORDS = {_normalize_pass(v) for v in PASSWORD_VARIANTS}

try:
    import pyaudio
except ImportError:
    pyaudio = None


class AudioRecorder(QThread):
    finished_file = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, filename: Path, seconds_limit: float = 10.0,
                 rate=16000, channels=1, chunk=1024, parent=None):
        super().__init__(parent)
        self.filename = filename
        self.seconds_limit = seconds_limit
        self.rate = rate
        self.channels = channels
        self.chunk = chunk
        self._running = False
        self._frames = []
        self._pa = None
        self._stream = None
        self.sample_format = pyaudio.paInt16 if pyaudio else None

    def run(self):
        if not pyaudio:
            self.error.emit("PyAudio не установлен.")
            return
        try:
            self._pa = pyaudio.PyAudio()
            self._stream = self._pa.open(format=self.sample_format,
                                         channels=self.channels,
                                         rate=self.rate,
                                         input=True,
                                         frames_per_buffer=self.chunk)
            self._running = True
            max_frames = int(self.rate / self.chunk * self.seconds_limit)
            count = 0
            while self._running and count < max_frames:
                data = self._stream.read(self.chunk, exception_on_overflow=False)
                self._frames.append(data)
                count += 1
            self._stop_stream()
            self._save_wav()
            self.finished_file.emit(str(self.filename))
        except Exception as e:
            self.error.emit(str(e))
            self._stop_stream()

    def stop(self):
        self._running = False

    def _stop_stream(self):
        try:
            if self._stream:
                self._stream.stop_stream()
                self._stream.close()
        except Exception:
            pass
        if self._pa:
            try:
                self._pa.terminate()
            except Exception:
                pass

    def _save_wav(self):
        if not self._frames:
            return
        self.filename.parent.mkdir(parents=True, exist_ok=True)
        import wave
        with wave.open(str(self.filename), 'wb') as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(self._pa.get_sample_size(self.sample_format))
            wf.setframerate(self.rate)
            wf.writeframes(b''.join(self._frames))


class AppState(Enum):
    IDLE = auto()
    RECORDING = auto()
    ANALYZING = auto()


class WhisperWorker(QThread):
    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    _model = None

    def __init__(self, audio_path: Path, parent=None):
        super().__init__(parent)
        self.audio_path = audio_path

    def run(self):
        if not whisper:
            self.error.emit("Whisper не установлен.")
            return
        if not shutil.which("ffmpeg"):
            self.error.emit("ffmpeg не найден в PATH.")
            return
        for _ in range(20):
            if self.audio_path.exists() and self.audio_path.stat().st_size > 0:
                break
            QThread.msleep(50)
        if not self.audio_path.exists():
            self.error.emit(f"Аудиофайл не найден: {self.audio_path}")
            return
        try:
            if WhisperWorker._model is None:
                WhisperWorker._model = whisper.load_model("small")
            result = WhisperWorker._model.transcribe(str(self.audio_path), language="ru", fp16=False)
            self.finished.emit((result.get("text") or "").strip())
        except Exception as e:
            self.error.emit(str(e))


class PulseMicWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(80, 80)
        self._phase = 0.0
        self.active = False
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    def start(self):
        self.active = True
        self._timer.start(60)

    def stop(self):
        self.active = False
        self._phase = 0.0
        self._timer.stop()
        self.update()

    def _tick(self):
        self._phase = (self._phase + 0.05) % 1.0
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        size = min(self.width(), self.height())
        base_r = size * 0.25
        if self.active:
            pulse = base_r * (1.8 - abs(2 * self._phase - 1))
            p.setBrush(QColor(255, 80, 80, 70))
            p.setPen(Qt.NoPen)
            p.drawEllipse(self.rect().center(), int(pulse), int(pulse))
        p.setBrush(QColor(220, 0, 0) if self.active else QColor(0, 150, 0))
        p.setPen(Qt.NoPen)
        c = self.rect().center()
        p.drawEllipse(c, int(base_r), int(base_r))
        p.end()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Проверка голосового пароля")
        self.setMinimumSize(900, 520)
        self.state = AppState.IDLE

        self.record_timer = QTimer(self)
        self.record_timer.timeout.connect(self._simulate_volume)
        self.analysis_timer = QTimer(self)
        self.analysis_timer.setSingleShot(True)
        self.analysis_timer.timeout.connect(self._finish_analysis)

        self.users = [d.name for d in (TRAIN_DIR).iterdir() if d.is_dir()] or ["User1", "User2", "User3"]
        for u in self.users:
            (TRAIN_DIR / u).mkdir(parents=True, exist_ok=True)
            (VAL_DIR / u).mkdir(parents=True, exist_ok=True)
        self.user_colors = {}
        self._assign_user_colors()

        self.sample_count = 0  # теперь только счётчик попыток (не добавления)

        self.audio_thread = None
        self.last_file_path: Path | None = None
        self._whisper_worker: WhisperWorker | None = None
        self._transcribed_text: str | None = None

        central = QWidget()
        root_layout = QVBoxLayout(central)
        header = QVBoxLayout()
        self.title_label = QLabel("Проверка голосового пароля")
        self.title_label.setFont(QFont("Segoe UI", 20, QFont.Bold))
        self.status_label = QLabel("Ожидание ввода")
        self.status_label.setFont(QFont("Segoe UI", 12))
        self._set_status_color("idle")
        header.addWidget(self.title_label)
        header.addWidget(self.status_label)
        root_layout.addLayout(header)

        main_hbox = QHBoxLayout()
        left_box = QVBoxLayout()
        mic_area = QHBoxLayout()
        self.mic_pulse = PulseMicWidget()
        self.record_btn = QPushButton("Записать пароль")
        self.record_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.record_btn.setMinimumHeight(120)
        self.record_btn.setFont(QFont("Segoe UI", 18, QFont.Bold))
        self.record_btn.clicked.connect(self.toggle_recording)
        mic_area.addWidget(self.mic_pulse, 0, Qt.AlignCenter)
        mic_area.addWidget(self.record_btn, 1)
        left_box.addLayout(mic_area)

        self.volume_bar = QProgressBar()
        self.volume_bar.setRange(0, 100)
        self.volume_bar.setFormat("Уровень: %p%")
        left_box.addWidget(self.volume_bar)

        self.recognized_label = QLabel("Вы сказали: —")
        self.recognized_label.setFont(QFont("Segoe UI", 14))
        left_box.addWidget(self.recognized_label)

        self.password_match_label = QLabel("Пароль не проверен")
        self.password_match_label.setFont(QFont("Segoe UI", 16, QFont.Bold))
        left_box.addWidget(self.password_match_label)

        self.instructions_label = QLabel("")
        self.instructions_label.setWordWrap(True)
        left_box.addWidget(self.instructions_label)

        main_hbox.addLayout(left_box, 3)

        right_panel = QVBoxLayout()
        frame = QFrame()
        frame.setFrameShape(QFrame.StyledPanel)
        frame_layout = QVBoxLayout(frame)
        ident_title = QLabel("Определённый пользователь:")
        ident_title.setFont(QFont("Segoe UI", 12, QFont.Bold))
        self.user_ident_label = QLabel("—")
        self.user_ident_label.setFont(QFont("Segoe UI", 18, QFont.Bold))
        self.avatar_label = QLabel()
        self.avatar_label.setFixedSize(120, 120)
        self._update_avatar(None)
        frame_layout.addWidget(ident_title)
        frame_layout.addWidget(self.user_ident_label)
        frame_layout.addWidget(self.avatar_label, alignment=Qt.AlignCenter)
        frame_layout.addStretch(1)
        right_panel.addWidget(frame, 1)
        main_hbox.addLayout(right_panel, 1)

        root_layout.addLayout(main_hbox, 1)

        bottom = QHBoxLayout()
        self.retry_btn = QPushButton("Повторить проверку")
        self.retry_btn.clicked.connect(self.reset_to_idle)
        self.train_model_btn = QPushButton("Обучить модель голоса")
        self.train_model_btn.clicked.connect(self.do_train_voice_model)
        self.samples_label = QLabel(f"Попыток: {self.sample_count}")
        bottom.addWidget(self.retry_btn)
        bottom.addWidget(self.train_model_btn)
        bottom.addItem(QSpacerItem(30, 10, QSizePolicy.Expanding, QSizePolicy.Minimum))
        bottom.addWidget(self.samples_label)
        root_layout.addLayout(bottom)

        self.setCentralWidget(central)
        self._apply_style()

        if not pyaudio:
            self.instructions_label.setText("PyAudio не установлен — запись недоступна.")
        if not whisper:
            self.instructions_label.setText(self.instructions_label.text() + "\nWhisper не установлен.")

        self.voice_model, self.voice_classes = load_model_cached()
        if self.voice_model:
            self.instructions_label.setText(self.instructions_label.text() + "\nМодель голоса загружена.")
        else:
            self.instructions_label.setText(self.instructions_label.text() + "\nМодель голоса не найдена — обучите.")

    def _apply_style(self):
        self.setStyleSheet("""
            QWidget { background:#f5f5f5; color:#222; }
            QPushButton { background:#fff; border:2px solid #ccc; border-radius:10px; padding:14px; }
            QPushButton:hover { border-color:#999; }
            QPushButton:pressed { background:#e6e6e6; }
        """)
        self._update_record_button()

    def _set_status_color(self, mode):
        colors = {
            "idle": ("Ожидание ввода", "#c58d00"),
            "record": ("Запись идёт...", "#d93025"),
            "analyze": ("Анализ...", "#1a73e8"),
            "success": ("Успех", "#188038"),
            "fail": ("Ошибка", "#d93025"),
        }
        text, color = colors.get(mode, ("", "#444"))
        self.status_label.setText(text)
        self.status_label.setStyleSheet(f"color:{color};")

    def _update_record_button(self):
        if self.state == AppState.RECORDING:
            self.record_btn.setText("Остановить")
            self.record_btn.setEnabled(True)
            self.record_btn.setStyleSheet("background:#ff4d4d; color:#fff; border:2px solid #c40000; border-radius:14px;")
        elif self.state == AppState.ANALYZING:
            self.record_btn.setText("Анализ...")
            self.record_btn.setEnabled(False)
            self.record_btn.setStyleSheet("background:#ffd666;")
        else:
            self.record_btn.setEnabled(True)
            self.record_btn.setText("Записать пароль")
            self.record_btn.setStyleSheet("background:#4caf50; color:#fff; border:2px solid #1b5e20; border-radius:14px;")

    # ---- VOICE MODEL ----
    def do_train_voice_model(self):
        self.instructions_label.setText(self.instructions_label.text() + "\nОбучение модели...")
        try:
            self.voice_model, self.voice_classes = train_voice_model(TRAIN_DIR, VAL_DIR, epochs=12)
            self.instructions_label.setText(self.instructions_label.text() + "\nОбучение завершено.")
        except Exception as e:
            self.instructions_label.setText(self.instructions_label.text() + f"\nОшибка обучения: {e}")

    def _predict_speaker(self, audio_path: Path):
        if not self.voice_model:
            return
        try:
            user, prob = predict_user(audio_path)
            if user:
                self.user_ident_label.setText(f"{user} ({prob:.2f})")
                self._update_avatar(user)
        except Exception as e:
            self.user_ident_label.setText("Ошибка")
            self.instructions_label.setText(self.instructions_label.text() + f"\nVoiceID: {e}")

    # ---- RECORD ----
    def toggle_recording(self):
        if self.state == AppState.RECORDING:
            self.stop_recording()
        else:
            self.start_recording()

    def start_recording(self):
        if not pyaudio:
            self.instructions_label.setText("Нет PyAudio.")
            return
        if self.state == AppState.ANALYZING:
            return
        target_dir = ATTEMPTS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        fname = datetime.now().strftime("%Y%m%d_%H%M%S") + ".wav"
        filepath = target_dir / fname
        self.last_file_path = filepath
        self.audio_thread = AudioRecorder(filepath, seconds_limit=8.0)
        self.audio_thread.finished_file.connect(self._on_audio_saved)
        self.audio_thread.error.connect(self._on_audio_error)
        self.audio_thread.start()
        self.state = AppState.RECORDING
        self.volume_bar.setValue(0)
        self.recognized_label.setText("Вы сказали: —")
        self.password_match_label.setText("Проверка...")
        self.password_match_label.setStyleSheet("color:#c58d00;")
        self._set_status_color("record")
        self._update_record_button()
        self.mic_pulse.start()
        self.record_timer.start(120)
        self.instructions_label.setText(f"Запись... файл: {filepath}")

    def stop_recording(self):
        if self.state != AppState.RECORDING:
            return
        if self.audio_thread and self.audio_thread.isRunning():
            self.audio_thread.stop()
        self.mic_pulse.stop()
        self.record_timer.stop()
        self.state = AppState.ANALYZING
        self._set_status_color("analyze")
        self._update_record_button()
        self.analysis_timer.start(800)

    def _simulate_volume(self):
        self.volume_bar.setValue(random.randint(10, 95))

    def _on_audio_saved(self, path_str: str):
        self.instructions_label.setText(f"Файл сохранён: {path_str}")
        path = Path(path_str)
        if self.state in (AppState.ANALYZING, AppState.IDLE, AppState.RECORDING):
            self._start_transcription(path)
            self._predict_speaker(path)

    def _start_transcription(self, audio_path: Path):
        if not whisper:
            return
        if self._whisper_worker and self._whisper_worker.isRunning():
            return
        if not audio_path.exists():
            QTimer.singleShot(150, lambda p=audio_path: self._start_transcription(p))
            return
        self._transcribed_text = None
        self.recognized_label.setText("Распознавание...")
        self._whisper_worker = WhisperWorker(audio_path)
        self._whisper_worker.finished.connect(self._on_transcribed)
        self._whisper_worker.error.connect(self._on_transcribe_error)
        self._whisper_worker.start()

    def _on_transcribed(self, text: str):
        self._transcribed_text = text
        self.recognized_label.setText(f"Вы сказали: {text if text else '—'}")
        self._evaluate_password()
        if self.state == AppState.ANALYZING:
            self.state = AppState.IDLE
            self._update_record_button()
            if self._transcribed_text == "":
                self.instructions_label.setText(self.instructions_label.text() + "\nНет распознанного текста.")

    def _on_audio_error(self, msg: str):
        self.instructions_label.setText(f"Ошибка записи: {msg}")
        self.state = AppState.IDLE
        self.mic_pulse.stop()
        self.record_timer.stop()
        self._set_status_color("fail")
        self._update_record_button()

    def _on_transcribe_error(self, msg: str):
        self.recognized_label.setText("Ошибка распознавания")
        self.instructions_label.setText(self.instructions_label.text() + f"\nWhisper: {msg}")
        if self.state == AppState.ANALYZING:
            self.state = AppState.IDLE
            self._update_record_button()

    def _evaluate_password(self):
        if self._transcribed_text is None:
            return
        norm = _normalize_pass(self._transcribed_text)
        if norm in NORMALIZED_PASSWORDS:
            self.password_match_label.setText("Пароль верный")
            self.password_match_label.setStyleSheet("color:#188038;")
            self._set_status_color("success")
        else:
            self.password_match_label.setText("Пароль неверный")
            self.password_match_label.setStyleSheet("color:#d93025;")
            self._set_status_color("fail")

    def _finish_analysis(self):
        if self._transcribed_text is None:
            if whisper is None:
                self.recognized_label.setText("Распознавание недоступно")
                self.password_match_label.setText("Пароль не проверен")
                self.password_match_label.setStyleSheet("color:#c58d00;")
            else:
                self.analysis_timer.start(400)
                return
        if self.state == AppState.ANALYZING:
            self.state = AppState.IDLE
            self._update_record_button()

    def reset_to_idle(self):
        if self.state == AppState.RECORDING:
            self.stop_recording()
        self.state = AppState.IDLE
        self._set_status_color("idle")
        self.recognized_label.setText("Вы сказали: —")
        self.password_match_label.setText("Пароль не проверен")
        self.password_match_label.setStyleSheet("color:#c58d00;")
        self.user_ident_label.setText("—")
        self._update_avatar(None)
        self.instructions_label.setText("")
        self._update_record_button()
        self._transcribed_text = None

    def _assign_user_colors(self):
        base_colors = [
            "#FF7043", "#29B6F6", "#66BB6A", "#AB47BC",
            "#FFA726", "#26A69A", "#8D6E63", "#5C6BC0"
        ]
        for i, u in enumerate(self.users):
            if u not in self.user_colors:
                self.user_colors[u] = QColor(base_colors[i % len(base_colors)])

    def _update_avatar(self, user):
        pix = QPixmap(120, 120)
        pix.fill(Qt.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing)
        if user is None:
            p.setBrush(QColor("#bbbbbb"))
            txt = "?"
        else:
            p.setBrush(self.user_colors[user])
            txt = user.replace("User", "")
        p.setPen(Qt.NoPen)
        p.drawEllipse(0, 0, 120, 120)
        p.setPen(Qt.white)
        font = QFont("Segoe UI", 32, QFont.Bold)
        p.setFont(font)
        p.drawText(pix.rect(), Qt.AlignCenter, txt)
        p.end()
        self.avatar_label.setPixmap(pix)

    def closeEvent(self, event):
        if self.state == AppState.RECORDING:
            if QMessageBox.question(self, "Выход", "Идёт запись. Выйти?") != QMessageBox.Yes:
                event.ignore()
                return
        if self.audio_thread and self.audio_thread.isRunning():
            self.audio_thread.stop()
            self.audio_thread.wait(800)
        if self._whisper_worker and self._whisper_worker.isRunning():
            self._whisper_worker.terminate()
        event.accept()


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()