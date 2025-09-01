Приложение (main.py) для проверки голосового пароля и идентификации пользователя по голосу.
Функции:
Запись аудио через PyAudio.
Распознавание текста (опционально) через whisper (ffmpeg обязателен).
Сравнение произнесённой фразы с набором допустимых вариантов пароля.
Идентификация говорящего с помощью сверточной модели (TensorFlow) по мел-спектрограммам.
GUI на PyQt5.
Основные файлы:
main.py — GUI логика, whisper - 1 этап.
model_voiced.py — подготовка данных, построение и обучение модели.
voice_model.keras — сохранённая модель (после обучения).
voice_model_classes.txt — список пользователей.
Директории: dataset/train, dataset/val, password_attempts.
Зависимости
Python 3.10+
PyQt5
numpy
librosa
tensorflow
pyaudio (запись, опционально)
openai-whisper (опционально)
ffmpeg (для whisper)

_____________________________________________________________________________________________

main.py provides a voice password checker with speaker identification.
Features:
Audio capture via PyAudio.
Optional speech-to-text via whisper (ffmpeg required).
Password phrase normalization and matching.
Speaker classification using a CNN over low-band mel spectrograms.
Desktop GUI built with PyQt5.
Key Files
main.py — GUI logic and whisper.
model_voiced.py — data prep, model build/train.
voice_model.keras — saved model.
voice_model_classes.txt — class (user) list.
Directories: dataset/train, dataset/val, password_attempts.
Dependencies
Python 3.10+
PyQt5
numpy
librosa
tensorflow
pyaudio (optional, recording)
openai-whisper (optional)
ffmpeg (for whisper)
