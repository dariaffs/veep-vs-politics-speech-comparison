import re
import pandas as pd
from pathlib import Path

# Паттерн для строк, начинающихся с имени спикера в формате GPO:
# "    Mr. Walsh. I would like to..." или "    The Chairman. Thank you."
_SPEAKER_LINE = re.compile(
    r'^\s{0,8}'
    r'((?:Mr\.|Ms\.|Mrs\.|Dr\.|Senator|Representative|Chairman|Chairwoman)\s+[A-Za-z][A-Za-z\-]+|The\s+Chair(?:man|woman)?)'
    r'\.\s+(.*)'
)

# Минимальная и максимальная длина реплики в символах
MIN_CHARS = 30
MAX_CHARS = 1500

# Паттерн для шумовых строк: HTML-теги, графика, номера страниц
_NOISE_LINE = re.compile(r'<[^>]+>|\[GRAPHIC\]|\[TIFF OMITTED\]|^\s*\[Pages?\s+\d|<all>', re.IGNORECASE)


# Сохраняет накопленные строки как одну реплику, если она не пустая и нужной длины
def _flush(rows, speaker, lines, hearing_id):
    if speaker and lines:
        utterance = " ".join(lines).strip()
        if MIN_CHARS <= len(utterance) <= MAX_CHARS:
            rows.append({"source": "hearings", "group": hearing_id,
                         "speaker": speaker, "text": utterance})


# Разбирает текст одного слушания на реплики по спикерам
def parse_hearing_text(text, hearing_id):
    rows = []
    current_speaker = None
    current_lines = []

    for line in text.splitlines():
        if _NOISE_LINE.search(line):
            continue
        m = _SPEAKER_LINE.match(line)
        if m:
            _flush(rows, current_speaker, current_lines, hearing_id)
            current_speaker = m.group(1).strip()
            current_lines = [m.group(2).strip()] if m.group(2).strip() else []
        elif not line.strip():
            _flush(rows, current_speaker, current_lines, hearing_id)
            current_lines = []
        elif current_speaker:
            current_lines.append(line.strip())

    _flush(rows, current_speaker, current_lines, hearing_id)
    return rows


# Загружает все .txt файлы слушаний из папки
def load_from_files(txt_dir):
    rows = []
    for path in sorted(Path(txt_dir).glob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="replace")
        rows.extend(parse_hearing_text(text, path.stem))
    return pd.DataFrame(rows)


df = load_from_files("data/raw/hearings/")
df = df.drop_duplicates(subset=["group", "text"])
df.to_csv("data/processed/hearings.csv", index=False)
