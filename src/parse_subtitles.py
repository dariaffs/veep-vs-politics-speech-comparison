import re
import pandas as pd
from pathlib import Path

# Регулярные выражения для очистки текста субтитров
_TAG_RE = re.compile(r"<[^>]+>")               # HTML-теги
_BRACKET_RE = re.compile(r"\[[^\]]+\]")        # текст в квадратных скобках
_PAREN_RE = re.compile(r"\([^)]+\)")           # текст в круглых скобках
_MUSIC_RE = re.compile(r"♪[^♪]*♪?")           # музыкальные вставки
_SPEAKER_RE = re.compile(r"^[A-Z][a-zA-Z\s\-']{1,20}:\s*")   # метки спикера
_WATERMARK_RE = re.compile(r"addic7ed\.com|opensubtitles|subscene|sync\s+by|corrections?\s+by", re.IGNORECASE)  # водяные знаки
_EPISODE_RE = re.compile(r"[Ss](\d{1,2})[Ee](\d{1,2})|(\d{1,2})x(\d{2})")  # номер серии в имени файла


# Удаляет теги, скобки, музыку, метки спикера из одной строки субтитра
def clean_text(text):
    text = _TAG_RE.sub("", text)
    text = _BRACKET_RE.sub("", text)
    text = _PAREN_RE.sub("", text)
    text = _MUSIC_RE.sub("", text)
    text = _SPEAKER_RE.sub("", text)
    return " ".join(text.split())


# Извлекает номер серии из имени файла и приводит к формату S01E01
def get_episode_id(filename):
    m = _EPISODE_RE.search(filename)
    if m:
        s, e = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        return f"S{int(s):02d}E{int(e):02d}"
    return filename


# Читает один .srt файл и возвращает список реплик с метаданными
def parse_srt(path):
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw = Path(path).read_text(encoding="latin-1")

    group = get_episode_id(Path(path).stem)
    rows = []
    current_speaker = None

    for chunk in re.split(r"\n\s*\n", raw.strip()):
        lines = chunk.strip().splitlines()
        if len(lines) < 3 or not lines[0].strip().isdigit():
            continue
        ts_match = re.match(r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})", lines[1])
        if not ts_match:
            continue
        raw_text = " ".join(lines[2:])
        speaker_match = _SPEAKER_RE.match(raw_text)
        if speaker_match:
            current_speaker = speaker_match.group(0).rstrip(": ").strip()
        text = clean_text(raw_text)
        if text and not _WATERMARK_RE.search(text):
            rows.append({"source": "veep", "episode": group, "speaker": current_speaker, "text": text})

    return rows


TARGET_CHARS = 150


# Объединяет короткие соседние реплики одной серии в одну,
# чтобы привести длину реплик к сопоставимой с дебатами
def merge_short(rows):
    if not rows:
        return []
    merged = [dict(rows[0])]
    for row in rows[1:]:
        prev = merged[-1]
        if prev["episode"] == row["episode"] and len(prev["text"]) + len(row["text"]) < TARGET_CHARS:
            prev["text"] = prev["text"] + " " + row["text"]
            if prev["speaker"] != row["speaker"]:
                prev["speaker"] = None
        else:
            merged.append(dict(row))
    return merged


# Загружает все .srt файлы из папки, пропуская дубликаты одной серии
def load_corpus(srt_dir):
    all_rows = []
    seen_groups = set()
    for path in sorted(Path(srt_dir).glob("*.srt")):
        group = get_episode_id(Path(path).stem)
        if group in seen_groups:
            continue
        seen_groups.add(group)
        all_rows.extend(parse_srt(path))
    return pd.DataFrame(merge_short(all_rows))


df = load_corpus("data/raw/veep/")
df.to_csv("data/processed/veep.csv", index=False)
