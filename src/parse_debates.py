import re
import pandas as pd

MIN_CHARS = 20

# Паттерн для строк, которые являются только сценической ремаркой, например "(Applause)"
_STAGE_RE = re.compile(r'^\s*\([^)]*\)\s*$')

MODERATORS_2020 = {"Chris Wallace", "Steve Scully", "Kristen Welker"}
MODERATORS_2016 = {"Lester Holt", "Anderson Cooper", "Martha Raddatz", "Chris Wallace"}


def parse_demdebates(path):
    df = pd.read_csv(path)
    df = df[df["type"] == "Candidate"].copy()
    df["source"] = "primaries_2020"
    df["group"] = "dem_debate_" + df["debate"].astype(str) + "_day" + df["day"].astype(str)
    df = df.rename(columns={"speech": "text"})
    return df[["source", "group", "speaker", "text"]]


def parse_umsi_debate(path, group_name):
    df = pd.read_csv(path)
    df = df[~df["speaker"].isin(MODERATORS_2020)].copy()
    df["source"] = "debates_2020"
    df["group"] = group_name
    return df[["source", "group", "speaker", "text"]]


def parse_kaggle_2016(path):
    df = pd.read_csv(path, encoding="latin-1")
    df = df[~df["Speaker"].isin(MODERATORS_2016 | {"Audience"})].copy()
    df["source"] = "debates_2016"
    df["group"] = "presidential_2016_" + df["Date"].str.replace("/", "-", regex=False)
    df = df.rename(columns={"Speaker": "speaker", "Text": "text"})
    return df[["source", "group", "speaker", "text"]]


# Объединяет все источники, убирает пустые строки, короткие реплики,
# сценические ремарки и дубликаты
def load_corpus(demdebates_csv, umsi_debate1_csv, umsi_debate2_csv, kaggle_2016_csv=None):
    dfs = [
        parse_demdebates(demdebates_csv),
        parse_umsi_debate(umsi_debate1_csv, "presidential_2020_1"),
        parse_umsi_debate(umsi_debate2_csv, "presidential_2020_2"),
    ]
    if kaggle_2016_csv:
        dfs.append(parse_kaggle_2016(kaggle_2016_csv))
    df = pd.concat(dfs, ignore_index=True)
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.len() >= MIN_CHARS]
    df = df[~df["text"].apply(lambda t: bool(_STAGE_RE.match(str(t))))]
    df = df.drop_duplicates(subset=["group", "text"])
    return df


df = load_corpus(
    demdebates_csv="data/raw/debates/demdebates2020.csv",
    umsi_debate1_csv="data/raw/debates/presidential_2020_1.csv",
    umsi_debate2_csv="data/raw/debates/presidential_2020_2.csv",
    kaggle_2016_csv="data/raw/debates/debate_2016.csv",
)
df.to_csv("data/processed/debates.csv", index=False)
