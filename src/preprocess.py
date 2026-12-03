import re
import spacy
import contractions
from collections import Counter

PROFANITY = r"\b(?:fuck|fucking|fucked|fucker|motherfuck\w*|shit|shitty|bullshit|ass|asshole|jackass|bastard|bitch|bitchy|crap|crappy|damn|goddamn|piss|pissed|dick|dickhead|cunt|cock|whore|douchebag|scumbag|schmuck|douche)\b"

HEDGING = r"\b(?:maybe|perhaps|probably|possibly|presumably|apparently|seemingly|might|could\b|sort of|kind of|somewhat|rather|i think|i believe|i suppose|i guess|i mean|i assume|i feel like|as far as i|i'm not sure|i don't know|broadly speaking|loosely speaking|it seems|it appears|more or less)\b"

STOPWORDS = set()
with open("src/swl_eng.txt") as f:
    for word in f:
        STOPWORDS.add(word.strip())

HESITATIONS = {"hmm", "mmm", "umm", "uhh", "ahh", "ohh", "ooh", "huh",
               "yep", "yup", "nah", "ugh", "ahem", "err", "erm", "shh"}

nlp = spacy.load("en_core_web_sm")


# Находит все имена людей (тэг PERSON) в текстах с помощью spaCy
def get_person_names(texts):
    names = set()
    for doc in nlp.pipe(texts, batch_size=256):
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                for token in ent.text.lower().split():
                    if len(token) >= 3:
                        names.add(token)
    return names


# Считает частоту каждого слова в корпусе
# Перед подсчётом раскрывает сокращения (I'm → I am) и приводит к нижнему регистру
def word_counts(df):
    words = []
    for t in df["text"].dropna():
        t = contractions.fix(t).lower()
        words.extend(re.findall(r"\b[a-z]{3,}\b", t))
    return Counter(words)
