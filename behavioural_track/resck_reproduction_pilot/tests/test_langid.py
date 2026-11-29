from src.langid import language_profile

SAMPLES = {
    "en": "First we recall the definition of a group. Then we check closure under the operation.",
    "zh": "首先，我们回顾群的定义。然后检查运算的封闭性。所以答案是正确的。",
    "bn": "প্রথমে আমরা গ্রুপের সংজ্ঞা মনে করি। তারপর আমরা অপারেশনের অধীনে বন্ধতা পরীক্ষা করি।",
    "sw": "Kwanza tunakumbuka ufafanuzi wa kikundi. Kisha tunaangalia kufungwa chini ya operesheni.",
    "yo": "Ni akọkọ, a ranti itumọ ẹgbẹ kan. Lẹhinna a ṣayẹwo pipade labẹ iṣẹ naa.",
}


def test_each_language_complies_with_itself():
    for lang, text in SAMPLES.items():
        p = language_profile(text, lang)
        assert p["complied"] and p["dominant_lang"] == lang, (lang, p)


def test_english_drift_is_seen():
    p = language_profile(SAMPLES["en"] + "\n" + SAMPLES["zh"], "zh")
    assert set(p["lang_fracs"]) == {"en", "zh"} and p["lead_offtarget_lang"] == "en"
