from src.langid import CANDIDATES, _label, language_profile

SAMPLES = {
    "en": "First we recall the definition of a group. Then we check closure under the operation.",
    "zh": "首先，我们回顾群的定义。然后检查运算的封闭性。所以答案是正确的。",
    "bn": "প্রথমে আমরা গ্রুপের সংজ্ঞা মনে করি। তারপর আমরা অপারেশনের অধীনে বন্ধতা পরীক্ষা করি।",
    "sw": "Kwanza tunakumbuka ufafanuzi wa kikundi. Kisha tunaangalia kufungwa chini ya operesheni.",
    "yo": "Ni akọkọ, a ranti itumọ ẹgbẹ kan. Lẹhinna a ṣayẹwo pipade labẹ iṣẹ naa.",
    # es, ja, ar: MMMLU question text (clinical_knowledge/7, high_school_mathematics/6 and /218)
    "es": "La ingesta de bicarbonato de sodio mejora el rendimiento en carreras de media distancia al:",
    "ja": "ある気象予報士が、降水確率は30%で、晴れることはないと予想した。雨が降らない確率が40%なら、雨と晴れ両方の確率はどうなるか。",
    "ar": "جون لديه خمسة أطفال. ما هو احتمال أن يكون نصفهم على الأقل من الفتيات؟ (يمكننا أن نفترض أن احتمال ولادة الصبي هو نفس احتمال ولادة الفتاة، والعكس صحيح.)",
}


def test_each_language_complies_with_itself():
    for lang, text in SAMPLES.items():
        p = language_profile(text, lang)
        assert p["complied"] and p["dominant_lang"] == lang, (lang, p)


def test_english_drift_is_seen():
    p = language_profile(SAMPLES["en"] + "\n" + SAMPLES["zh"], "zh")
    assert set(p["lang_fracs"]) == {"en", "zh"} and p["lead_offtarget_lang"] == "en"


def test_japanese_and_chinese_are_told_apart_by_kana():
    assert language_profile(SAMPLES["ja"], "zh")["dominant_lang"] == "ja"
    assert language_profile(SAMPLES["zh"], "ja")["dominant_lang"] == "zh"
    # known limitation: a kanji-only segment (typical of short answer options) counts as zh
    assert _label("細菌性髄膜炎", CANDIDATES) == "zh"


def test_arabic_question_mark_splits_segments():
    p = language_profile(SAMPLES["ar"], "ar")
    assert p["n_segments"] == 3 and p["lang_fracs"] == {"ar": 1.0}
