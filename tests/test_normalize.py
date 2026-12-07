from ragqa.normalize import make_preprocessor, normalize


def test_diacritics_and_tatweel_are_removed():
    assert normalize("عَن بُعد") == normalize("عن بعد")
    assert normalize("الإجـــازة") == normalize("الإجازة")


def test_alef_and_taa_marbuta_variants_are_unified():
    assert normalize("أجازة") == normalize("اجازة") == normalize("إجازة")
    assert normalize("الإجازة") == normalize("الاجازه")


def test_arabic_indic_digits_become_ascii():
    assert normalize("٢١ يوم") == "21 يوم"


def test_english_is_lowercased():
    assert normalize("Annual LEAVE") == "annual leave"


def test_preprocessor_removes_stopwords_in_both_languages():
    prepare = make_preprocessor()
    assert prepare("What is the capital of France?") == "capital france"
    assert "ما" not in prepare("ما هي عاصمة فرنسا؟").split()


def test_preprocessor_can_keep_stopwords():
    assert make_preprocessor(remove_stopwords=False)("What is the capital") == "what is the capital"
