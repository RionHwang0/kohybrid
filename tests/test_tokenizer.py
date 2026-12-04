import pytest

from kohybrid import KoreanTokenizer, tsquery_literal, tsvector_literal


@pytest.fixture(scope="module")
def tokenizer():
    return KoreanTokenizer()


def test_particles_are_removed(tokenizer):
    forms = ["대한민국에서", "대한민국의", "대한민국은"]
    assert [tokenizer.tokenize(f) for f in forms] == [["대한민국"]] * 3


def test_predicates_use_dictionary_form(tokenizer):
    assert tokenizer.tokenize("먹었고 먹는다 먹을") == ["먹다", "먹다", "먹다"]
    assert tokenizer.tokenize("가장 높은 산") == ["높다", "산"]


def test_irregular_predicate_tag_suffix(tokenizer):
    # Kiwi tags 아름답다 as "VA-I" (irregular); the suffix must not drop it.
    assert tokenizer.tokenize("아름다운 꽃") == ["아름답다", "꽃"]


def test_latin_lowercased_and_numbers_kept(tokenizer):
    assert tokenizer.tokenize("PostgreSQL 16에서 벡터를 검색했습니다") == [
        "postgresql",
        "16",
        "벡터",
        "검색",
    ]


def test_nouns_only(tokenizer):
    t = KoreanTokenizer(include_predicates=False, kiwi=tokenizer.kiwi)
    assert t.tokenize("가장 높은 산") == ["산"]


def test_stopwords_and_min_length(tokenizer):
    t = KoreanTokenizer(stopwords={"산"}, kiwi=tokenizer.kiwi)
    assert t.tokenize("가장 높은 산") == ["높다"]
    t = KoreanTokenizer(min_length=2, include_predicates=False, kiwi=tokenizer.kiwi)
    assert t.tokenize("높은 산과 대한민국") == ["대한민국"]


def test_empty_input(tokenizer):
    assert tokenizer.tokenize("") == []
    assert tokenizer.tokenize("   ") == []
    assert tokenizer.tokenize("?!.") == []


def test_batch_matches_single(tokenizer):
    texts = ["대한민국의 수도는 서울이다.", "", "아름다운 꽃이 피었다", "  "]
    assert tokenizer.tokenize_batch(texts) == [tokenizer.tokenize(t) for t in texts]


def test_tsvector_literal_positions_and_quoting():
    assert tsvector_literal(["서울", "수도", "서울"]) == "'서울':1,3 '수도':2"
    assert tsvector_literal(["it's", "a\\b"]) == "'it''s':1 'a\\\\b':2"
    assert tsvector_literal([]) == ""


def test_tsvector_literal_position_limit():
    literal = tsvector_literal(["x"] * 20000)
    positions = literal.split(":")[1].split(",")
    assert len(positions) == 256
    assert max(map(int, positions)) <= 16383


def test_tsquery_literal():
    assert tsquery_literal(["서울", "수도", "서울"]) == "'서울' | '수도'"
    assert tsquery_literal(["서울", "수도"], "&") == "'서울' & '수도'"
    assert tsquery_literal([]) == ""
    with pytest.raises(ValueError):
        tsquery_literal(["a"], "!")


def test_tokenizer_import_does_not_need_psycopg():
    """The tokenizer must work on machines without the PostgreSQL client library."""
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        """
        import sys
        class Block:
            def find_spec(self, name, path=None, target=None):
                if name == "psycopg" or name.startswith("psycopg."):
                    raise ImportError("blocked")
        sys.meta_path.insert(0, Block())
        from kohybrid import KoreanTokenizer, tsvector_literal
        assert KoreanTokenizer().tokenize("예산을") == ["예산"]
        assert "psycopg" not in sys.modules
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True)
