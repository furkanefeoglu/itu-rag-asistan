"""validate.py: madde numarası kontrolü testleri."""
from itu_rag_asistan.validate import article_issues


def test_detects_missing_and_duplicate_articles():
    issues = article_issues([1, 2, 2, 4])
    assert any("tekrar" in i and "2" in i for i in issues)
    assert any("eksik" in i and "3" in i for i in issues)


def test_known_gaps_are_ignored():
    assert article_issues([1, 2, 5], known_gaps={3, 4}) == []
