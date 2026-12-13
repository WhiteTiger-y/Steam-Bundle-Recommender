import pytest

from tests.conftest import load_notebook_module

charts = load_notebook_module('docs/presentation/make_charts.py', 'make_charts')

PRINTED = '''<pre>1 known games: done
model           K=0     K=10  popularity
known games
1            0.0988  0.2516      0.2467
10           0.2404  0.2614      0.2467
</pre>'''


def test_cold_start_table_reads_the_printed_table():
    table = charts.cold_start_table(PRINTED)
    assert table.index.tolist() == [1, 10]
    assert table.columns.tolist() == ['K=0', 'K=10', 'popularity']
    assert table.loc[10, 'K=10'] == pytest.approx(0.2614)


def test_cold_start_table_says_when_it_is_missing():
    with pytest.raises(ValueError, match='cold-start'):
        charts.cold_start_table('<pre>nothing here</pre>')


def test_committed_blend_export_has_the_table():
    table = charts.cold_start_table(charts.BLEND_HTML.read_text(encoding='utf-8'))
    assert table.index.tolist() == [1, 3, 5, 10]
