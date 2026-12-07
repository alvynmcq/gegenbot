"""Season simulator bookkeeping."""
from src.simulate import sell_price, summarize


def test_selling_price_keeps_half_of_a_rise_rounded_down():
    assert sell_price(50, 50) == 50
    assert sell_price(50, 51) == 50
    assert sell_price(50, 53) == 51
    assert sell_price(50, 47) == 47  # a fall is taken in full


def test_summary_compares_every_config_with_live_defaults():
    results = [{"name": name, "season": season, "total_points": points, "hits": 0, "transfers": 10}
               for name, season, points in (("live defaults", "a", 2000), ("live defaults", "b", 2100),
                                            ("hit cap 4", "a", 2030), ("hit cap 4", "b", 2090))]
    table = summarize(results)
    assert table.loc["hit cap 4", "vs live"] == 20 and table.index[0] == "hit cap 4"
