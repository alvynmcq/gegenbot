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


def test_chip_inventory_follows_each_seasons_rules():
    from src.chips import available_chips
    from src.simulate import chip_inventory, play_chip

    old = chip_inventory("2024-25")
    assert sorted(c["name"] for c in old) == ["3xc", "bboost", "freehit", "wildcard", "wildcard"]
    new = chip_inventory("2025-26")
    assert len(new) == 8 and available_chips(5, new) == ["3xc", "bboost", "freehit", "wildcard"]
    play_chip(new, "3xc", 5)
    assert "3xc" not in available_chips(19, new) and "3xc" in available_chips(20, new)
    play_chip(old, "wildcard", 5)
    assert "wildcard" not in available_chips(19, old) and "wildcard" in available_chips(25, old)
    play_chip(old, "bboost", 30)
    assert "bboost" not in available_chips(31, old)
