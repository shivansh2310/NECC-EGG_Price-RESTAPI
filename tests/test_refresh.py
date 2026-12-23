from datetime import date
import pandas as pd
import pytest
import scraper


def grid(values):
    dates = pd.date_range("2026-01-01", periods=len(values))
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "price": values,
                         "market": "A", "category": "NECC"})


def test_only_short_interior_runs_are_interpolated():
    data = scraper.add_fill_columns(grid([None, 100., None, None, 130., None, None, None, None, 200., None]))
    assert data.price_filled[2:4].tolist() == [110, 120]
    assert data.price.isna().sum() == 8
    assert data.price_filled.isna().sum() == 6
    assert data.fill_method.iloc[0] == "before_first"
    assert data.fill_method.iloc[-1] == "unreported"


def test_update_preserves_observed_prices_and_reads_fresh_html(tmp_path, monkeypatch):
    out = tmp_path / "test.csv"
    grid([100., 101.]).to_csv(out, index=False)

    def report(start, end, raw_dir, cache):
        assert not cache
        return grid([None, 102., 103.])

    monkeypatch.setattr(scraper, "build_daily_dataset", report)
    scraper.refresh(out, date(2009, 1, 1), date(2026, 1, 3), tmp_path)
    assert pd.read_csv(out).price.tolist() == [100., 102., 103.]


@pytest.mark.parametrize("prices", [[None, None, None], [100., 101., None], [100., 101., -3.]])
def test_invalid_refresh_keeps_prior_snapshot(tmp_path, monkeypatch, prices):
    out = tmp_path / "test.csv"
    grid([100., 101.]).to_csv(out, index=False)
    before = out.read_bytes()
    monkeypatch.setattr(scraper, "build_daily_dataset", lambda *args: grid(prices))
    with pytest.raises(ValueError):
        scraper.refresh(out, date(2009, 1, 1), date(2026, 1, 3), tmp_path)
    assert out.read_bytes() == before


def test_newer_prevailing_quotes_without_necc_do_not_advance_snapshot(tmp_path, monkeypatch):
    out = tmp_path / "test.csv"
    grid([100., 101.]).to_csv(out, index=False)
    fresh = grid([100., 101., 110.])
    fresh.loc[2, "category"] = "PREVAILING"
    monkeypatch.setattr(scraper, "build_daily_dataset", lambda *args: fresh)
    with pytest.raises(ValueError, match="coverage"):
        scraper.refresh(out, date(2009, 1, 1), date(2026, 1, 3), tmp_path)
