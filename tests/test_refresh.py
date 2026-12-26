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

    def report(start, end, raw_dir, cache, recheck_month):
        assert not cache
        assert recheck_month is None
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


DECEMBER_REPORT = """
<select name="ddlMonth"><option selected value="12">December</option></select>
<table><tr><td>NECC SUGGESTED EGG PRICES</td></tr>
<tr><td>A</td><td>101</td><td>102</td><td>-</td><td>Average</td></tr></table>
"""


def test_retry_invalid_page_and_timeout_before_caching_valid_report(tmp_path, monkeypatch):
    responses = iter(["<html>Unavailable</html>", scraper.requests.Timeout(), DECEMBER_REPORT])

    def download(*args):
        value = next(responses)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(scraper, "download_month", download)
    monkeypatch.setattr(scraper.time, "sleep", lambda seconds: None)
    data = scraper.build_daily_dataset(date(2026, 12, 1), date(2026, 12, 2), tmp_path, False)
    assert data.price.tolist() == [101, 102]
    assert (tmp_path / "egg_2026_12.html").read_text() == DECEMBER_REPORT


def test_failed_previous_month_recheck_preserves_history_and_publishes_new_day(
        tmp_path, monkeypatch, caplog):
    out = tmp_path / "prices.csv"
    old = grid([100., 101.])
    old["date"] = ["2026-11-30", "2026-12-01"]
    old.to_csv(out, index=False)
    attempts = []

    def download(year, month, session):
        attempts.append(month)
        return "<html>Unavailable</html>" if month == 11 else DECEMBER_REPORT

    monkeypatch.setattr(scraper, "download_month", download)
    monkeypatch.setattr(scraper.time, "sleep", lambda seconds: None)
    scraper.refresh(out, date(2009, 1, 1), date(2026, 12, 2), tmp_path)
    assert attempts == [11] * scraper.REPORT_ATTEMPTS + [12]
    assert "Keeping stored prices for 2026-11" in caplog.text
    assert pd.read_csv(out).price.tolist() == [100, 101, 102]
    assert not (tmp_path / "egg_2026_11.html").exists()


@pytest.mark.parametrize("response", [
    "<html>Unavailable</html>",
    DECEMBER_REPORT.replace('value="12"', 'value="11"'),
    DECEMBER_REPORT.replace("101", "-").replace("102", "-"),
])
def test_required_month_must_have_a_valid_report(tmp_path, monkeypatch, response):
    out = tmp_path / "prices.csv"
    old = grid([100.])
    old["date"] = "2026-12-01"
    old.to_csv(out, index=False)
    before = out.read_bytes()
    monkeypatch.setattr(scraper, "download_month", lambda *args: response)
    monkeypatch.setattr(scraper.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="Failed 2026-12"):
        scraper.refresh(out, date(2009, 1, 1), date(2026, 12, 2), tmp_path)
    assert out.read_bytes() == before
    assert not (tmp_path / "egg_2026_12.html").exists()


def test_rebuild_cannot_skip_historical_month(tmp_path, monkeypatch):
    out = tmp_path / "prices.csv"
    monkeypatch.setattr(scraper, "download_month", lambda *args: "<html>Unavailable</html>")
    monkeypatch.setattr(scraper.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="Failed 2026-11"):
        scraper.refresh(out, date(2026, 11, 1), date(2026, 12, 2), tmp_path, rebuild=True)
    assert not out.exists()
