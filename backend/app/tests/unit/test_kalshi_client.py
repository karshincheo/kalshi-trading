"""The one piece of the live API client with a test: the status filter."""

from app.autoresearch.config import AutoresearchSettings
from app.broker.kalshi_client import PUBLIC_BASE_URL, api_status_filter
from app.config import Settings, settings


def test_active_is_sent_to_the_api_as_open():
    # The API rejects status=active with HTTP 400 ("invalid status filter").
    assert api_status_filter("active") == "open"


def test_other_status_filters_pass_through():
    for status in ("open", "closed", "settled"):
        assert api_status_filter(status) == status


def test_bot_and_collector_use_the_same_production_host():
    collector_host = AutoresearchSettings().kalshi_api_base
    assert Settings(_env_file=None).kalshi_live_base_url == collector_host
    assert PUBLIC_BASE_URL == settings.kalshi_live_base_url
