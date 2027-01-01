from adaptive_sdr.desktop.application import PAGE_DEFINITIONS, DesktopPage


def test_desktop_shell_defines_unique_navigation_pages():
    keys = [page.key for page in PAGE_DEFINITIONS]
    assert keys == ["overview", "radio", "communication", "monitoring", "logs"]
    assert len(keys) == len(set(keys))


def test_desktop_shell_pages_have_titles_subtitles_and_content():
    for page in PAGE_DEFINITIONS:
        assert isinstance(page, DesktopPage)
        assert page.title.strip()
        assert page.subtitle.strip()
        assert page.sections
        assert all(title.strip() and description.strip()
                   for title, description in page.sections)


def test_desktop_shell_does_not_claim_radio_or_peer_is_connected():
    overview = next(page for page in PAGE_DEFINITIONS if page.key == "overview")
    descriptions = " ".join(description.lower() for _, description in overview.sections)
    assert "not connected" in descriptions
    assert "only after fresh receiver feedback" in descriptions


def test_desktop_service_composition_is_lazy_and_does_not_open_hardware():
    from adaptive_sdr.desktop.application import DesktopServices

    services = DesktopServices.create()

    assert not services.sessions.snapshot.connected
    assert not services.radio.snapshot.connected
    assert services.ai is None
    assert services.audio is None
    assert services.video is None
    assert services.transfer is None

    services.close()

    assert services.logging.closed
    assert services.spectrum.closed
    assert services.channel_quality.closed
    assert services.packet_statistics.closed
    assert not services.sessions.snapshot.connected
