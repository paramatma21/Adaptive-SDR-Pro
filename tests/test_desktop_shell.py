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


def test_stopping_audio_releases_voice_owner_and_restores_enable_control():
    from types import SimpleNamespace
    from adaptive_sdr.desktop.application import UnifiedDesktopApplication

    calls = []

    class Audio:
        def close(self):
            calls.append("audio")

    class Voice:
        def close(self):
            calls.append("voice")
            audio.close()

    audio, voice = Audio(), Voice()
    app = UnifiedDesktopApplication.__new__(UnifiedDesktopApplication)
    app.services = SimpleNamespace(audio=audio, voice=voice)
    app._audio_active = True
    app._record = lambda *args, **kwargs: None
    pages = []
    app.show_page = pages.append

    app._stop_media(audio, "Audio")

    assert calls == ["voice", "audio"]
    assert app.services.audio is None and app.services.voice is None
    assert app._audio_active is False
    assert pages == ["communication"]


def test_stopping_video_closes_pipeline_before_mac_transport_and_restores_choose_control():
    from types import SimpleNamespace
    from adaptive_sdr.desktop.application import UnifiedDesktopApplication

    calls = []

    class Video:
        def close(self):
            calls.append("video-service")

    class Transport:
        def close(self):
            calls.append("video-transport")

    video, transport = Video(), Transport()
    app = UnifiedDesktopApplication.__new__(UnifiedDesktopApplication)
    app.services = SimpleNamespace(video=video, video_transport=transport)
    app._video_active = True
    app._video_preview_label = object()
    app._video_photo = object()
    app._record = lambda *args, **kwargs: None
    pages = []
    app.show_page = pages.append

    app._stop_media(video, "Video")

    assert calls == ["video-service", "video-transport"]
    assert app.services.video is None and app.services.video_transport is None
    assert app._video_active is False
    assert app._video_preview_label is None and app._video_photo is None
    assert pages == ["communication"]


def test_stopping_mac_closes_registered_resources_and_keeps_radio_session():
    from types import SimpleNamespace
    from adaptive_sdr.desktop.application import UnifiedDesktopApplication

    calls = []

    class Sessions:
        def close_resources(self):
            calls.append("close-resources")

    class Modulation:
        def configure(self, **kwargs):
            calls.append(("modulation", kwargs["selection_mode"]))

    services = SimpleNamespace(
        mac=object(), sessions=Sessions(), voice=object(), audio=object(),
        video=object(), video_transport=object(), cognitive_radio=object(),
        ai=object(), transfer=object(), modulation=Modulation(),
    )
    app = UnifiedDesktopApplication.__new__(UnifiedDesktopApplication)
    app.services = services
    app._audio_active = app._video_active = True
    app._record = lambda *args, **kwargs: None
    app._mac_text = SimpleNamespace(set=lambda value: calls.append(("status", value)))
    pages = []
    app.show_page = pages.append

    app._stop_mac()

    assert calls[0] == "close-resources"
    assert services.mac is services.voice is services.audio is None
    assert services.video is services.video_transport is None
    assert services.cognitive_radio is services.ai is services.transfer is None
    assert app._audio_active is False and app._video_active is False
    assert pages == ["communication"]


def test_stopping_mac_clears_gui_references_even_if_resource_cleanup_fails(monkeypatch):
    from types import SimpleNamespace
    import adaptive_sdr.desktop.application as desktop
    from adaptive_sdr.desktop.application import UnifiedDesktopApplication

    class Sessions:
        def close_resources(self):
            raise RuntimeError("adapter close failed")

    class Modulation:
        def configure(self, **kwargs):
            pass

    services = SimpleNamespace(
        mac=object(), sessions=Sessions(), voice=object(), audio=object(),
        video=object(), video_transport=object(), cognitive_radio=object(),
        ai=object(), transfer=object(), modulation=Modulation(),
    )
    app = UnifiedDesktopApplication.__new__(UnifiedDesktopApplication)
    app.services = services
    app._audio_active = app._video_active = True
    app._record = lambda *args, **kwargs: None
    app.root = None
    app.show_page = lambda page: None
    monkeypatch.setattr(desktop.messagebox, "showerror", lambda *args, **kwargs: None)

    app._stop_mac()

    assert services.mac is services.voice is services.audio is None
    assert services.video is services.video_transport is None
    assert services.cognitive_radio is services.ai is services.transfer is None
    assert app._audio_active is False and app._video_active is False
