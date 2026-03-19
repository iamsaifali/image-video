from pathlib import Path

from app.config import BASE_DIR, Settings


def test_settings_strip_quotes_from_fal_key(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("hello", encoding="utf-8")

    settings = Settings(
        fal_key=" 'secret-key' ",
        system_prompt_path=prompt_path,
        requests_dir=tmp_path / "requests",
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    assert settings.fal_key == "secret-key"
    assert settings.system_prompt == "hello"


def test_settings_reject_overlong_system_prompt(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("x" * 2501, encoding="utf-8")

    settings = Settings(
        fal_key="secret-key",
        system_prompt_path=prompt_path,
        requests_dir=tmp_path / "requests",
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    try:
        _ = settings.system_prompt
    except ValueError as exc:
        assert "2500 character limit" in str(exc)
    else:
        raise AssertionError("Expected overlong system prompt to raise ValueError")


def test_settings_load_exact_system_prompt(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("cinematic prompt", encoding="utf-8")
    exact_prompt_path = tmp_path / "exact.txt"
    exact_prompt_path.write_text("exact prompt", encoding="utf-8")

    settings = Settings(
        fal_key="secret-key",
        system_prompt_path=prompt_path,
        exact_system_prompt_path=exact_prompt_path,
        requests_dir=tmp_path / "requests",
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    assert settings.system_prompt == "cinematic prompt"
    assert settings.exact_system_prompt == "exact prompt"


def test_prompt_for_mode_appends_duration_guidance(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("cinematic prompt", encoding="utf-8")
    exact_prompt_path = tmp_path / "exact.txt"
    exact_prompt_path.write_text("exact prompt", encoding="utf-8")
    veo_prompt_path = tmp_path / "veo_prompt.txt"
    veo_prompt_path.write_text("veo cinematic prompt", encoding="utf-8")
    veo_exact_prompt_path = tmp_path / "veo_exact.txt"
    veo_exact_prompt_path.write_text("veo exact prompt", encoding="utf-8")

    settings = Settings(
        fal_key="secret-key",
        system_prompt_path=prompt_path,
        exact_system_prompt_path=exact_prompt_path,
        veo_system_prompt_path=veo_prompt_path,
        veo_exact_system_prompt_path=veo_exact_prompt_path,
        requests_dir=tmp_path / "requests",
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    cinematic_prompt = settings.prompt_for_mode(
        "cinematic_walkthrough",
        duration_seconds=10,
    )
    veo_prompt = settings.prompt_for_request(
        "veo_3_1",
        "cinematic_walkthrough",
        duration_seconds=8,
    )

    assert cinematic_prompt.startswith("cinematic prompt")
    assert "10-second room showcase" in cinematic_prompt
    assert veo_prompt.startswith("veo cinematic prompt")
    assert "8-second Veo 3.1 room-design showcase video" in veo_prompt
    assert "level floor-plane room-reveal move" in veo_prompt
    assert "No vertical rise, drop, bobbing, crane move, or tilt." in veo_prompt


def test_default_kling_prompts_fit_provider_limit(tmp_path: Path) -> None:
    settings = Settings(
        fal_key="secret-key",
        system_prompt_path=BASE_DIR / "system_prompt.txt",
        exact_system_prompt_path=BASE_DIR / "system_prompt_exact.txt",
        veo_system_prompt_path=BASE_DIR / "system_prompt_veo.txt",
        veo_exact_system_prompt_path=BASE_DIR / "system_prompt_veo_exact.txt",
        requests_dir=tmp_path / "requests",
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    assert (
        len(
            settings.prompt_for_request(
                "kling_o1",
                "cinematic_walkthrough",
                duration_seconds=5,
            )
        )
        <= settings.fal_prompt_max_chars
    )
    assert (
        len(
            settings.prompt_for_request(
                "kling_o1",
                "cinematic_walkthrough",
                duration_seconds=10,
            )
        )
        <= settings.fal_prompt_max_chars
    )
