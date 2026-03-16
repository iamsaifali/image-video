from pathlib import Path

from app.config import Settings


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
