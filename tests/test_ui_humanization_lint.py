from scripts.ui_humanization_lint import (
    display_title_leaks,
    enum_humanization_leaks,
    is_raw_slug,
    main,
    run_lint,
)


def test_missing_corpus_is_a_clean_pass_not_a_read_error(monkeypatch, tmp_path):
    """A fresh clone (no decisions.jsonl) has nothing reaching the UI — clean, not an error."""
    from penrose import config

    monkeypatch.setattr(config, "DECISIONS_LOG", str(tmp_path / "absent_decisions.jsonl"))
    leaks, errors = run_lint()
    assert not [e for e in errors if e.get("field") == "decision_corpus"]


def test_ui_humanization_lint_runs_on_real_corpus_without_crashing(capsys):
    result = main(["--limit", "1"])

    assert result in {0, 1}
    assert "ui-humanization:" in capsys.readouterr().out


def test_raw_slug_helper_flags_slug_but_not_clean_title():
    assert is_raw_slug("some_raw_slug_p01", "x_y_z")
    assert not is_raw_slug("Chen-Zimmermann Factor Zoo", "chen_zimmermann")


def test_display_title_scan_only_flags_raw_slugs_reaching_the_ui():
    leaks = display_title_leaks(
        {
            "displayed_raw": "displayed_raw",
            "not_displayed_raw": "not_displayed_raw",
            "displayed_clean": "Chen-Zimmermann Factor Zoo",
        },
        ["displayed_raw", "displayed_clean"],
    )

    assert [leak["id"] for leak in leaks] == ["displayed_raw"]


def test_humanized_verdict_is_not_flagged():
    schema = {
        "verdicts": [{"id": "kill", "display": "Kill"}],
        "routing_states": [],
        "kill_reasons": [],
    }

    assert enum_humanization_leaks([{"verdict": "kill"}], schema) == []
