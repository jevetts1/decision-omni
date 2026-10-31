from decision_omni.model.tracking import close, log_settings, run_writers


def test_run_gets_one_folder_per_split_with_event_files(tmp_path):
    writers = run_writers("check", root=tmp_path)
    writers["fit"].add_scalar("loss", 1.0, 0)
    writers["devel"].add_scalar("loss", 2.0, 0)
    log_settings(writers["summary"], {"lambda": 0.01, "letters": "A, B, C"}, {"accuracy": 0.7})
    close(writers)
    (run,) = tmp_path.iterdir()
    assert run.name.endswith("-check")
    for split in ("fit", "devel", "summary"):
        assert any(p.name.startswith("events.out.tfevents") for p in (run / split).iterdir())
