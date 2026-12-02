from frontend.dataset_import_state import EPOCH_KEY, FEEDBACK_KEY, import_widget_keys, queue_import_success


def test_import_success_rotates_widget_keys_and_keeps_success_feedback_separate():
    state = {EPOCH_KEY: 4}
    old_keys = import_widget_keys(4)

    queue_import_success(state, "Added BBL: 662 matches and 153,250 deliveries.", 4)

    assert state[EPOCH_KEY] == 5
    assert state[FEEDBACK_KEY].startswith("Added BBL")
    assert import_widget_keys(state[EPOCH_KEY]) != old_keys
    assert "dataset_name_v131_4" not in state
    assert "cricsheet_zip_v131_4" not in state
