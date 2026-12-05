"""test_app_ui.py - Streamlit AppTest UI regression tests."""

import os
import sys

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP_PATH = os.path.join(PROJECT_ROOT, "app.py")


def test_initial_load_no_duplicate_ids():
    """Verify initial render across all tabs raises no StreamlitDuplicateElementId or other exceptions."""
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception


def test_equal_length_pos_and_ner_inputs():
    """Verify shared helper widgets (sliders, radios, charts, downloads) work cleanly with same-length inputs."""
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.text_area(key="pos_input_box").set_value("They can fish in a can .")
    at.text_area(key="ner_input_box").set_value("Apple visited Paris in May today .")
    at.run()
    assert not at.exception


def test_single_token_input_slider_guard():
    """Verify single-token inputs do not crash st.slider(min_value=1, max_value=1)."""
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.text_area(key="pos_input_box").set_value("Hello").run()
    assert not at.exception


def test_explorer_and_training_tabs():
    """Verify HMM Parameter Explorer, Baum-Welch EM, supervised feedback, and factory reset."""
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()

    # Explorer
    at.radio(key="explorer_model_radio").set_value("CoNLL NER BIO (9 States)").run()
    assert not at.exception
    at.selectbox(key="explorer_state_select").select("B-ORG").run()
    assert not at.exception

    # Baum-Welch EM on POS
    at.button(key="run_bw_btn_pos").click().run()
    assert not at.exception
    assert len(at.session_state["pos_em_history"]) == 4

    # Switch to NER in Dynamic Training & run supervised feedback
    at.radio(key="train_task_radio").set_value("NER Model").run()
    assert not at.exception
    at.button(key="apply_corr_btn_ner").click().run()
    assert not at.exception

    # Reset to factory defaults
    at.button(key="reset_models_btn").click().run()
    assert not at.exception
    assert at.session_state["pos_em_history"] == []
