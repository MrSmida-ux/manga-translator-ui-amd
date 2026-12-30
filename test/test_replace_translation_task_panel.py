import json
from pathlib import Path
from types import SimpleNamespace

from PyQt6.QtWidgets import QApplication, QLabel

from desktop_qt_ui.core.config_models import AppSettings
from desktop_qt_ui.ui.main_page import runtime as main_view_runtime
from desktop_qt_ui.ui.main_page.pages import translation_page as tp
from manga_translator.workflow_stages import WORKFLOW_SPECS, WorkflowMode

_APP = QApplication.instance() or QApplication([])


class _SignalRecorder:
    def __init__(self):
        self.events = []

    def emit(self, *args):
        self.events.append(args)


class _ConfigService:
    def __init__(self, config):
        self._config = config

    def get_config(self):
        return self._config


def _make_task_page_stub(config):
    svc = _ConfigService(config)
    stub = SimpleNamespace(
        _t=lambda key, **kwargs: key,
        controller=SimpleNamespace(
            file_list_data_service=None,
            add_folder=lambda: None,
            remove_file=lambda path: None,
            clear_file_list=lambda: None,
            select_output_folder=lambda: None,
            open_output_folder=lambda: None,
            start_backend_task=lambda: None,
            logger=SimpleNamespace(warning=lambda *a, **kw: None, error=lambda *a, **kw: None),
        ),
        config_service=svc,
        setting_changed=_SignalRecorder(),
        _dialog_parent=lambda: None,
        translation_page_title=QLabel(),
        translation_page_subtitle=QLabel(),
    )
    stub._trigger_add_files = lambda: None
    stub._on_workflow_mode_changed = lambda index: None
    stub._commit_translated_images_dir = lambda: tp.commit_translated_images_dir(stub)
    stub._browse_translated_images_dir = lambda: tp.browse_translated_images_dir(stub)
    stub._open_translated_images_dir = lambda: tp.open_translated_images_dir(stub)
    stub._on_replace_match_by_order_changed = (
        lambda state=None: tp.on_replace_match_by_order_changed(stub, state)
    )
    page = tp.create_translation_page(stub)
    return stub, page


def test_translated_images_dir_row_only_visible_in_replace_translation_mode():
    config = AppSettings()
    stub, page = _make_task_page_stub(config)
    try:
        widgets = (
            stub.translated_images_dir_label,
            stub.translated_images_dir_input,
            stub.translated_images_dir_browse_button,
            stub.translated_images_dir_open_button,
            stub.replace_match_by_order_checkbox,
        )
        assert stub.translated_images_dir_input.text() == ""
        assert all(widget.isHidden() for widget in widgets)

        for spec in WORKFLOW_SPECS:
            stub.translation_page_title = QLabel()
            stub.translation_page_subtitle = QLabel()
            main_view_runtime.update_workflow_mode_description(stub, spec.ui_index)
            expected_hidden = spec.mode is not WorkflowMode.REPLACE_TRANSLATION
            assert all(widget.isHidden() is expected_hidden for widget in widgets)
    finally:
        page.deleteLater()


def test_translated_images_dir_commit_and_sync_with_config():
    config = AppSettings()
    config.render.replace_translated_images_dir = r"D:\manga\book1\translated"
    config.render.replace_translation_match_by_order = True
    stub, page = _make_task_page_stub(config)
    try:
        assert stub.translated_images_dir_input.text() == r"D:\manga\book1\translated"
        assert stub.replace_match_by_order_checkbox.isChecked() is True

        stub.translated_images_dir_input.setText(r"  D:\manga\book2\translated  ")
        tp.commit_translated_images_dir(stub)
        assert stub.translated_images_dir_input.text() == r"D:\manga\book2\translated"
        assert stub.setting_changed.events[-1] == (
            "render.replace_translated_images_dir",
            r"D:\manga\book2\translated",
        )

        config.render.replace_translated_images_dir = r"D:\manga\book3\translated"
        config.render.replace_translation_match_by_order = False
        tp.sync_translated_images_dir_from_config(stub)
        tp.sync_replace_match_by_order_from_config(stub)
        assert stub.translated_images_dir_input.text() == r"D:\manga\book3\translated"
        assert stub.replace_match_by_order_checkbox.isChecked() is False

        stub.replace_match_by_order_checkbox.setChecked(True)
        tp.on_replace_match_by_order_changed(stub)
        assert stub.setting_changed.events[-1] == (
            "render.replace_translation_match_by_order",
            True,
        )
    finally:
        page.deleteLater()


def test_translated_images_dir_setting_removed_from_settings_tab_layout():
    root = Path(__file__).resolve().parents[1]
    layout = json.loads(
        (root / "desktop_qt_ui" / "ui" / "main_page" / "settings_tab_layout.json").read_text(
            encoding="utf-8"
        )
    )
    items = [
        item
        for tab in layout.get("tabs", [])
        for item in tab.get("items", [])
        if isinstance(item, str)
    ]
    assert "render.replace_translated_images_dir" not in items
    assert "render.replace_translation_match_by_order" not in items