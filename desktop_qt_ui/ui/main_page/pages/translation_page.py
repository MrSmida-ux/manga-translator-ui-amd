import os
import subprocess
import sys

from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    CheckBox,
    ComboBox,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    FluentIcon as FIF,
)

from manga_translator.workflow_stages import WORKFLOW_SPECS
from ui.widgets.file_workspace import FileWorkspace


class _TranslationPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._paste_handler = None

    def set_paste_handler(self, handler) -> None:
        self._paste_handler = handler

    def keyPressEvent(self, event):
        focused = QApplication.focusWidget()
        if (
            self._paste_handler is not None
            and event.matches(QKeySequence.StandardKey.Paste)
            and not isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit))
            and self._paste_handler()
        ):
            event.accept()
            return
        super().keyPressEvent(event)


def create_translation_page(self) -> QWidget:
    page = _TranslationPage()
    page_layout = QVBoxLayout(page)
    page_layout.setContentsMargins(12, 10, 12, 8)
    page_layout.setSpacing(8)

    page_header = QWidget()
    page_header_layout = QHBoxLayout(page_header)
    page_header_layout.setContentsMargins(2, 0, 2, 0)
    page_header_layout.setSpacing(10)
    self.translation_page_title = BodyLabel(self._t("Normal Translation"))
    self.translation_page_title.setStyleSheet("font-size: 16px; font-weight: 600;")
    self.translation_page_subtitle = CaptionLabel(
        self._t("Tip: Standard translation pipeline with detection, OCR, translation and rendering")
    )
    self.translation_page_subtitle.setWordWrap(False)
    self.translation_page_subtitle.setToolTip(self.translation_page_subtitle.text())
    page_header_layout.addWidget(self.translation_page_title)
    page_header_layout.addWidget(self.translation_page_subtitle, 1)
    page_layout.addWidget(page_header)

    input_card = CardWidget()
    input_layout = QVBoxLayout(input_card)
    input_layout.setContentsMargins(10, 8, 10, 8)
    input_layout.setSpacing(6)

    file_toolbar = QHBoxLayout()
    file_toolbar.setContentsMargins(0, 0, 0, 0)
    file_toolbar.setSpacing(6)
    self.add_files_button = PushButton(self._t("Add Files"))
    self.add_folder_button = PushButton(self._t("Add Folder"))
    self.clear_list_button = PushButton(self._t("Clear List"))
    self.add_files_button.setIcon(FIF.ADD)
    self.add_folder_button.setIcon(FIF.FOLDER_ADD)
    self.clear_list_button.setIcon(FIF.BROOM)
    file_toolbar.addWidget(self.add_files_button)
    file_toolbar.addWidget(self.add_folder_button)
    file_toolbar.addWidget(self.clear_list_button)
    file_toolbar.addStretch(1)
    input_layout.addLayout(file_toolbar)

    self.file_workspace = FileWorkspace(
        data_service=getattr(self.controller, "file_list_data_service", None),
        translate=self._t,
    )
    self.file_list = self.file_workspace
    page.set_paste_handler(self.file_workspace.paste_paths_from_clipboard)
    input_layout.addWidget(self.file_workspace, 1)
    page_layout.addWidget(input_card, 1)

    task_card = CardWidget()
    task_layout = QGridLayout(task_card)
    task_layout.setContentsMargins(12, 8, 12, 8)
    task_layout.setHorizontalSpacing(8)
    task_layout.setVerticalSpacing(4)
    self.translation_task_title = BodyLabel(self._t("Translation Task"))
    self.translation_task_title.setStyleSheet("font-weight: 600;")
    task_layout.addWidget(self.translation_task_title, 0, 0, 1, 6)

    self.output_folder_label = CaptionLabel(self._t("Output Directory:"))
    task_layout.addWidget(self.output_folder_label, 1, 0)
    self.output_folder_input = LineEdit()
    self.output_folder_input.setPlaceholderText(self._t("Select or drag output folder..."))
    task_layout.addWidget(self.output_folder_input, 1, 1, 1, 3)
    self.browse_button = PushButton(self._t("Browse..."))
    self.open_button = PushButton(self._t("Open"))
    task_layout.addWidget(self.browse_button, 1, 4)
    task_layout.addWidget(self.open_button, 1, 5)

    # 替换翻译模式按书选择译文图片目录；其他流程模式下隐藏该行。
    translated_dir_tip = self._t("desc_render_replace_translated_images_dir")
    self.translated_images_dir_label = CaptionLabel(
        self._t("label_replace_translated_images_dir") + ":"
    )
    self.translated_images_dir_label.setToolTip(translated_dir_tip)
    task_layout.addWidget(self.translated_images_dir_label, 2, 0)
    self.translated_images_dir_input = LineEdit()
    self.translated_images_dir_input.setPlaceholderText(
        "manga_translator_work/translated_images"
    )
    self.translated_images_dir_input.setToolTip(translated_dir_tip)
    self.translated_images_dir_input.setClearButtonEnabled(True)
    try:
        initial_translated_dir = str(
            self.config_service.get_config().render.replace_translated_images_dir or ""
        )
    except Exception:
        initial_translated_dir = ""
    self.translated_images_dir_input.setText(initial_translated_dir)
    task_layout.addWidget(self.translated_images_dir_input, 2, 1, 1, 3)
    self.translated_images_dir_browse_button = PushButton(self._t("Browse..."))
    self.translated_images_dir_open_button = PushButton(self._t("Open"))
    task_layout.addWidget(self.translated_images_dir_browse_button, 2, 4)
    task_layout.addWidget(self.translated_images_dir_open_button, 2, 5)
    order_match_tip = self._t("desc_render_replace_translation_match_by_order")
    self.replace_match_by_order_checkbox = CheckBox(
        self._t("label_replace_translation_match_by_order")
    )
    self.replace_match_by_order_checkbox.setToolTip(order_match_tip)
    try:
        initial_match_by_order = bool(
            self.config_service.get_config().render.replace_translation_match_by_order
        )
    except Exception:
        initial_match_by_order = False
    self.replace_match_by_order_checkbox.setChecked(initial_match_by_order)
    task_layout.addWidget(self.replace_match_by_order_checkbox, 3, 1, 1, 3)
    for widget in (
        self.translated_images_dir_label,
        self.translated_images_dir_input,
        self.translated_images_dir_browse_button,
        self.translated_images_dir_open_button,
        self.replace_match_by_order_checkbox,
    ):
        widget.setVisible(False)

    self.workflow_mode_label = CaptionLabel(self._t("Translation Workflow Mode:"))
    task_layout.addWidget(self.workflow_mode_label, 4, 0)
    self.workflow_mode_combo = ComboBox()
    self.workflow_mode_combo.addItems(
        [self._t(spec.label_key) for spec in WORKFLOW_SPECS]
    )
    task_layout.addWidget(self.workflow_mode_combo, 4, 1, 1, 2)
    self.workflow_mode_hint_label = CaptionLabel(
        self._t("Choose translation workflow mode before starting the task.")
    )
    self.workflow_mode_hint_label.setWordWrap(False)
    self.workflow_mode_hint_label.setToolTip(self.workflow_mode_hint_label.text())
    task_layout.addWidget(self.workflow_mode_hint_label, 4, 3, 1, 2)
    self.start_button = PrimaryPushButton(self._t("Start Translation"))
    self.start_button.setFixedHeight(36)
    task_layout.addWidget(self.start_button, 4, 5)
    page_layout.addWidget(task_card, 0)
    self.translation_task_card = task_card

    self.add_files_button.clicked.connect(self._trigger_add_files)
    self.add_folder_button.clicked.connect(self.controller.add_folder)
    self.clear_list_button.clicked.connect(self.file_workspace.clear_action)
    self.file_workspace.selected_remove_requested.connect(
        lambda paths: [self.controller.remove_file(path) for path in paths]
    )
    self.file_workspace.clear_requested.connect(self.controller.clear_file_list)
    self.file_workspace.selection_count_changed.connect(
        lambda count: self.clear_list_button.setText(
            self._t("Clear Selected") if count else self._t("Clear List")
        )
    )
    self.browse_button.clicked.connect(self.controller.select_output_folder)
    self.open_button.clicked.connect(self.controller.open_output_folder)
    self.translated_images_dir_input.editingFinished.connect(
        self._commit_translated_images_dir
    )
    self.translated_images_dir_browse_button.clicked.connect(
        self._browse_translated_images_dir
    )
    self.translated_images_dir_open_button.clicked.connect(
        self._open_translated_images_dir
    )
    self.replace_match_by_order_checkbox.stateChanged.connect(
        self._on_replace_match_by_order_changed
    )
    self.start_button.clicked.connect(self.controller.start_backend_task)
    self.workflow_mode_combo.currentIndexChanged.connect(self._on_workflow_mode_changed)

    return page


def sync_translated_images_dir_from_config(self) -> None:
    """将配置中的译文图片目录同步到任务面板输入框。"""
    widget = getattr(self, "translated_images_dir_input", None)
    if widget is None:
        return
    try:
        value = str(
            self.config_service.get_config().render.replace_translated_images_dir or ""
        )
    except Exception:
        value = ""
    if widget.text().strip() != value.strip():
        widget.blockSignals(True)
        try:
            widget.setText(value)
        finally:
            widget.blockSignals(False)


def commit_translated_images_dir(self, value=None) -> None:
    """提交任务面板中的译文图片目录并持久化到 render 配置。"""
    widget = getattr(self, "translated_images_dir_input", None)
    if widget is None:
        return
    text = widget.text() if value is None else str(value)
    text = text.strip()
    if widget.text() != text:
        widget.blockSignals(True)
        try:
            widget.setText(text)
        finally:
            widget.blockSignals(False)
    self.setting_changed.emit("render.replace_translated_images_dir", text)


def sync_replace_match_by_order_from_config(self) -> None:
    """将配置中的按文件顺序匹配开关同步到任务面板。"""
    checkbox = getattr(self, "replace_match_by_order_checkbox", None)
    if checkbox is None:
        return
    try:
        value = bool(
            self.config_service.get_config().render.replace_translation_match_by_order
        )
    except Exception:
        value = False
    if checkbox.isChecked() != value:
        checkbox.blockSignals(True)
        try:
            checkbox.setChecked(value)
        finally:
            checkbox.blockSignals(False)


def on_replace_match_by_order_changed(self, state=None) -> None:
    """提交任务面板中的按文件顺序匹配开关并持久化。"""
    checkbox = getattr(self, "replace_match_by_order_checkbox", None)
    if checkbox is None:
        return
    self.setting_changed.emit(
        "render.replace_translation_match_by_order", bool(checkbox.isChecked())
    )


def browse_translated_images_dir(self) -> None:
    """为当前任务的替换翻译选择译文图片目录。"""
    widget = getattr(self, "translated_images_dir_input", None)
    if widget is None:
        return
    current = widget.text().strip()
    start_dir = current if current and os.path.isdir(current) else ""
    if not start_dir:
        output_widget = getattr(self, "output_folder_input", None)
        output_dir = output_widget.text().strip() if output_widget is not None else ""
        if output_dir and os.path.isdir(output_dir):
            start_dir = output_dir
    parent = self._dialog_parent() if hasattr(self, "_dialog_parent") else None
    directory = QFileDialog.getExistingDirectory(
        parent, self._t("Select Folder"), start_dir
    )
    if directory:
        widget.setText(directory)
        commit_translated_images_dir(self, directory)


def open_translated_images_dir(self) -> None:
    """在资源管理器中打开当前指定的译文图片目录。"""
    widget = getattr(self, "translated_images_dir_input", None)
    if widget is None:
        return
    path = widget.text().strip()
    if not path or not os.path.isdir(path):
        logger = getattr(getattr(self, "controller", None), "logger", None)
        if logger is not None:
            logger.warning(f"Translated images path is not a valid directory: {path}")
        return
    try:
        if sys.platform == "win32":
            os.startfile(os.path.realpath(path))
        elif sys.platform == "darwin":
            subprocess.run(["open", path])
        else:
            subprocess.run(["xdg-open", path])
    except Exception as exc:
        logger = getattr(getattr(self, "controller", None), "logger", None)
        if logger is not None:
            logger.error(f"Failed to open translated images folder: {exc}")
