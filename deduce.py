# birdclef_gui.py
import sys
import os
import torch
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QFileDialog,
                             QTextEdit, QProgressBar, QMessageBox, QGroupBox,
                             QFormLayout, QDoubleSpinBox, QCheckBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from inference import BirdCLEFInference  # 导入修复后的推理类

class InferenceThread(QThread):
    """推理线程，防止界面卡死"""
    finished = pyqtSignal(list)   # 返回结果列表 [(species, conf), ...]
    error = pyqtSignal(str)        # 错误信息

    def __init__(self, inferencer, audio_path, use_window, window_sec, overlap_sec, threshold):
        super().__init__()
        self.inferencer = inferencer
        self.audio_path = audio_path
        self.use_window = use_window
        self.window_sec = window_sec
        self.overlap_sec = overlap_sec
        self.threshold = threshold

    def run(self):
        try:
            if self.use_window:
                results = self.inferencer.predict_audio(
                    self.audio_path,
                    window_sec=self.window_sec,
                    overlap_sec=self.overlap_sec,
                    threshold=self.threshold
                )
            else:
                results = self.inferencer.predict_audio_simple(self.audio_path, threshold=self.threshold)
            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BirdCLEF 鸟类声纹识别系统")
        self.setMinimumSize(700, 500)

        self.inferencer = None   # 推理器实例
        self.audio_path = None

        self.initUI()

        # 尝试自动加载当前目录下的 best_model.pth
        if os.path.exists("best_model.pth"):
            self.load_model("best_model.pth")
        else:
            self.statusBar().showMessage("未找到模型文件，请手动加载")


    def initUI(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # ---- 模型加载区域 ----
        model_group = QGroupBox("模型加载")
        model_layout = QHBoxLayout()
        self.model_label = QLabel("未加载模型")
        self.model_label.setStyleSheet("color: red;")
        self.load_model_btn = QPushButton("加载模型文件 (.pth)")
        self.load_model_btn.clicked.connect(self.select_model)
        model_layout.addWidget(self.model_label)
        model_layout.addWidget(self.load_model_btn)
        model_group.setLayout(model_layout)
        main_layout.addWidget(model_group)

        # ---- 音频选择区域 ----
        audio_group = QGroupBox("音频选择")
        audio_layout = QHBoxLayout()
        self.audio_label = QLabel("未选择音频文件")
        self.audio_label.setStyleSheet("color: gray;")
        self.select_audio_btn = QPushButton("选择音频文件")
        self.select_audio_btn.clicked.connect(self.select_audio)
        audio_layout.addWidget(self.audio_label)
        audio_layout.addWidget(self.select_audio_btn)
        audio_group.setLayout(audio_layout)
        main_layout.addWidget(audio_group)

        # ---- 推理参数区域 ----
        param_group = QGroupBox("推理参数")
        param_layout = QFormLayout()

        self.use_window_cb = QCheckBox("使用滑动窗口（推荐长音频）")
        self.use_window_cb.setChecked(True)
        param_layout.addRow(self.use_window_cb)

        self.window_sec_spin = QDoubleSpinBox()
        self.window_sec_spin.setRange(1.0, 30.0)
        self.window_sec_spin.setValue(5.0)
        self.window_sec_spin.setSingleStep(0.5)
        self.window_sec_spin.setToolTip("滑动窗口时长（秒）")
        param_layout.addRow("窗口时长 (秒):", self.window_sec_spin)

        self.overlap_sec_spin = QDoubleSpinBox()
        self.overlap_sec_spin.setRange(0.0, 10.0)
        self.overlap_sec_spin.setValue(2.5)
        self.overlap_sec_spin.setSingleStep(0.5)
        self.overlap_sec_spin.setToolTip("窗口重叠时长（秒），0表示不重叠")
        param_layout.addRow("重叠时长 (秒):", self.overlap_sec_spin)

        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 1.0)
        self.threshold_spin.setValue(0.5)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setToolTip("置信度阈值，高于此值才会输出")
        param_layout.addRow("置信度阈值:", self.threshold_spin)

        param_group.setLayout(param_layout)
        main_layout.addWidget(param_group)

        # ---- 识别按钮和进度条 ----
        btn_layout = QHBoxLayout()
        self.recognize_btn = QPushButton("开始识别")
        self.recognize_btn.clicked.connect(self.start_recognition)
        self.recognize_btn.setEnabled(False)  # 初始不可用
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        btn_layout.addWidget(self.recognize_btn)
        btn_layout.addWidget(self.progress_bar)
        main_layout.addLayout(btn_layout)

        # ---- 结果显示区域 ----
        result_group = QGroupBox("识别结果")
        result_layout = QVBoxLayout()
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText("识别结果将显示在这里...")
        result_layout.addWidget(self.result_text)
        result_group.setLayout(result_layout)
        main_layout.addWidget(result_group)

        # 状态栏
        self.statusBar().showMessage("就绪")

    def select_model(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择模型文件", "", "PyTorch Model (*.pth)")
        if file_path:
            self.load_model(file_path)

    def load_model(self, model_path):
        """加载模型，创建推理器"""
        try:
            self.statusBar().showMessage("正在加载模型，请稍候...")
            self.inferencer = BirdCLEFInference(model_path)
            self.model_label.setText(f"已加载: {os.path.basename(model_path)}")
            self.model_label.setStyleSheet("color: green;")
            self.statusBar().showMessage("模型加载成功")
            if self.audio_path:
                self.recognize_btn.setEnabled(True)
        except Exception as e:
            QMessageBox.critical(self, "加载失败", f"模型加载出错：{str(e)}")
            self.model_label.setText("加载失败")
            self.model_label.setStyleSheet("color: red;")
            self.statusBar().showMessage("模型加载失败")
            self.recognize_btn.setEnabled(False)

    def select_audio(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择音频文件", "",
            "音频文件 (*.wav *.ogg *.mp3 *.flac);;所有文件 (*.*)"
        )
        if file_path:
            self.audio_path = file_path
            self.audio_label.setText(os.path.basename(file_path))
            self.audio_label.setStyleSheet("color: green;")
            if self.inferencer is not None:
                self.recognize_btn.setEnabled(True)
            else:
                self.recognize_btn.setEnabled(False)
                self.statusBar().showMessage("请先加载模型")
        else:
            self.audio_path = None
            self.audio_label.setText("未选择音频文件")
            self.audio_label.setStyleSheet("color: gray;")
            self.recognize_btn.setEnabled(False)

    def start_recognition(self):
        if self.inferencer is None:
            QMessageBox.warning(self, "警告", "请先加载模型文件")
            return
        if self.audio_path is None:
            QMessageBox.warning(self, "警告", "请先选择音频文件")
            return

        use_window = self.use_window_cb.isChecked()
        window_sec = self.window_sec_spin.value()
        overlap_sec = self.overlap_sec_spin.value()
        threshold = self.threshold_spin.value()

        self.recognize_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # 不确定进度时显示忙动画
        self.result_text.clear()
        self.result_text.append("正在识别，请稍候...")
        self.statusBar().showMessage("识别中...")

        self.thread = InferenceThread(self.inferencer, self.audio_path, use_window,
                                      window_sec, overlap_sec, threshold)
        self.thread.finished.connect(self.on_recognition_finished)
        self.thread.error.connect(self.on_recognition_error)
        self.thread.start()

    def on_recognition_finished(self, results):
        self.progress_bar.setVisible(False)
        self.recognize_btn.setEnabled(True)
        self.result_text.clear()
        if not results:
            self.result_text.append("未检测到任何物种（置信度低于阈值）")
        else:
            self.result_text.append("识别结果（按置信度从高到低）：\n")
            for species, conf in results:
                self.result_text.append(f"{species}:  {conf:.4f}")
        self.statusBar().showMessage("识别完成")

    def on_recognition_error(self, err_msg):
        self.progress_bar.setVisible(False)
        self.recognize_btn.setEnabled(True)
        self.result_text.clear()
        self.result_text.append(f"识别出错：{err_msg}")
        self.statusBar().showMessage("识别失败")
        QMessageBox.critical(self, "识别错误", err_msg)

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()