from __future__ import annotations
import sys
from pathlib import Path
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,
 QLabel,QPushButton,QTextEdit,QFileDialog,QCheckBox,QSpinBox,QMessageBox)
from .engine import analyse, generate_pack

class Worker(QThread):
    done=Signal(dict); error=Signal(str)
    def __init__(self,path): super().__init__(); self.path=path
    def run(self):
        try: self.done.emit(analyse(self.path))
        except Exception as e: self.error.emit(str(e))

class Window(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("DNA by MIR"); self.resize(820,580)
        self.data=None; self.path=None
        w=QWidget(); lay=QVBoxLayout(w)
        h=QLabel("DNA"); h.setStyleSheet("font-size:42px;font-weight:900")
        sub=QLabel("BY MIR  /  IMPORT. ANALYSE. RECREATE. PRODUCE.")
        sub.setStyleSheet("color:#aaa;letter-spacing:2px")
        lay.addWidget(h); lay.addWidget(sub)
        self.status=QLabel("Import a reference track (WAV recommended)."); lay.addWidget(self.status)
        row=QHBoxLayout(); b=QPushButton("IMPORT REFERENCE"); b.clicked.connect(self.pick); row.addWidget(b)
        self.ab=QPushButton("ANALYSE REFERENCE"); self.ab.setEnabled(False); self.ab.clicked.connect(self.run_analysis); row.addWidget(self.ab); lay.addLayout(row)
        self.out=QTextEdit(); self.out.setReadOnly(True); self.out.setPlaceholderText("Analysis results appear here."); lay.addWidget(self.out,1)
        lay.addWidget(QLabel("GENERATE ORIGINAL SOUNDS"))
        row=QHBoxLayout()
        self.k=QCheckBox("KICK"); self.k.setChecked(True)
        self.bass=QCheckBox("BASS"); self.bass.setChecked(True)
        self.s=QCheckBox("SYNTH"); self.s.setChecked(True)
        for x in (self.k,self.bass,self.s): row.addWidget(x)
        row.addWidget(QLabel("Variations")); self.n=QSpinBox(); self.n.setRange(1,16); self.n.setValue(5); row.addWidget(self.n)
        self.gb=QPushButton("GENERATE WAVS"); self.gb.setEnabled(False); self.gb.clicked.connect(self.generate); row.addWidget(self.gb)
        lay.addLayout(row)
        note=QLabel("Offline • CPU-first • WAV export • No paid API • No cloud processing")
        note.setStyleSheet("color:#888"); lay.addWidget(note)
        self.setCentralWidget(w); self.setStyleSheet("QMainWindow,QWidget{background:#111;color:#eee} QPushButton{background:#292929;padding:10px;border:1px solid #555} QTextEdit{background:#191919;border:1px solid #444}")
    def pick(self):
        p,_=QFileDialog.getOpenFileName(self,"Select reference","","Audio (*.wav *.flac *.ogg *.aif *.aiff)")
        if p: self.path=p; self.status.setText(Path(p).name); self.ab.setEnabled(True)
    def run_analysis(self):
        self.ab.setEnabled(False); self.status.setText("Analysing locally…")
        self.worker=Worker(self.path); self.worker.done.connect(self.show_analysis); self.worker.error.connect(self.fail); self.worker.start()
    def show_analysis(self,d):
        self.data=d
        self.out.setPlainText(
            "REFERENCE DNA — WHOLE MIX ESTIMATES\n"
            f"Duration: {d['duration']:.1f}s    Sample rate: {d['sample_rate']} Hz\n"
            f"Approx. tonal centre: {d['key']}\n"
            f"Low / mid / high energy: {d['low']:.1%} / {d['mid']:.1%} / {d['high']:.1%}\n"
            f"Spectral brightness: {d['brightness']:.0f} Hz\n"
            f"Transient activity: {d['transient']:.3f}\n"
            f"Low-band pulse variation: {d['low_pulse']:.3f}\n\n"
            "These are whole-mix measurements, not isolated stems. They guide original synthesis; "
            "they do not identify or clone the exact source sounds. Local stem separation is a later milestone."
        )
        self.status.setText("Analysis complete."); self.ab.setEnabled(True); self.gb.setEnabled(True)
    def generate(self):
        kinds=[name for name,box in (("kick",self.k),("bass",self.bass),("synth",self.s)) if box.isChecked()]
        if not kinds: QMessageBox.information(self,"DNA","Select kick, bass or synth."); return
        folder=Path.home()/"Documents"/"DNA by MIR"/"Sound Packs"
        try:
            made=generate_pack(self.data,kinds,self.n.value(),folder)
            QMessageBox.information(self,"DNA",f"Exported {len(made)} WAV files to:\n{folder}")
        except Exception as e: self.fail(str(e))
    def fail(self,msg):
        self.status.setText("Operation failed."); self.ab.setEnabled(True)
        QMessageBox.critical(self,"DNA error",msg)

app=QApplication(sys.argv); win=Window(); win.show(); sys.exit(app.exec())
