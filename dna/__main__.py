from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
from PySide6.QtCore import QThread, Signal, Qt, QUrl
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,
 QLabel,QPushButton,QTextEdit,QFileDialog,QCheckBox,QSpinBox,QMessageBox,QSlider,QLineEdit,
 QListWidget,QListWidgetItem,QProgressBar)
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput

from .engine import analyse, generate_pack

class Waveform(QWidget):
    selectionChanged = Signal(float, float)
    def __init__(self):
        super().__init__(); self.setMinimumHeight(105); self.setMouseTracking(True)
        self.peaks=np.zeros(800,dtype=np.float32); self.start=.0; self.end=1.0; self.playhead=0.0; self.drag=None
    def set_audio(self,path):
        info=sf.info(path); total=info.frames; bins=len(self.peaks)
        values=[]
        with sf.SoundFile(path) as f:
            for i in range(bins):
                a=int(i*total/bins); b=max(a+1,int((i+1)*total/bins))
                f.seek(a); chunk=f.read(min(b-a,2048),dtype="float32",always_2d=True)
                values.append(float(np.max(np.abs(chunk))) if chunk.size else 0)
        self.peaks=np.asarray(values,dtype=np.float32); self.start=0.; self.end=1.; self.update()
    def set_selection(self,a,b):
        self.start=max(0,min(.999,a)); self.end=max(self.start+.001,min(1,b)); self.update()
    def paintEvent(self,event):
        p=QPainter(self); p.fillRect(self.rect(),Qt.GlobalColor.black)
        w=self.width(); h=self.height(); mid=h//2
        p.setPen(QPen(Qt.GlobalColor.gray,1))
        for i,v in enumerate(self.peaks):
            x=int(i*w/len(self.peaks)); amp=max(2,int(v*(h*.42)))
            p.drawLine(x,mid-amp,x,mid+amp)
        x1=int(self.start*w); x2=int(self.end*w)
        p.fillRect(x1,0,max(1,x2-x1),h,Qt.GlobalColor.white if False else Qt.GlobalColor.transparent)
        p.setPen(QPen(Qt.GlobalColor.white,2)); p.drawRect(x1,2,max(2,x2-x1),h-5)
        p.drawLine(x1,0,x1,h); p.drawLine(x2,0,x2,h)
        px=int(self.playhead*w); p.setPen(QPen(Qt.GlobalColor.white,2,Qt.PenStyle.DotLine)); p.drawLine(px,0,px,h)
    def mousePressEvent(self,e):
        x=max(0,min(1,e.position().x()/max(1,self.width())))
        self.drag="start" if abs(x-self.start)<abs(x-self.end) else "end"
        self._move(x)
    def mouseMoveEvent(self,e):
        if self.drag: self._move(max(0,min(1,e.position().x()/max(1,self.width()))))
    def mouseReleaseEvent(self,e): self.drag=None
    def _move(self,x):
        if self.drag=="start": self.start=min(x,self.end-.01)
        else: self.end=max(x,self.start+.01)
        self.start=max(0,self.start); self.end=min(1,self.end)
        self.update(); self.selectionChanged.emit(self.start,self.end)

class Worker(QThread):
    done=Signal(dict); error=Signal(str)
    def __init__(self,path,start,end): super().__init__(); self.path=path; self.start_s=start; self.end_s=end
    def run(self):
        try: self.done.emit(analyse(self.path,self.start_s,self.end_s))
        except Exception as e: self.error.emit(str(e))

class Window(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("DNA by EXODUS"); self.resize(1050,760)
        self.data=None; self.path=None; self.duration=0
        self.player=QMediaPlayer(self); self.audio=QAudioOutput(self)
        self.player.setAudioOutput(self.audio); self.audio.setVolume(0.8)
        self.player.positionChanged.connect(self.playback_position)
        self.player.durationChanged.connect(self.playback_duration)
        w=QWidget(); lay=QVBoxLayout(w); lay.setSpacing(10)
        h=QLabel("DNA by EXODUS"); h.setStyleSheet("font-size:42px;font-weight:900;letter-spacing:5px")
        sub=QLabel("BY EXODUS  /  SOUND EXTRACTION & RECONSTRUCTION")
        sub.setStyleSheet("color:#aaa;letter-spacing:2px")
        lay.addWidget(h); lay.addWidget(sub)
        self.status=QLabel("START HERE  •  Import a track, choose a section if you want, then analyse and generate.")
        self.status.setStyleSheet("color:#bbb;padding:5px")
        lay.addWidget(self.status)
        row=QHBoxLayout(); b=QPushButton("1  ·  IMPORT TRACK"); b.clicked.connect(self.pick); row.addWidget(b)
        self.file=QLabel("No track loaded"); row.addWidget(self.file,1); lay.addLayout(row)
        self.wave=Waveform(); lay.addWidget(self.wave)
        self.times=QLabel("2  ·  SELECT A SECTION  (optional — drag the waveform edges, or use the full track)"); lay.addWidget(self.times)
        self.wave.selectionChanged.connect(self.selection_changed)
        row=QHBoxLayout()
        self.playhead=QSlider(Qt.Orientation.Horizontal); self.playhead.setRange(0,1000); self.playhead.setValue(0)
        self.playhead.setToolTip("Scrub through the reference track")
        row.addWidget(QLabel("SCRUB")); row.addWidget(self.playhead,1); lay.addLayout(row)
        row=QHBoxLayout()
        self.ab=QPushButton("3  ·  ANALYSE & GENERATE"); self.ab.setEnabled(False); self.ab.clicked.connect(self.run_analysis); row.addWidget(self.ab)
        full=QPushButton("USE FULL TRACK"); full.clicked.connect(self.full_track); row.addWidget(full)
        lay.addLayout(row)
        self.out=QTextEdit(); self.out.setReadOnly(True); self.out.setPlaceholderText("Kick, bass and synth analysis results appear here."); lay.addWidget(self.out,1)
        lay.addWidget(QLabel("RECREATE ORIGINAL SOUNDS"))
        row=QHBoxLayout()
        self.k=QCheckBox("KICK"); self.k.setChecked(True)
        self.bass=QCheckBox("BASS"); self.bass.setChecked(True)
        self.s=QCheckBox("SYNTH"); self.s.setChecked(True)
        for x in (self.k,self.bass,self.s): row.addWidget(x)
        row.addWidget(QLabel("Variations")); self.n=QSpinBox(); self.n.setRange(1,16); self.n.setValue(5); row.addWidget(self.n)
        self.gb=QPushButton("REGENERATE VARIATIONS"); self.gb.setEnabled(False); self.gb.clicked.connect(self.generate); row.addWidget(self.gb)
        lay.addLayout(row)
        lay.addWidget(QLabel("YOUR SOUNDS  ·  Select a sound, preview it, then keep or throw it away"))
        self.results=QListWidget(); self.results.setMinimumHeight(150); self.results.currentItemChanged.connect(self.result_selected)
        lay.addWidget(self.results)
        self.playback=QProgressBar(); self.playback.setRange(0,1000); self.playback.setValue(0)
        self.playback.setTextVisible(False); self.playback.setFixedHeight(5)
        self.playback.setStyleSheet("QProgressBar{background:#292018;border:0;border-radius:2px} QProgressBar::chunk{background:#ff4a12;border-radius:2px}")
        lay.addWidget(self.playback)
        action_row=QHBoxLayout()
        self.preview=QPushButton("▶ PREVIEW"); self.preview.setEnabled(False); self.preview.clicked.connect(self.preview_sound)
        self.throw=QPushButton("🗑 THROW AWAY"); self.throw.setEnabled(False); self.throw.clicked.connect(self.throw_away)
        self.like=QPushButton("👍 KEEP / LIKE"); self.like.setEnabled(False); self.like.clicked.connect(self.like_sound)
        action_row.addWidget(self.preview); action_row.addWidget(self.throw); action_row.addWidget(self.like)
        lay.addLayout(action_row)
        save_row=QHBoxLayout()
        save_row.addWidget(QLabel("SAVE WAVS TO"))
        default_folder=str(Path.home()/"Documents"/"DNA by EXODUS"/"Sound Packs")
        self.save_path=QLineEdit(default_folder)
        self.save_path.setPlaceholderText("Choose where generated WAV files will be saved")
        save_row.addWidget(self.save_path,1)
        browse=QPushButton("BROWSE…"); browse.clicked.connect(self.choose_save_folder)
        save_row.addWidget(browse)
        lay.addLayout(save_row)
        note=QLabel("Offline • CPU-first • Only generated sounds are exported • Original audio is not exported as stems")
        note.setStyleSheet("color:#888"); lay.addWidget(note)
        self.setCentralWidget(w)
        self.setStyleSheet("""
        QMainWindow,QWidget{background:#101010;color:#eee}
        QPushButton{background:#202020;color:#fff;padding:11px;border:1px solid #777;border-radius:5px;font-weight:600}
        QPushButton:hover{border:1px solid white;background:#303030}
        QTextEdit{background:#171717;border:1px solid #555;padding:8px}
        QSlider::groove:horizontal{height:7px;background:#444;border-radius:3px}
        QSlider::handle:horizontal{width:15px;background:white;margin:-6px 0;border-radius:7px}
        """)
    def pick(self):
        p,_=QFileDialog.getOpenFileName(self,"Select reference","","Audio (*.wav *.flac *.ogg *.aif *.aiff)")
        if p:
            try:
                self.path=p; self.duration=float(sf.info(p).duration); self.wave.set_audio(p)
                self.file.setText(Path(p).name); self.ab.setEnabled(True); self.data=None; self.gb.setEnabled(False)
                self.selection_changed(0,1); self.status.setText("Drag across the waveform to choose the section to analyse.")
            except Exception as e: self.fail(str(e))
    def selection_changed(self,a,b):
        if self.duration:
            self.times.setText(f"Selected: {self.stamp(a*self.duration)} – {self.stamp(b*self.duration)}  ({b-a:.1%} of track)")
    def stamp(self,s):
        m=int(s//60); return f"{m:02d}:{s-m*60:06.3f}"
    def full_track(self):
        self.wave.set_selection(0,1); self.selection_changed(0,1)
    def run_analysis(self):
        a,b=self.wave.start,self.wave.end
        if not self.path or b-a<.01: return
        self.ab.setEnabled(False); self.gb.setEnabled(False)
        self.status.setText("Analysing your selection… DNA will generate the sounds automatically.")
        self.worker=Worker(self.path,a*self.duration,b*self.duration)
        self.worker.done.connect(self.show_analysis); self.worker.error.connect(self.fail); self.worker.start()
    def show_analysis(self,d):
        self.data=d
        self.out.setPlainText(
            "REFERENCE DNA — SELECTED SECTION\n"
            f"Analysed: {self.stamp(d['selection_start'])} – {self.stamp(d['selection_end'])} ({d['duration']:.2f}s)\n"
            f"Approx. tonal centre: {d['key']}\n"
            f"Low / mid / high energy: {d['low']:.1%} / {d['mid']:.1%} / {d['high']:.1%}\n"
            f"Spectral brightness: {d['brightness']:.0f} Hz\n"
            f"Transient activity: {d['transient']:.3f}\n"
            f"Low-band pulse variation: {d['low_pulse']:.3f}\n\n"
            "Measurements describe the selected mix section and guide original sound generation. "
            "The original track is not exported or saved as separated stems."
        )
        self.status.setText("Analysis complete. Generating your sounds…")
        self.ab.setEnabled(True)
        self.generate()
    def choose_save_folder(self):
        current=self.save_path.text().strip() or str(Path.home())
        folder=QFileDialog.getExistingDirectory(self,"Choose WAV export folder",current)
        if folder: self.save_path.setText(folder)
    def generate(self):
        kinds=[name for name,box in (("kick",self.k),("bass",self.bass),("synth",self.s)) if box.isChecked()]
        if not kinds: QMessageBox.information(self,"DNA by EXODUS","Select kick, bass or synth."); return
        folder=Path(self.save_path.text().strip()).expanduser()
        if not self.save_path.text().strip():
            QMessageBox.information(self,"DNA","Choose a folder for the generated WAV files.")
            return
        try:
            made=generate_pack(self.data,kinds,self.n.value(),folder)
            self.player.stop(); self.results.clear()
            for path in made:
                item=QListWidgetItem(f"{path.parent.name}  |  {path.name}")
                item.setData(Qt.ItemDataRole.UserRole,str(path)); self.results.addItem(item)
            if made: self.results.setCurrentRow(0)
            QMessageBox.information(self,"DNA",f"Generated {len(made)} WAV files. Preview each one, then like or throw away the ones you don't want.")
        except Exception as e: self.fail(str(e))
    def result_selected(self,current,previous):
        enabled=current is not None
        self.preview.setEnabled(enabled); self.throw.setEnabled(enabled); self.like.setEnabled(enabled)
        if current is not None:
            self.preview_sound()
    def playback_duration(self,duration):
        if duration>0:
            self.playback.setValue(min(1000,int(self.player.position()*1000/duration)))
        else:
            self.playback.setValue(0)
    def playback_position(self,position):
        duration=self.player.duration()
        self.playback.setValue(min(1000,int(position*1000/duration)) if duration>0 else 0)
    def preview_sound(self):
        item=self.results.currentItem()
        if not item: return
        path=Path(item.data(Qt.ItemDataRole.UserRole))
        if path.exists():
            self.playback.setValue(0)
            self.player.stop(); self.player.setSource(QUrl.fromLocalFile(str(path))); self.player.play()
    def throw_away(self):
        item=self.results.currentItem()
        if not item: return
        path=Path(item.data(Qt.ItemDataRole.UserRole)); self.player.stop()
        try:
            if path.exists(): path.unlink()
            self.results.takeItem(self.results.row(item))
            self.status.setText(f"Thrown away: {path.name}  ·  Select another sound to continue.")
        except Exception as e: self.fail(str(e))
    def like_sound(self):
        item=self.results.currentItem()
        if not item: return
        path=Path(item.data(Qt.ItemDataRole.UserRole))
        try:
            liked=path.parent.parent/"LIKED"; liked.mkdir(parents=True,exist_ok=True)
            destination=liked/path.name
            if destination.exists():
                n=2
                while (liked/f"{path.stem}_{n}{path.suffix}").exists(): n+=1
                destination=liked/f"{path.stem}_{n}{path.suffix}"
            self.player.stop(); path.replace(destination)
            item.setData(Qt.ItemDataRole.UserRole,str(destination))
            item.setText(f"👍 LIKED  |  {destination.name}")
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            self.status.setText(f"Added to LIKED: {destination.name}")
        except Exception as e: self.fail(str(e))
    def fail(self,msg):
        self.status.setText("Operation failed."); self.ab.setEnabled(True)
        QMessageBox.critical(self,"EXODUS error",msg)

app=QApplication(sys.argv); win=Window(); win.show(); sys.exit(app.exec())
