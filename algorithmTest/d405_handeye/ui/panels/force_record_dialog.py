"""Select >=3 real capture files across run directories; offline filesystem only."""
from pathlib import Path
from itertools import chain
from PyQt5 import QtCore,QtWidgets
from cleanbot_hardware.force_record_import import describe,find_records


class RecordScan(QtCore.QThread):
    rows=QtCore.pyqtSignal(object)
    failed=QtCore.pyqtSignal(str)
    def __init__(self,parent,root=None,paths=()):
        super().__init__(parent);self.root=root;self.paths=list(paths)

    def run(self):
        batch=[]
        try:
            candidates=chain(self.paths,find_records(self.root,self.isInterruptionRequested)) if self.root else self.paths
            for path in candidates:
                if self.isInterruptionRequested():break
                batch.append(describe(path))
                if len(batch)>=20:self.rows.emit(batch);batch=[]
        except Exception as error:self.failed.emit(type(error).__name__+': '+str(error))
        finally:
            if batch:self.rows.emit(batch)


class ForceRecordDialog(QtWidgets.QDialog):
    def __init__(self,parent,root,paths=()):
        super().__init__(parent);self.root=Path(root);self.worker=None;self.entries={};self._closing=False;self._scan_error=''
        self.setWindowTitle('跨文件夹选择六维力采集记录');self.resize(1100,620)
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint,True)
        layout=QtWidgets.QVBoxLayout(self)
        note=QtWidgets.QLabel('每次采集保存在独立子目录。这里自动扫描采集根目录；勾选至少3个不同姿态的记录，再导入分析。可多次追加其他目录或文件，无需复制改名。缺少结束确认的原始样本可以分析，但不作为完整验证通过。')
        note.setWordWrap(True);layout.addWidget(note)
        bar=QtWidgets.QHBoxLayout();layout.addLayout(bar);self.scan_buttons=[]
        for text,callback in (('添加目录（包含子目录）',self.add_folder),('追加文件（可多次跨目录）',self.add_files),
                              ('全部勾选可用记录',lambda:self.check_all(True)),('取消全部勾选',lambda:self.check_all(False))):
            button=QtWidgets.QPushButton(text);button.clicked.connect(callback);bar.addWidget(button);self.scan_buttons.append(button)
        self.table=QtWidgets.QTreeWidget();self.table.setHeaderLabels(['使用','姿态标签','采集目录 / 时间','样本数','记录状态','完整路径'])
        self.table.setRootIsDecorated(False);self.table.setAlternatingRowColors(True);self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setColumnWidth(0,45);self.table.setColumnWidth(1,120);self.table.setColumnWidth(2,220)
        self.table.setColumnWidth(3,65);self.table.setColumnWidth(4,220);self.table.setColumnWidth(5,500)
        self.table.itemChanged.connect(self.update_selection);layout.addWidget(self.table,1)
        self.status=QtWidgets.QLabel();self.status.setWordWrap(True);layout.addWidget(self.status)
        self.count=QtWidgets.QLabel('已勾选0份，至少需要3份。');layout.addWidget(self.count)
        actions=QtWidgets.QHBoxLayout();layout.addLayout(actions)
        self.ok=QtWidgets.QPushButton('导入并分析 / 验证所选记录（不运动）');self.ok.setEnabled(False);self.ok.clicked.connect(self.accept);actions.addWidget(self.ok)
        self.cancel=QtWidgets.QPushButton('取消');self.cancel.clicked.connect(self.reject);actions.addWidget(self.cancel)
        self._initial_paths=list(paths)
        QtCore.QTimer.singleShot(0,self.initial_scan)

    def initial_scan(self):
        if self._closing:return
        if self.root.is_dir():self.start_scan(root=self.root,paths=self._initial_paths)
        elif self._initial_paths:self.start_scan(paths=self._initial_paths)
        else:self.status.setText('默认采集目录尚不存在，请添加保存真实采集记录的目录。')

    def start_scan(self,root=None,paths=()):
        if self.worker is not None or self._closing:return
        self._scan_error='';self.status.setText('正在后台扫描：'+str(root or '所选文件')+'；仅读取文件，不连接机械臂。')
        for button in self.scan_buttons:button.setEnabled(False)
        self.worker=RecordScan(self,root,paths);self.worker.rows.connect(self.add_rows)
        self.worker.failed.connect(self.scan_failed);self.worker.finished.connect(self.scan_finished)
        self.update_selection();self.worker.start()

    def add_rows(self,rows):
        for row in rows:
            path=row['path']
            previous=self.entries.get(path)
            checked=bool(previous and previous[0].checkState(0)==QtCore.Qt.Checked)
            item=previous[0] if previous else QtWidgets.QTreeWidgetItem()
            item.setFlags(QtCore.Qt.ItemIsEnabled|QtCore.Qt.ItemIsSelectable|
                (QtCore.Qt.ItemIsUserCheckable if row['eligible'] else QtCore.Qt.NoItemFlags))
            for col,text in enumerate(('',row['pose'],row['run'],row['samples'],row['status'],path)):
                item.setText(col,text);item.setToolTip(col,row['status']+'\n'+path)
            item.setCheckState(0,QtCore.Qt.Checked if checked and row['eligible'] else QtCore.Qt.Unchecked)
            if not previous:self.table.addTopLevelItem(item)
            self.entries[path]=(item,row)
        self.update_selection()

    def scan_failed(self,error):self._scan_error=error

    def scan_finished(self):
        worker=self.worker;self.worker=None
        if worker is not None:worker.deleteLater()
        for button in self.scan_buttons:button.setEnabled(True)
        bad=sum(not row['eligible'] for _,row in self.entries.values())
        self.status.setText(f'已列出{len(self.entries)}份记录，其中{bad}份失败/取消/条件缺失，不能勾选。列表资格不代表补偿通过。'+
            (' 扫描问题：'+self._scan_error if self._scan_error else ''))
        self.update_selection()
        if self._closing:super().reject()

    def selected_paths(self):
        return [path for path,(item,row) in self.entries.items() if row['eligible'] and item.checkState(0)==QtCore.Qt.Checked]

    def update_selection(self,*_):
        count=len(self.selected_paths());self.count.setText(f'已勾选{count}份，至少需要3份不同姿态；缺结束确认的记录仅作分析。')
        self.ok.setEnabled(count>=3 and self.worker is None)

    def check_all(self,checked):
        for item,row in self.entries.values():
            if row['eligible']:item.setCheckState(0,QtCore.Qt.Checked if checked else QtCore.Qt.Unchecked)

    def add_folder(self):
        path=QtWidgets.QFileDialog.getExistingDirectory(self,'选择采集根目录（会扫描全部子目录）',str(self.root))
        if path:self.root=Path(path);self.start_scan(root=self.root)

    def add_files(self):
        paths,_=QtWidgets.QFileDialog.getOpenFileNames(self,'追加真实采集文件；可重复进入其他目录追加',str(self.root),'真实采集 (*.jsonl)')
        if paths:self.start_scan(paths=paths)

    def accept(self):
        if self.worker is None and len(self.selected_paths())>=3:super().accept()

    def cancel_scan_and_close(self):
        if self.worker is not None:
            self._closing=True;self.worker.requestInterruption()
            self.status.setText('正在结束文件扫描，结束后自动关闭；未连接机械臂。');return False
        self.reject();return True

    def reject(self):
        self._closing=True
        if self.worker is not None:self.cancel_scan_and_close();return
        super().reject()

    def closeEvent(self,event):
        if not self.cancel_scan_and_close():event.ignore();return
        event.accept()
