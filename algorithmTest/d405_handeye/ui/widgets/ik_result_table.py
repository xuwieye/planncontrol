"""Lazy read-only IK rows: never scan all cells to calculate a column width."""
from PyQt5 import QtCore


class IKResultModel(QtCore.QAbstractTableModel):
    HEADERS=('段/点','IK','连线','XYZ偏差mm','角度偏差°','原因','IK调用数')

    def __init__(self,parent=None):
        super().__init__(parent);self.rows=[];self.point_only=False

    def set_rows(self,rows,*,point_only=False):
        # Keep the report's exact row order/data. Formatting is requested only
        # for visible cells; replacing a second report is one model reset.
        self.beginResetModel()
        self.rows=rows
        self.point_only=point_only
        self.endResetModel()

    def rowCount(self,parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self,parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(self,section,orientation,role=QtCore.Qt.DisplayRole):
        if role!=QtCore.Qt.DisplayRole:return None
        if orientation==QtCore.Qt.Horizontal and self.point_only and section==1:return '单点'
        if orientation==QtCore.Qt.Horizontal and 0<=section<len(self.HEADERS):return self.HEADERS[section]
        if orientation==QtCore.Qt.Vertical:return str(section+1)
        return None

    def data(self,index,role=QtCore.Qt.DisplayRole):
        if (not index.isValid() or role not in (QtCore.Qt.DisplayRole,QtCore.Qt.ToolTipRole)
                or not 0<=index.row()<len(self.rows) or not 0<=index.column()<len(self.HEADERS)):return None
        row=self.rows[index.row()];column=index.column()
        if role==QtCore.Qt.ToolTipRole:
            if self.point_only:
                if row['point_checked']:return '单点检查通过'
                return str(row.get('reason','未找到通过单点检查的解'))
            return ('单点与相邻连线通过' if row.get('edge_checked') else
                ('单点检查未通过：' if not row.get('point_checked') else '进入本点的相邻连线未通过：')+str(row.get('reason','没有通过')))
        if column==0:return f'{row["segment"]+1}/{row["index"]+1}'
        if column==1:
            if self.point_only:return '通过' if row['point_checked'] else '未通过' if row['ik_ok'] else '无解'
            return '通过' if row['ik_ok'] else '失败'
        if column==2:return '待测试' if self.point_only else '通过' if row['edge_checked'] else '未通过'
        if column in (3,4):
            delta=row.get('offset_xyz_mm_rpy_deg')
            return str(delta[:3] if column==3 else delta[3:]) if delta is not None else '—'
        if column==6:return str(row.get('ik_calls',0))
        if self.point_only and row['point_checked'] and row.get('endpoint_rejections'):return '自动换解通过'
        return str(row.get('reason') or '')
