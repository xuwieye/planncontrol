"""Bounded metadata reads for the multi-folder force-record picker; no SDK."""
import json,os
from pathlib import Path

LIMIT=256*1024


def describe(path):
    path=Path(path).resolve()
    row=dict(path=str(path),pose='',run=path.parent.name,samples='未统计',eligible=False,status='')
    try:
        with path.open('rb') as stream:
            first=stream.readline(LIMIT+1)
            if len(first)>LIMIT:raise ValueError('记录头过大')
            stream.seek(0,2);size=stream.tell();stream.seek(max(0,size-LIMIT))
            tail=stream.read(LIMIT).splitlines()
        if not tail:raise ValueError('空文件')
        header=json.loads(first);last=json.loads(tail[-1])
        if not isinstance(header,dict) or not isinstance(last,dict):raise ValueError('记录头尾无效')
        row['pose']=str(header.get('pose_label','未命名'))
        if header.get('event')!='header' or header.get('schema')!='cleanbot.real_force_capture.v1':
            raise ValueError('不是六维力采集JSONL')
        if header.get('source')!='sdk_rm_get_force_data':raise ValueError('不是SDK六维力记录')
        incomplete=last.get('event')=='sample' and last.get('source')=='sdk_rm_get_force_data'
        if last.get('event')!='completed' and not incomplete:raise ValueError('采集失败或记录未完整结束')
        if not incomplete and last.get('cancelled') is not False:raise ValueError('采集已取消')
        if header.get('no_contact_confirmed') is not True:raise ValueError('未声明无接触静止')
        if not incomplete and last.get('frames_unchanged') is not True:raise ValueError('采集前后活动帧不一致')
        if incomplete and type(last.get('sequence')) is int:row['samples']=str(last['sequence'])
        # The sibling report is only a display hint. Full JSONL is checked again
        # by verify_compensation; this list never supplies acceptance evidence.
        report=path.parent/'quality_report.json'
        try:
            if report.stat().st_size<=LIMIT:
                value=json.loads(report.read_text(encoding='utf-8')).get('quality',{}).get('sample_count')
                if type(value) is int and value>=0:row['samples']=str(value)
        except (OSError,ValueError,AttributeError):pass
        row.update(eligible=True,status='缺结束确认，仅可只读分析' if incomplete else '可选择，待完整验证')
    except (OSError,ValueError,TypeError) as error:row['status']=str(error)
    return row


def find_records(root,cancel=lambda:False):
    """Walk selected directories only; never follow directory symlinks."""
    def failed(error):raise error
    for folder,dirs,files in os.walk(root,followlinks=False,onerror=failed):
        if cancel():return
        dirs[:]=sorted(d for d in dirs if not (Path(folder)/d).is_symlink())
        if 'force_capture.jsonl' in files:yield Path(folder)/'force_capture.jsonl'
