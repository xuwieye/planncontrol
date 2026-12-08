"""Controller system codes, NOT joint-error bit masks. Pure formatting, no device actions.

Source (Gen3): https://develop.realman-robotics.com/robot/json/errorList/
"""
SOURCE='https://develop.realman-robotics.com/robot/json/errorList/'


def describe_controller_alarms(codes):
    result=[]
    for value in codes:
        if value in (0,'0',None,''):continue
        try:code=int(value,0) if isinstance(value,str) and value.lower().startswith('0x') else int(value)
        except (ValueError,TypeError):code=None
        item={'raw':value,'code':code,'hex':f'0x{code:04X}' if code is not None else None}
        if code==20488:
            item.update(name='控制器欠压',advice='检查底盘电池电量、DC-DC输出及电源接头/压降；'
                '供电恢复稳定并排除故障后，在示教器或①手动清除历史报警，读回无报警后重新确认执行。'
                '不会自动清错、上电或重试运动。',source=SOURCE)
        elif code==4119:
            item.update(name='系统外受力数据校验失败',advice='第三代控制器在启动力控功能或执行六维力拖动示教前，'
                '检测到系统外受力超出正常范围。先检查刷头接触预载、夹持或线缆拉拽，以及当前工具重量、重心和标定配置；'
                '按官方说明，使用当前实际安装工具，在示教器“配置→机械臂配置→力传感器配置”重新执行六维力重心计算标定。'
                '确认工具无外部接触载荷后，手动清除报警并读回确认无报警，再由操作者重新发起请求。'
                '软件不自动清零、标定、清错、上电或重试运动。',source=SOURCE)
        else:item.update(name='控制器报警（请对照官方错误码）',advice='先排除报警原因，再手动清除并读回确认；不绕过报警执行。',source=SOURCE)
        result.append(item)
    return result


def alarm_text(codes):
    return '；'.join(f'{row["raw"]}（{row["hex"] or "未知编码"}）{row["name"]}：{row["advice"]}'
        for row in describe_controller_alarms(codes))
