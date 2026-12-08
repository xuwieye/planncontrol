"""Prepare only this GUI process's rtprio limit; never run the GUI as root."""
import os
import sys
import subprocess
from .client import RobotError


# A short, isolated helper opens only this fixed kernel device. SCM_RIGHTS
# transfers the open request to the unprivileged GUI, then the helper exits.
# The request disappears on close or process exit; no sysfs setting is changed.
_OPEN_LATENCY_REQUEST = '''
import array,os,socket,struct,sys
fd=os.open('/dev/cpu_dma_latency',os.O_RDWR|os.O_CLOEXEC)
try:
    if os.write(fd,struct.pack('i',0))!=4:raise RuntimeError('Short PM QoS write')
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as channel:
        channel.settimeout(2)
        channel.connect(sys.argv[1])
        channel.sendmsg([b'Q'],[(socket.SOL_SOCKET,socket.SCM_RIGHTS,array.array('i',[fd]))])
finally:os.close(fd)
'''


class CpuLatencyRequest:
    """Keep Jetson's 5ms C7 exit latency out of a 5ms sending budget."""
    def __init__(self):
        import array
        import socket
        import struct
        import tempfile
        self.fd=None
        try:
            # Already-authorized service deployments can grant device access.
            try:self.fd=os.open('/dev/cpu_dma_latency',os.O_RDWR|os.O_CLOEXEC)
            except PermissionError:
                with tempfile.TemporaryDirectory(prefix='cleanbot-cpu-latency-') as folder:
                    address=folder+'/request.sock'
                    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as listener:
                        listener.bind(address);listener.listen(1);listener.settimeout(3)
                        process=subprocess.Popen(['/usr/bin/sudo','-n','/usr/bin/python3','-I','-c',
                            _OPEN_LATENCY_REQUEST,address],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                        try:
                            channel,_=listener.accept()
                            with channel:
                                channel.settimeout(2)
                                message,ancillary,flags,_=channel.recvmsg(1,socket.CMSG_SPACE(4),socket.MSG_CMSG_CLOEXEC)
                            descriptors=array.array('i')
                            for level,kind,payload in ancillary:
                                if level==socket.SOL_SOCKET and kind==socket.SCM_RIGHTS:
                                    descriptors.frombytes(payload[:len(payload)//descriptors.itemsize*descriptors.itemsize])
                            if message!=b'Q' or flags&socket.MSG_CTRUNC or len(descriptors)!=1:
                                for fd in descriptors:os.close(fd)
                                raise RuntimeError('Invalid PM QoS descriptor transfer')
                            self.fd=descriptors[0]
                        finally:
                            stdout,stderr=process.communicate(timeout=5)
                        if process.returncode:raise RuntimeError(stderr.decode('utf-8','replace').strip())
            if os.write(self.fd,struct.pack('i',0))!=4:raise RuntimeError('Short PM QoS write')
            effective=struct.unpack('i',os.read(self.fd,4))[0]
            if effective!=0:raise RuntimeError('PM QoS latency is not zero: '+str(effective))
        except Exception as error:
            self.close()
            raise RobotError('CANFD未能建立临时CPU唤醒延迟请求；未发送：'+str(error)) from error

    def close(self):
        if self.fd is not None:os.close(self.fd);self.fd=None

    def __enter__(self):return self
    def __exit__(self,*unused):self.close()


def prepare(priority=10):
    if not sys.platform.startswith('linux'):raise RobotError('CANFD实时调度需要Linux')
    if 3 not in os.sched_getaffinity(0):raise RobotError('CANFD已验证的CPU3不可用；未发送')
    import resource
    old=resource.getrlimit(resource.RLIMIT_RTPRIO)
    method='existing_process_limit'
    if old[0]<priority:
        if old[1]>=priority or old[1]==resource.RLIM_INFINITY:
            resource.setrlimit(resource.RLIMIT_RTPRIO,(priority,old[1]));method='raise_soft_limit'
        else:
            # No password prompt, root Python, setuid binary or global system
            # setting. prlimit changes only this process's numeric rtprio cap.
            result=subprocess.run(['/usr/bin/sudo','-n','/usr/bin/prlimit',
                '--pid',str(os.getpid()),f'--rtprio={priority}:{priority}'],
                capture_output=True,text=True,timeout=3)
            if result.returncode:
                raise RobotError('CANFD未取得实时调度权限；尚未运动。'+result.stderr.strip()+
                    f'；可由管理员为本进程设置rtprio={priority}，不要以root运行整个GUI')
            method='sudo_prlimit_current_process_only'
    current=resource.getrlimit(resource.RLIMIT_RTPRIO)
    if current[0]<priority:raise RobotError('CANFD实时优先级上限仍不足，未运动')
    policy=os.sched_getscheduler(0);param=os.sched_getparam(0)
    try:os.sched_setscheduler(0,os.SCHED_FIFO,os.sched_param(priority))
    except OSError as error:raise RobotError('CANFD实时调度验证失败，未运动：'+str(error)) from error
    finally:
        if os.sched_getscheduler(0)!=policy or os.sched_getparam(0)!=param:
            os.sched_setscheduler(0,policy,param)
    with CpuLatencyRequest():pass # Fail early, before expensive curve checking.
    return dict(method=method,previous_rtprio_limit=list(old),rtprio_limit=list(current),
        sender_priority=priority,process_pid=os.getpid(),gui_runs_as_root=os.geteuid()==0,
        cpu_idle_latency_request_us=0,cpu_idle_latency_probe_passed=True,verified_sender_cpu=3)
