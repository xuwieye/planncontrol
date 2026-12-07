"""90s native loopback UDP/C mock sender under GUI-like GIL stalls; no robot."""
import ctypes as C
import json,sys,socket,time,threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'d405_handeye'))
from cleanbot_hardware.canfd_native import NativeRunner
duration=90 if len(sys.argv)<2 else float(sys.argv[1])
hz=200 if len(sys.argv)<3 else int(sys.argv[2]);period=1/hz
r=NativeRunner();setup=r.prepare_realtime()
r.configure_frequency(hz)
stub=C.CDLL(str(ROOT/'tests/libcanfd_test_stub.so'));stub.test_reset(0,0)
stub.test_expected_follow(int(hz==200))
stub.test_delay(4000)
r.function=C.cast(stub.test_send,C.c_void_p);r.handle=C.c_void_p(1)
sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sock.setsockopt(socket.SOL_SOCKET,35,1);sock.bind(('127.0.0.1',0))
samples=np.zeros((round(duration/period)+1,7),np.float32)
r.attach_feedback(SimpleNamespace(socket=sock,client=SimpleNamespace(config=SimpleNamespace(ip='127.0.0.1'))),samples,.1)
end=threading.Event();frozen=[0]
def freeze_gui():
    while not end.wait(2):
        C.PyDLL(None).usleep(200000);frozen[0]+=1
        if frozen[0]%10==0:print('STRESS_PROGRESS',frozen[0],r.stats()['sent_samples'],flush=True)
thread=threading.Thread(target=freeze_gui);thread.start();stub.test_udp_start(sock.getsockname()[1]);time.sleep(.05)
try:
    start=time.monotonic();code=r.run(samples,1);elapsed=time.monotonic()-start
    result=dict(physical_motion_commands_sent=0,sender='C test_send only; loopback UDP only',
        reference_duration_s=duration,elapsed_s=elapsed,return_code=code,stats=r.stats(),
        artificial_sdk_delay_us=4000,python_GIL_stalls_200ms=frozen[0],realtime_setup=setup)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    (ROOT/'last_stress_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    assert code==0 and result['stats']['sent_samples']==len(samples)
finally:
    end.set();thread.join();stub.test_udp_stop();r.close();sock.close()
