"""Deterministic native visual-servo checks. No SDK, real-time privilege or device."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'd405_handeye' / 'cleanbot_hardware' / 'native'
DRIVER = r'''
#include "visual_servo.hpp"
#include <cassert>
#include <cstdio>

using namespace cb_visual;
struct Trial {
    Servo s;
    int64_t i=0, t=1000000000, step;
    std::vector<float> samples;
    float frame[7]{};
    Trial(int hz=200, int n=1200, int prefix=0):step(1000000000/hz),samples((n+prefix)*7,0.f){
        std::vector<double> maps(n*21,0.);
        for(int j=0;j<n;++j)maps[j*21]=80.;
        double bounds[14], v[7], a[7], j[7];
        for(int k=0;k<7;++k){
            bounds[2*k]=-170.;bounds[2*k+1]=170.;
            v[k]=50.;a[k]=500.;j[k]=6000.;
        }
        assert(s.configure(maps.data(),n,prefix,bounds,v,a,j));
    }
    void optical(double x=.001){
        const double off[3]{x,0.,0.};
        assert(s.update(t,off,t)==0);
    }
    int send(bool contact=true,bool released=true){
        const int code=s.prepare(samples.data(),i,released,t,contact?t-1000000:0,step*1.e-9,frame);
        if(!code){
            s.commit(i);
            if(released && (i<s.prefix || s.started))++i;
        }
        t+=step;
        return code;
    }
};

int main(){
    for(const int hz:{50,200}){
        Trial f(hz,6*hz,5);
        for(int i=0;i<10;++i){f.optical();assert(!f.send(false,false));assert(f.frame[0]==0.f);}
        for(int i=0;i<5;++i){f.optical();assert(!f.send());assert(f.frame[0]==0.f);}
        // No pre-contact or prefix measurement may unlock body motion.
        assert(!f.send() && f.i==5 && !f.s.started);
        double last=0.,peak=0.;
        for(int i=0;i<6*hz;++i){
            if(i%(hz/10)==0)f.optical(i<3*hz?.001:-.001);
            assert(!f.send());
            int64_t index;
            double out[10];
            assert(f.s.applied.get(index,out) && index==i+5 && out[3]==f.frame[0]);
            assert(std::abs(out[0])<=.001+1.e-12 && std::abs(out[0]-last)<=.0008/hz+1.e-12);
            assert(std::abs(out[0]*80.-out[3])<1.e-7);
            assert(f.samples[7*index]==0.f);
            last=out[0];peak=std::max(peak,last);
        }
        assert(peak>.0009 && last==0. && f.frame[0]==0.f);
    }
    {
        Trial f;
        for(int i=0;i<80;++i){f.optical();assert(!f.send(false));}
        assert(!f.s.started && f.i==0 && f.send()==stale);
    }
    {
        Trial f;
        f.optical();
        for(int i=0;i<80;++i)assert(!f.send());
        assert(f.send()==stale);
    }
    {
        Trial f(50);
        for(int i=0;i<8;++i){f.optical();assert(!f.send());}
        const float held=f.frame[0];
        assert(held>0.);
        f.optical(-.001);
        assert(!f.send(false) && f.frame[0]==held);
        assert(!f.send() && f.frame[0]==held);
        f.optical();
        assert(!f.send() && f.frame[0]>held);
    }
    {
        Trial f(50);
        for(int i=0;i<85;++i){f.optical();assert(!f.send());}
        const float previous=f.frame[0];
        assert(!f.s.update(f.t,nullptr,f.t));
        assert(!f.send() && previous==f.frame[0]);
        f.optical(-.001);
        assert(!f.send(false) && previous==f.frame[0]);
        for(int i=0;i<17;++i){f.optical();assert(!f.send(false));}
        assert(f.send(false)==stale);
    }
    {
        Trial f;
        f.optical();
        const double off[3]{.0009,.0009,0.};
        assert(f.s.update(f.t,off,f.t)==bad_input && f.send()==bad_input);
        Trial future;
        assert(future.s.update(future.t+1,nullptr,future.t)==bad_input);
    }
    for(int limit=1;limit<5;++limit){
        Trial f;
        f.s.limits[0][limit]=1.e-13;
        f.optical();
        assert(f.send()==joint_limit);
        double out[10];int64_t index;
        assert(f.s.applied.get(index,out) && index==-1 && out[3]==0.);
    }
    {
        // Quantization alone must not trip a small scaled jerk budget.
        Trial f;
        f.s.limits[0][4]=100.;
        for(int k=0;k<20;++k)f.samples[k*7]=static_cast<float>(150.+k*.000003);
        for(int k=0;k<20;++k){f.optical(0.);assert(!f.send());}
        assert(!f.s.within_budget(0,f.samples.data(),19,.000015,.005));
    }
    std::puts("native visual correction checks passed");
}
'''


class VisualNativeTests(unittest.TestCase):
    def compiler(self):
        exe = os.environ.get('CXX', 'g++')
        return [exe, 'c++'] if Path(exe).stem == 'zig' else [exe]

    def test_timer(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / 'driver.cpp'
            src.write_text(DRIVER, encoding='utf-8')
            out = Path(td) / ('driver.exe' if os.name=='nt' else 'driver')
            subprocess.run(self.compiler()+['-std=c++17','-Wall','-Wextra','-Werror','-I',str(NATIVE),
                                            str(src),'-o',str(out)],check=True,cwd=td)
            subprocess.run([str(out)],check=True,cwd=td)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux native bridge')
    def test_optional_bridge(self):
        import ctypes as C
        from types import SimpleNamespace
        import time
        import numpy as np
        sys.path.insert(0,str(ROOT/'d405_handeye'))
        from cleanbot_hardware.canfd_native import ForceNativeRunner, RobotError
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'libvisualtest.so'
            subprocess.run(self.compiler()+['-std=c++17','-O2','-Wall','-Wextra','-Werror','-pthread',
                '-shared','-fPIC',str(NATIVE/'canfd_stream.cpp'),'-o',str(path)],check=True,cwd=td)
            runner=ForceNativeRunner(path)
            try:
                args=(np.zeros((20,7,3)),2,[[-170.,170.]]*7,[20.]*7,[100.]*7,[6000.]*7)
                runner._reference_poses=np.zeros((22,6))
                runner._force_frame=SimpleNamespace(control_mode=[3,3,4,3,3,3])
                with self.assertRaises(RobotError):runner.configure_visual_servo(*args)
                model=SimpleNamespace(steps=[(np.eye(4),np.array([0.,0.,1.]),i<7) for i in range(8)])
                limits=dict(contact_min_force_n=1.,contact_tolerance_n=.5,contact_settle_s=.1,
                            lost_contact_s=.5,force_error_timeout_s=.5)
                runner.configure_contact_guard(SimpleNamespace(target_force_n=5.,effective_measured_force_z_sign=1),
                                               limits,model,np.eye(4),False)
                runner._force_frame.control_mode=[3,3,8,0,0,0]
                with self.assertRaises(RobotError):runner.configure_visual_servo(*args)
                runner._force_frame.control_mode=[3,3,4,3,3,3]
                runner.configure_visual_servo(*args)
                runner.update_visual_servo(time.monotonic(),[.0002,0.,0.])
                runner.update_visual_servo(time.monotonic(),None)
                self.assertEqual(runner.visual_servo_stats(),dict(applied_base_m=[0.]*3,
                                 applied_joint_deg=[0.]*7,sample_index=-1))
                with self.assertRaises(RobotError):runner.update_visual_servo(time.monotonic(),[0.,0.,.002])
                self.assertEqual(runner.lib.cb_api_version(),4)
                self.assertEqual(runner.lib.cb_visual_update.argtypes[-1],C.POINTER(C.c_double))
            finally:
                runner.close()


if __name__ == '__main__':
    unittest.main()
