// Linux native timer. No Python callback, allocations, file I/O or SDK queries
// in this loop. The existing SDK connection is borrowed, never created here.
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <memory>
#include <sched.h>
#include <pthread.h>
#include <time.h>
#include <sys/mman.h>

struct CanfdMode {
    float (*joint)[7]; float expand; bool follow; int trajectory_mode; int radio;
};
using Send = int (*)(void *, CanfdMode);
// Official API2 by-value ABI. Every field/offset is checked against the local
// SDK's ctypes structure before the force symbol is bound.
struct ForceMode {
    int flag;float pose[10];float joint[7];int sensor;int mode;bool follow;
    int control_mode[6];float desired_force[6];float limit_vel[6];int trajectory_mode;int radio;
};
using ForceSend = int (*)(void *, ForceMode);
static int64_t now_ns() {
    timespec t{}; clock_gettime(CLOCK_MONOTONIC, &t);
    return int64_t(t.tv_sec)*1000000000LL+t.tv_nsec;
}
#include "canfd_feedback.hpp"
#include "visual_servo.hpp"
struct Context {
    std::atomic<bool> cancel{false}, settled{false};
    std::atomic<bool> force_contact_released{false}, force_endpoint_verified{false};
    std::atomic<int64_t> feedback{0}, sent{0}, holds{0}, max_late{0}, max_gap{0},
        min_gap{INT64_MAX}, max_send{0}, feedback_age{0}, max_feedback_age{0},
        failure_tick{-1}, failure_late{0}, failure_gap{0}, run_origin{0};
    std::atomic<int64_t> force_contact_timeout{5000000000LL};
    std::atomic<int64_t> force_monitor_watchdog{0};
    std::atomic<double> force_z_limit{0};std::atomic<int> force_z_sign{1};
    std::atomic<int> sdk_code{0}, rt_errno{-1}, sender_cpu{-1}, lock_errno{-1};
    cb_udp::Feedback *udp=nullptr;
    bool normalize_force_feedback=false;
    double force_readback_transform[12]{};
    cb_udp::ContactPolicy force_contact;
    cb_udp::EncoderPose force_encoder;
    std::unique_ptr<cb_udp::restrictions::Guard> force_restrictions;
    std::unique_ptr<cb_visual::Servo> visual;
    std::atomic<int64_t> visual_contact{0};
};
static void max_store(std::atomic<int64_t>& p,int64_t v) {p.store(std::max(p.load(),v));}
static constexpr int64_t slow_motion_period=100000000;
extern "C" {
int cb_api_version() {return 4;}
int cb_canfd_period_supported(int64_t period) {
    return period==5000000 || period==20000000 || period==slow_motion_period;
}
void *cb_create() { return new Context; }
void cb_destroy(void *p) {auto c=static_cast<Context *>(p);delete c->udp;delete c;}
void cb_cancel(void *p) { static_cast<Context *>(p)->cancel.store(true); }
void cb_force_release_contact(void *p){
    auto &c=*static_cast<Context *>(p);
    if(!c.force_contact.target)c.force_contact_released.store(true);
}
int cb_force_contact_released(void *p){return static_cast<Context *>(p)->force_contact_released.load()?1:0;}
// Optional ABI4 extension. Disabled unless explicitly configured before UDP.
int cb_visual_configure(void *p,const double *maps,int64_t rows,int64_t prefix,const double *bounds,
                        const double *velocity,const double *acceleration,const double *jerk){
    if(!p)return -1;
    auto &c=*static_cast<Context *>(p);
    if(c.udp || c.run_origin.load() || c.visual || !c.force_contact.target)return -2;
    try{
        auto servo=std::make_unique<cb_visual::Servo>();
        if(!servo->configure(maps,rows,prefix,bounds,velocity,acceleration,jerk))return -1;
        c.visual=std::move(servo);
    }catch(...){return -3;}
    return 0;
}
int cb_visual_update(void *p,int64_t stamp,const double *offset){
    auto c=static_cast<Context *>(p);
    if(!c || !c->visual)return -1;
    return c->visual->update(stamp,offset,now_ns());
}
int cb_visual_read(void *p,double *out,int64_t *index){
    auto c=static_cast<Context *>(p);
    if(!c || !c->visual || !out || !index)return -1;
    for(int attempt=0;attempt<64;++attempt)if(c->visual->applied.get(*index,out))return 0;
    return -2;
}
int cb_force_set_contact_timeout(void *p,int64_t timeout){
    if(timeout<=0)return -1;
    static_cast<Context *>(p)->force_contact_timeout.store(timeout);return 0;
}
int cb_force_set_monitor_watchdog(void *p,int64_t timeout){
    if(timeout<=0)return -1;
    static_cast<Context *>(p)->force_monitor_watchdog.store(timeout);return 0;
}
int cb_force_set_feedback_transform(void *p,const double *transform) {
    if(!p || !transform)return -1;
    auto &c=*static_cast<Context *>(p);
    if(c.udp || c.run_origin.load())return -2;
    for(int i=0;i<12;++i)if(!std::isfinite(transform[i]))return -1;
    std::copy_n(transform,12,c.force_readback_transform);
    c.normalize_force_feedback=true;
    return 0;
}
int cb_force_set_contact_policy(void *p, double target, double minimum, double tolerance, int sign,
                                int64_t settle_ns, int64_t lost_ns, int64_t force_error_ns, double endpoint_xy_m,
                                const double *encoder_coefficients) {
    auto &c=*static_cast<Context *>(p);
    if(c.udp || c.run_origin.load() || c.force_contact_released.load() || !encoder_coefficients)return -1;
    const double maximum=c.force_z_limit.load();
    if(!std::isfinite(target) || !std::isfinite(minimum) || !std::isfinite(tolerance) ||
       !std::isfinite(endpoint_xy_m) || target<=minimum || minimum<=0. || tolerance<=0. ||
       endpoint_xy_m<0. || (maximum && (target>=maximum || sign!=c.force_z_sign.load())) ||
       (sign!=1 && sign!=-1) || settle_ns<=0 || lost_ns<=0 || force_error_ns<=0)return -2;
    for(int i=0;i<cb_udp::EncoderPose::coefficient_count;++i)
        if(!std::isfinite(encoder_coefficients[i]))return -3;
    std::copy_n(encoder_coefficients,cb_udp::EncoderPose::coefficient_count,c.force_encoder.chain);
    c.force_contact={target,minimum,maximum,tolerance,endpoint_xy_m,sign,settle_ns,
        c.force_contact_timeout.load(),lost_ns,force_error_ns};
    return 0;
}
int cb_force_set_restrictions(void *p,const double *data,int64_t size,int spheres,int boxes,int cylinders,int camera) {
    using namespace cb_udp::restrictions;
    constexpr int fixed_size=1+7*15+12+9*17+2*3; // clearance, joints, flange, link boxes, brush capsules
    if(!p || !data || spheres<0 || boxes<0 || cylinders<0 || (camera!=0 && camera!=1) ||
        size!=fixed_size+4LL*spheres+15LL*boxes+14LL*cylinders+15LL*camera ||
        !std::all_of(data,data+size,[](double x){return std::isfinite(x);}))return -1;
    auto &c=*static_cast<Context *>(p);
    if(c.udp || c.run_origin.load() || c.force_restrictions)return -2;
    try {
        auto guard=std::make_unique<Guard>();
        guard->margin=*data++;
        if(guard->margin<0.)return -1;
        // Match the Python contact tolerance (1e-7 mm), with roundoff slack.
        guard->margin+=1e-10+1e-12;
        auto vec=[&]() {Vec result{data[0],data[1],data[2]};data+=3;return result;};
        auto pose=[&]() {return Pose{vec(),{vec(),vec(),vec()}};};
        auto box=[&]() {return Box{pose(),vec()};};
        for(auto &joint:guard->joints)joint={pose(),vec()};
        guard->flange=pose();
        for(auto &body:guard->bodies) {
            const double slot=*data++,exempt=*data++;
            if(slot<0 || slot>8 || slot!=std::floor(slot) || (exempt!=0 && exempt!=1))return -1;
            body={box(),static_cast<int>(slot),exempt!=0};
        }
        for(auto &capsule:guard->capsules) {
            capsule={data[0],data[1],data[2]};data+=3;
            if(capsule.z0>capsule.z1 || capsule.radius<=0.)return -1;
        }
        for(int i=0;i<spheres;++i)guard->spheres.push_back({vec(),*data++});
        for(int i=0;i<boxes;++i)guard->boxes.push_back(box());
        for(int i=0;i<cylinders;++i)guard->cylinders.push_back({pose(),*data++,*data++});
        guard->has_camera=camera!=0;
        if(camera)guard->camera=box();
        c.force_restrictions=std::move(guard);
    } catch(...) {return -3;}
    return 0;
}
int cb_force_restrictions_clear(void *p,const double *degrees) {
    if(!p || !degrees || !std::all_of(degrees,degrees+7,[](double x){return std::isfinite(x);}))return -1;
    const auto &guard=static_cast<Context *>(p)->force_restrictions;
    return guard?int(guard->clear(degrees)):-1;
}
// Optional ABI4 extension. Zero disables only this contact component check; tool
// force/torque, pose, status, alarm and watchdog guards remain independent.
int cb_force_set_z_limit(void *p,double maximum,int sign){
    if(!p || !std::isfinite(maximum) || maximum<0 || (sign!=1 && sign!=-1))return -1;
    auto &c=*static_cast<Context *>(p);
    if(c.run_origin.load())return -2; // Configuration is frozen before dispatch.
    c.force_z_limit.store(0);c.force_z_sign.store(sign);c.force_z_limit.store(maximum);return 0;
}
void cb_feedback(void *p, int64_t receipt, int settled) {
    auto &c=*static_cast<Context *>(p); c.feedback.store(receipt);
    c.settled.store(settled!=0);
}
size_t cb_mode_size() {return sizeof(CanfdMode);}
size_t cb_mode_offset(int i) {
    const size_t offsets[]={offsetof(CanfdMode,joint),offsetof(CanfdMode,expand),
        offsetof(CanfdMode,follow),offsetof(CanfdMode,trajectory_mode),offsetof(CanfdMode,radio)};
    return i>=0 && i<5?offsets[i]:size_t(-1);
}
size_t cb_force_mode_size(){return sizeof(ForceMode);}
size_t cb_force_mode_offset(int i){
    const size_t offsets[]={offsetof(ForceMode,flag),offsetof(ForceMode,pose),offsetof(ForceMode,joint),
        offsetof(ForceMode,sensor),offsetof(ForceMode,mode),offsetof(ForceMode,follow),offsetof(ForceMode,control_mode),
        offsetof(ForceMode,desired_force),offsetof(ForceMode,limit_vel),offsetof(ForceMode,trajectory_mode),offsetof(ForceMode,radio)};
    return i>=0 && i<11?offsets[i]:size_t(-1);
}
void cb_stats(void *p,int64_t *out) {
    auto &c=*static_cast<Context *>(p);
    const int64_t values[]={c.sent.load(),c.holds.load(),c.max_late.load(),
        c.max_gap.load(),c.min_gap.load(),c.max_send.load(),c.sdk_code.load(),c.rt_errno.load(),
        c.feedback_age.load(),c.max_feedback_age.load(),c.failure_tick.load(),
        c.failure_late.load(),c.failure_gap.load(),c.sender_cpu.load(),c.lock_errno.load(),
        c.udp?c.udp->error.load():0,
        c.force_endpoint_verified.load() || (c.udp && c.udp->settled.load() && !c.udp->force_mode)};
    for(int i=0;i<17;++i) out[i]=values[i];
}
int cb_udp_start(void *p,int fd,const char *ip,const float *samples,int64_t count,double tolerance) {
    auto &c=*static_cast<Context *>(p);
    if(c.visual || c.udp || fd<0 || !samples || count<2 || !(tolerance>0))return -1;
    try{c.udp=new cb_udp::Feedback(fd,ip,samples,count,tolerance,&c.sent,&c.run_origin);}
    catch(...){return -2;}
    if(c.udp->socket<0){delete c.udp;c.udp=nullptr;return -3;}return 0;
}
static int start_force_feedback(void *p,int fd,const char *ip,const float *samples,int64_t count,
                                const float *poses,double force,double torque,double offset,double tilt,
                                const double *axis_limits){
    if(!p)return -1;
    auto &c=*static_cast<Context *>(p);
    if(c.udp || fd<0 || !samples || !poses || count<2 || !(torque>0) || !(offset>0) || !(tilt>0) ||
       !std::isfinite(torque) || !std::isfinite(offset) || !std::isfinite(tilt))return -1;
    if(axis_limits){
        for(int i=0;i<3;++i)
            if(!(axis_limits[i]>0) || !std::isfinite(axis_limits[i]))return -1;
    }else if(!(force>0) || !std::isfinite(force))return -1;
    for(int64_t i=0;i<count*6;++i)if(!std::isfinite(poses[i]))return -1;
    const bool native_contact=c.force_contact.target>0.;
    if(c.visual && (!native_contact || c.visual->count!=count))return -1;
    if(c.force_restrictions && !native_contact)return -1;
    try{c.udp=new cb_udp::Feedback(fd,ip,samples,count,.1,&c.sent,&c.run_origin,poses,force,torque,offset,tilt,
        &c.force_z_limit,&c.force_z_sign,c.normalize_force_feedback?c.force_readback_transform:nullptr,
        native_contact?&c.force_encoder:nullptr,native_contact?&c.force_contact:nullptr,&c.force_contact_released,axis_limits,
        c.force_restrictions.get(),c.visual?&c.visual_contact:nullptr);}
    catch(...){return -2;}
    if(c.udp->socket<0){delete c.udp;c.udp=nullptr;return -3;}return 0;
}
int cb_udp_start_force(void *p,int fd,const char *ip,const float *samples,int64_t count,
                       const float *poses,double force,double torque,double offset,double tilt){
    return start_force_feedback(p,fd,ip,samples,count,poses,force,torque,offset,tilt,nullptr);
}
int cb_udp_start_force_axes(void *p,int fd,const char *ip,const float *samples,int64_t count,
                            const float *poses,const double *axis_limits,double torque,double offset,double tilt){
    if(!axis_limits)return -1;
    return start_force_feedback(p,fd,ip,samples,count,poses,0,torque,offset,tilt,axis_limits);
}
void cb_udp_stop(void *p) {auto &c=*static_cast<Context *>(p);if(c.udp){c.udp->end=true;if(c.udp->thread.joinable())c.udp->thread.join();}}
int cb_udp_read(void *p,double *out,int64_t *meta) {
    auto &c=*static_cast<Context *>(p);if(!c.udp)return 0;
    auto &f=*c.udp;if(f.error.load())return -f.error.load();
    std::lock_guard<std::mutex> lock(f.mutex);
    if(!f.sequence)return 0;
    for(int i=0;i<20;++i)out[i]=f.values[i];
    meta[0]=f.sequence;meta[1]=f.stamp;meta[2]=f.status;return 1;
}
static int read_force(void *p,double *out,int64_t *meta,bool details){
    auto &c=*static_cast<Context *>(p);if(!c.udp || !c.udp->force_mode)return 0;
    auto &f=*c.udp;if(f.error.load())return -f.error.load();
    std::lock_guard<std::mutex> lock(f.mutex);if(!f.sequence)return 0;
    for(int i=0;i<26;++i)out[i]=i<20?f.values[i]:f.wrench[i-20];
    meta[0]=f.sequence;meta[1]=f.stamp;meta[2]=f.status;
    if(details)std::copy_n(f.force_meta,9,meta+3);
    return 1;
}
int cb_udp_read_force(void *p,double *out,int64_t *meta){return read_force(p,out,meta,false);}
int cb_udp_read_force_frame(void *p,double *out,int64_t *meta){return read_force(p,out,meta,true);}
int cb_udp_read_rejected_force_frame(void *p,double *out,int64_t *meta){
    auto &c=*static_cast<Context *>(p);
    if(!c.udp || !c.udp->force_mode || !c.udp->error.load())return 0;
    auto &f=*c.udp;
    std::lock_guard<std::mutex> lock(f.mutex);
    const auto &frame=f.rejected_force;
    if(!frame.error)return 0;
    std::copy_n(frame.values,26,out);
    meta[0]=frame.error;
    meta[1]=frame.stamp;
    meta[2]=frame.status;
    meta[3]=frame.commands;
    meta[4]=frame.gate_released;
    return 1;
}
// Codes: 0=endpoint confirmed;1=cancel;2=late;3=gap;4=SDK error;
// 5=feedback watchdog;6=endpoint timeout;7=invalid input;11=contact timeout;
// 12=force monitor heartbeat watchdog (independent from native UDP liveness).
// 13=visual/contact timeout;14=corrected joint bound or dynamics;
// 15=corrected target in restricted geometry;16=invalid visual offset.
static int run_common(void *p,void *function,void *handle,const float *samples,int64_t count,
           int64_t period,int64_t late,int64_t min_gap,int64_t max_gap,
           int64_t watchdog,int64_t settle_timeout,const ForceMode *force) {
    auto &c=*static_cast<Context *>(p);
    constexpr int64_t guard_poll_period=5000000;
    const bool slow_motion=!force && period==slow_motion_period;
    if(!function || !handle || !samples || count<2 || !cb_canfd_period_supported(period) ||
       (force && period==slow_motion_period) ||
       late!=period/2 || min_gap!=period/2 || max_gap!=period*18/10 || watchdog<=0 || settle_timeout<=0) return 7;
    // Prefault and validate before motion. Not a hard realtime guarantee.
    for(int64_t i=0;i<count*7;++i) if(!std::isfinite(samples[i])) return 7;
    if(c.visual && (!force || !c.udp || !c.udp->contact_policy || c.udp->samples!=samples ||
                    c.visual->count!=count || c.visual->first_body || c.sent.load()))return 7;
    if(force){
        if(force->flag!=0 || force->sensor!=1 || force->mode!=1 || force->trajectory_mode!=0 || force->radio!=0)return 7;
        for(int i=0;i<6;++i){
            const int mode=force->control_mode[i];
            // Only the publicly documented modes are supported. SDK comments
            // also mention 5/6/7, which are not a firmware support guarantee.
            if(!(mode==0 || mode==1 || mode==2 || mode==3 || mode==4 || (mode==8 && i==2)) ||
               !std::isfinite(force->desired_force[i]) || !std::isfinite(force->limit_vel[i]) || force->limit_vel[i]<=0)return 7;
        }
        if(force->control_mode[2]!=8 &&
           (force->control_mode[3]==3 || force->control_mode[4]==3 || force->control_mode[5]==3) &&
           !(force->control_mode[3]==3 && force->control_mode[4]==3 && force->control_mode[5]==3))return 7;
        if(!c.udp || !c.udp->force_mode)return 7;
        const int tool_z_force_motion[]={3,3,4,3,3,3};
        c.udp->limit_tool_z_offset=std::equal(force->control_mode,force->control_mode+6,tool_z_force_motion);
        if(c.visual && !c.udp->limit_tool_z_offset.load())return 7;
    }
    int old_policy=0; sched_param old_param{};
    pthread_getschedparam(pthread_self(),&old_policy,&old_param);
    sched_param param{};param.sched_priority=10;
    int rt=pthread_setschedparam(pthread_self(),SCHED_FIFO,&param);c.rt_errno.store(rt);
    if(rt!=0)return 8; // Never silently run a live 200Hz stream as SCHED_OTHER.
    cpu_set_t old_affinity;CPU_ZERO(&old_affinity);
    bool have_affinity=pthread_getaffinity_np(pthread_self(),sizeof(old_affinity),&old_affinity)==0;
    // CPU7 on the deployed Orin has repeated multi-ms non-preemptible RCU
    // callbacks. CPU3 is the verified sending CPU. Never silently migrate to
    // an unverified CPU if the launch environment excludes it.
    cpu_set_t selected;CPU_ZERO(&selected);CPU_SET(3,&selected);
    if(!have_affinity || !CPU_ISSET(3,&old_affinity) ||
       pthread_setaffinity_np(pthread_self(),sizeof(selected),&selected)!=0) {
        pthread_setschedparam(pthread_self(),old_policy,&old_param);return 9;
    }
    c.sender_cpu=3;
    size_t sample_bytes=size_t(count)*7*sizeof(float);
    bool locked=mlock(samples,sample_bytes)==0;c.lock_errno.store(locked?0:errno);
    auto send=reinterpret_cast<Send>(function);
    int64_t origin=now_ns()+period, previous=0, tick=0,force_tick=0,endpoint_holds=0;
    c.run_origin.store(origin);
    int result=0;
    auto wait_until=[&](int64_t wake) {
        const timespec ts{time_t(wake/1000000000),long(wake%1000000000)};
        int code;
        do {code=clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&ts,nullptr);}
        while(code==EINTR && !c.cancel.load());
        return code;
    };
    auto feedback_age=[&](int64_t now) {
        return std::max(int64_t(0),now-(c.udp?c.udp->receipt.load():c.feedback.load()));
    };
    auto feedback_fault=[&](int64_t age) {
        if(c.udp && c.udp->error.load())return 10;
        return age>watchdog?5:0;
    };
    for(;;++tick) {
        if(c.cancel.load()) {result=1;break;}
        int64_t due=origin+tick*period;
        // Wake before the deadline, then spend at most 1ms in this native
        // thread checking the clock. A timer wakeup at the actual deadline
        // exposes the full OS wakeup jitter. Never send early or catch up.
        int64_t wake=due-1000000;
        int wait_result=0;
        if(slow_motion) {
            // Keep stop and feedback checks responsive between 100ms sends.
            // These wakeups never send, move a deadline, or fill a missed tick.
            for(int64_t poll=now_ns()+guard_poll_period;poll<wake;poll=now_ns()+guard_poll_period) {
                wait_result=wait_until(poll);
                if(wait_result || c.cancel.load())break;
                int64_t observed=now_ns(),age=feedback_age(observed);
                if(int fault=feedback_fault(age)) {
                    result=fault;c.failure_tick=tick;
                    c.failure_late=observed-due;c.failure_gap=previous?observed-previous:0;
                    c.feedback_age.store(age);max_store(c.max_feedback_age,age);
                    break;
                }
            }
            if(result)break;
        }
        if(!wait_result && !c.cancel.load())wait_result=wait_until(wake);
        if(!wait_result)while(now_ns()<due && !c.cancel.load()) {
#if defined(__aarch64__)
            asm volatile("yield");
#endif
        }
        if(c.cancel.load()) {result=1;break;}
        int64_t start=now_ns(), gap=previous?start-previous:0;
        int64_t age=feedback_age(start);
        c.feedback_age.store(age);max_store(c.max_feedback_age,age);
        // Include the failure sample, not only previously accepted sends.
        max_store(c.max_late,std::max(int64_t(0),start-due));
        if(previous) {max_store(c.max_gap,gap);c.min_gap.store(std::min(c.min_gap.load(),gap));}
        auto fail=[&](int code) {result=code;c.failure_tick=tick;
            c.failure_late=start-due;c.failure_gap=gap;};
        if(int fault=feedback_fault(age)) {fail(fault);break;}
        if(force && c.force_monitor_watchdog.load()>0 &&
           start-c.feedback.load()>c.force_monitor_watchdog.load()) {fail(12);break;}
        if(start-due>late || wait_result) {fail(2);break;}
        if(previous && (gap<min_gap || gap>max_gap)) {fail(3);break;}
        // UDP stays fresh even if the Python force monitor stalls. Never let
        // that stall leave an unbounded first-reference contact attempt.
        if(force && !c.force_contact_released.load() && start-origin>c.force_contact_timeout.load()) {fail(11);break;}
        int64_t sample_tick=force?force_tick:tick;
        bool endpoint=c.udp?c.udp->settled.load():c.settled.load();
        if(force && !c.udp->contact_policy)
            endpoint=endpoint && c.settled.load() && c.feedback.load()>0 && start-c.feedback.load()<=watchdog;
        if(sample_tick>=count && endpoint) {
            if(force)c.force_endpoint_verified=true;
            break;
        }
        if(sample_tick>=count && endpoint_holds*period>settle_timeout) {result=6;break;}
        CanfdMode mode{};
        mode.joint=reinterpret_cast<float (*)[7]>(const_cast<float *>(samples+std::min(sample_tick,count-1)*7));
        // Official high-follow requires <=10ms. 20ms and 100ms use low-follow.
        mode.follow=period==5000000;
        // Cancellation is latched; it is never reset by cb_run.
        if(c.cancel.load()) {result=1;break;}
        int code;
        if(force){
            ForceMode frame=*force;frame.follow=period==5000000;
            for(int i=0;i<7;++i)frame.joint[i]=samples[std::min(sample_tick,count-1)*7+i];
            if(c.visual && sample_tick<count){
                const int rc=c.visual->prepare(samples,sample_tick,c.force_contact_released.load(),start,
                    c.visual_contact.load(),period*1.e-9,frame.joint);
                if(rc){fail(rc);break;}
                if(c.force_restrictions){
                    double candidate[7];
                    std::copy_n(frame.joint,7,candidate);
                    if(!c.force_restrictions->clear(candidate)){fail(cb_visual::collision);break;}
                }
                // Preserve the deadline and cancellation checks even when
                // the configured camera/brush geometry was expensive.
                if(c.cancel.load()){result=1;break;}
                if(c.udp->error.load()){fail(10);break;}
                if(c.visual->invalid.load()){fail(cb_visual::bad_input);break;}
                start=now_ns();gap=previous?start-previous:0;
                max_store(c.max_late,start-due);
                if(previous)max_store(c.max_gap,gap);
                if(start-due>late){fail(2);break;}
                if(previous && gap>max_gap){fail(3);break;}
            }
            code=reinterpret_cast<ForceSend>(function)(handle,frame);
        }else code=send(handle,mode);
        c.sdk_code.store(code);
        max_store(c.max_send,now_ns()-start);
        if(code) {result=4;break;}
        if(force){
            if(c.visual && sample_tick<count)c.visual->commit(sample_tick);
            if(sample_tick<count)c.sent.store(sample_tick+1);
            else {c.holds.fetch_add(1);++endpoint_holds;}
            // Until a real force/Cartesian monitor releases contact, send only
            // the first reference; tangential progression cannot start early.
            if(c.force_contact_released.load() && (!c.visual || force_tick<c.visual->prefix ||
               c.visual->started))++force_tick;
        }else{
            if(tick<count)c.sent.fetch_add(1);
            else {c.holds.fetch_add(1);++endpoint_holds;}
        }
        previous=start;
    }
    if(locked)munlock(samples,sample_bytes);
    c.run_origin.store(0);
    if(have_affinity)pthread_setaffinity_np(pthread_self(),sizeof(old_affinity),&old_affinity);
    pthread_setschedparam(pthread_self(),old_policy,&old_param);
    return result;
}
int cb_run(void *p,void *function,void *handle,const float *samples,int64_t count,
           int64_t period,int64_t late,int64_t min_gap,int64_t max_gap,
           int64_t watchdog,int64_t settle_timeout){
    return run_common(p,function,handle,samples,count,period,late,min_gap,max_gap,watchdog,settle_timeout,nullptr);
}
int cb_run_force(void *p,void *function,void *handle,const float *samples,int64_t count,
           int64_t period,int64_t late,int64_t min_gap,int64_t max_gap,
           int64_t watchdog,int64_t settle_timeout,const ForceMode *force){
    if(!force)return 7;
    return run_common(p,function,handle,samples,count,period,late,min_gap,max_gap,watchdog,settle_timeout,force);
}
}
