// Native UDP heartbeat/endpoint monitoring. No Python GIL dependency.
#include <arpa/inet.h>
#include <sys/socket.h>
#include <poll.h>
#include <unistd.h>
#include <thread>
#include <mutex>
#include <vector>
#include <string>
#include <cstring>
#include <cstdlib>
#include <climits>
#include "force_stream_guard.hpp"
#include "force_restriction_guard.hpp"

namespace cb_udp {
struct Token {std::string text;char type;int end;};
class Json {
    const char *s;size_t pos=0,n;int depth=0;
    void space(){while(pos<n && (s[pos]==' ' || s[pos]=='\r' || s[pos]=='\n' || s[pos]=='\t'))++pos;}
    bool value(){
        space();if(pos>=n || ++depth>20 || tokens.size()>4096)return false;
        size_t index=tokens.size();char ch=s[pos++];tokens.push_back({"",ch,0});
        if(ch=='{' || ch=='[') {
            space();char close=ch=='{'?'}':']';
            if(pos<n && s[pos]==close)++pos;
            else for(;;) {
                if(ch=='{') {space();if(pos>=n || s[pos]!='"' || !value())return false;
                    space();if(pos>=n || s[pos++]!=':')return false;}
                if(!value())return false;
                space();if(pos>=n)return false;
                char next=s[pos++];if(next==close)break;if(next!=',')return false;
            }
        } else if(ch=='"') {
            size_t start=pos;while(pos<n && s[pos]!='"') {if(s[pos]=='\\' || uint8_t(s[pos])<32)return false;++pos;}
            if(pos>=n)return false;
            tokens[index].text=std::string(s+start,pos-start);++pos;
        } else {
            size_t start=pos-1;while(pos<n && s[pos]!=',' && s[pos]!=']' && s[pos]!='}' && s[pos]!=' ' && s[pos]!='\r' && s[pos]!='\n')++pos;
            tokens[index].text=std::string(s+start,pos-start);
        }
        tokens[index].end=int(tokens.size());--depth;return true;
    }
public:
    std::vector<Token> tokens;
    Json(const char *data,size_t size):s(data),n(size){}
    bool parse(){if(!value())return false;space();return pos==n && tokens[0].type=='{';}
    int field(int object,const char *key)const{
        if(object<0 || tokens[object].type!='{')return -1;
        for(int i=object+1;i<tokens[object].end;){int v=i+1;
            if(v>=tokens[object].end || tokens[i].type!='"')return -1;
            if(tokens[i].text==key)return v;
            i=tokens[v].end;
        }return -1;
    }
    bool integer(int i,int64_t &value)const{
        if(i<0 || tokens[i].type=='"' || tokens[i].type=='[' || tokens[i].type=='{')return false;
        auto &t=tokens[i].text;if(t.empty())return false;
        size_t p=t[0]=='-'?1:0;if(p==t.size())return false;
        for(size_t k=p;k<t.size();++k)if(t[k]<'0'||t[k]>'9')return false;
        errno=0;char *end=nullptr;long long number=strtoll(t.c_str(),&end,10);
        if(errno || !end || *end)return false;
        value=number;return true;
    }
    bool array(int i,int count,int64_t *out)const{
        if(i<0 || tokens[i].type!='[' || tokens[i].end!=i+count+1)return false;
        for(int k=0;k<count;++k)if(!integer(i+1+k,out[k]))return false;
        return true;
    }
    bool zero_errors(int i)const{
        if(i<0)return false;
        if(tokens[i].type!='[') {int64_t x;return integer(i,x) && x==0;}
        if(tokens[i].end<=i+1)return false;
        for(int k=i+1;k<tokens[i].end;++k){int64_t x;if(!integer(k,x)||x)return false;}
        return true;
    }
    std::string string(int i)const{return i>=0 && tokens[i].type=='"'?tokens[i].text:"";}
};
inline void readback_rotation(double rx,double ry,double rz,double *r) {
    const double sx=std::sin(rx),cx=std::cos(rx),sy=std::sin(ry),cy=std::cos(ry),sz=std::sin(rz),cz=std::cos(rz);
    const double values[]={cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx,
        sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx,-sy,cy*sx,cy*cx};
    memcpy(r,values,sizeof(values));
}

inline void normalize_readback_pose(double *pose,const double *transform) {
    double observed[9], rotation[9]{};
    readback_rotation(pose[3],pose[4],pose[5],observed);
    for(int row=0;row<3;++row) {
        for(int axis=0;axis<3;++axis) {
            const double coefficient=observed[3*row+axis];
            pose[row]+=coefficient*transform[4*axis+3];
            for(int col=0;col<3;++col)rotation[3*row+col]+=coefficient*transform[4*axis+col];
        }
    }
    const double pitch_cos=std::hypot(rotation[0],rotation[3]);
    pose[4]=std::atan2(-rotation[6],pitch_cos);
    if(pitch_cos>1e-10) {
        pose[3]=std::atan2(rotation[7],rotation[8]);
        pose[5]=std::atan2(rotation[3],rotation[0]);
    } else {
        pose[3]=std::atan2(-rotation[5],rotation[4]);
        pose[5]=0;
    }
}

struct Feedback {
    struct RejectedForceFrame {
        double values[26]{};
        int64_t stamp=0,status=0,commands=0;
        int error=0;
        bool gate_released=false;
    };

    int socket=-1;uint32_t ip=0;const float *samples;int64_t count;double tolerance;
    std::atomic<bool> end{false},settled{false};
    std::atomic<int64_t> receipt{0};std::atomic<int> error{0};
    std::atomic<int64_t> *sent,*origin;
    std::thread thread;std::mutex mutex;double values[20]{};
    int64_t sequence=0,stamp=0,status=0;int stable=0;bool seen_active=false;
    int64_t bad_tracking_since=0;
    bool force_mode=false;const float *reference_poses=nullptr;
    std::atomic<bool> limit_tool_z_offset{false};
    double max_force=0,max_torque=0,max_offset=0,max_tilt=0,wrench[6]{};
    double force_axis_limits[3]{};
    bool check_force_axes=false;
    std::atomic<double> *force_z_limit=nullptr;std::atomic<int> *force_z_sign=nullptr;
    const double *readback_transform=nullptr;
    const EncoderPose *encoder=nullptr;
    const ContactPolicy *contact_policy=nullptr;
    const restrictions::Guard *restriction_guard=nullptr;
    std::atomic<bool> *contact_released=nullptr;
    std::atomic<int64_t> *visual_contact=nullptr;
    ContactStatus contact;
    int64_t force_meta[9]{};
    RejectedForceFrame rejected_force;
    Feedback(int fd,const char *address,const float *q,int64_t total,double tol,
             std::atomic<int64_t>*commands,std::atomic<int64_t>*start,const float *poses=nullptr,
             double force=0,double torque=0,double offset=0,double tilt=0,
             std::atomic<double>*z_limit=nullptr,std::atomic<int>*z_sign=nullptr,const double *transform=nullptr,
             const EncoderPose *encoder_model=nullptr,const ContactPolicy *policy=nullptr,
             std::atomic<bool> *released=nullptr,const double *axis_limits=nullptr,
             const restrictions::Guard *restrictions=nullptr,std::atomic<int64_t>*visual_stamp=nullptr):
        samples(q),count(total),tolerance(tol),sent(commands),origin(start),
        force_mode(poses!=nullptr),reference_poses(poses),max_force(force),max_torque(torque),max_offset(offset),max_tilt(tilt),
        check_force_axes(axis_limits!=nullptr),
        force_z_limit(z_limit),force_z_sign(z_sign),readback_transform(transform),
        encoder(encoder_model),contact_policy(policy),restriction_guard(restrictions),contact_released(released),
        visual_contact(visual_stamp){
        if(check_force_axes)std::copy_n(axis_limits,3,force_axis_limits);
        in_addr parsed{};if(inet_pton(AF_INET,address,&parsed)!=1)return;
        ip=parsed.s_addr;socket=dup(fd);if(socket<0)return;
        thread=std::thread([this]{loop();});
    }
    ~Feedback(){end=true;if(thread.joinable())thread.join();if(socket>=0)close(socket);}
    void loop(){
        while(!end.load() && !error.load()) {
            pollfd wait{socket,POLLIN,0};int rc=poll(&wait,1,20);
            if(rc<=0)continue;
            char data[32768],ancillary[128];sockaddr_in source{};
            iovec vec{data,sizeof(data)};msghdr message{};
            message.msg_name=&source;message.msg_namelen=sizeof(source);message.msg_iov=&vec;
            message.msg_iovlen=1;message.msg_control=ancillary;message.msg_controllen=sizeof(ancillary);
            ssize_t size=recvmsg(socket,&message,MSG_DONTWAIT);
            if(size<=0 || source.sin_addr.s_addr!=ip || (message.msg_flags&(MSG_TRUNC|MSG_CTRUNC)))continue;
            int64_t real_stamp=0;
            for(cmsghdr *c=CMSG_FIRSTHDR(&message);c;c=CMSG_NXTHDR(&message,c))
                if(c->cmsg_level==SOL_SOCKET && c->cmsg_type==SO_TIMESTAMPNS && c->cmsg_len>=CMSG_LEN(sizeof(timespec))) {
                    timespec t{};memcpy(&t,CMSG_DATA(c),sizeof(t));real_stamp=int64_t(t.tv_sec)*1000000000+t.tv_nsec;
                }
            timespec realtime{};clock_gettime(CLOCK_REALTIME,&realtime);
            int64_t age=int64_t(realtime.tv_sec)*1000000000+realtime.tv_nsec-real_stamp;
            if(!real_stamp || age< -10000000 || age>100000000)continue;
            int64_t received=now_ns()-std::max(int64_t(0),age);
            try {packet(data,size,received);}catch(...) {error=7;}
        }
    }
    void packet(const char *data,size_t size,int64_t received) {
        Json j(data,size);if(!j.parse())return;
        if(j.string(j.field(0,"state"))!="realtime_arm_joint_state")return;
        int joint=j.field(0,"joint_status");int64_t q[7],speed[7],en[7],errors[7];
        if(!j.array(j.field(joint,"joint_position"),7,q) || !j.array(j.field(joint,"joint_speed"),7,speed) ||
           !j.array(j.field(joint,"joint_en_flag"),7,en) || !j.array(j.field(joint,"joint_err_code"),7,errors))return;
        int system=j.field(0,"err");if(system<0)return;
        if(!j.zero_errors(system)){error=1;return;}
        for(int k=0;k<7;++k){if(errors[k]){error=2;return;}if(en[k]!=1){error=3;return;}}
        std::string state=j.string(j.field(0,"arm_current_status"));if(state.empty())return;
        int kind=state=="idle"?0:state=="move_through_joint" && !force_mode?1:
            state=="move_through_force_pose" && force_mode?4:state=="stop"?2:state=="slow_stop"?3:5;
        if(kind==5){error=4;return;}
        int64_t start=origin->load(),n=sent->load();
        if(start && (kind==1 || kind==4))seen_active=true;
        if(start && (kind==2 || kind==3) && (seen_active || now_ns()-start>100000000)){error=5;return;}
        double target_error=0,tracking_error=0,max_speed=0;
        double v[20]{};
        for(int k=0;k<7;++k){v[k]=q[k]/1000.;v[7+k]=speed[k]/100.;
            target_error=std::max(target_error,std::abs(v[k]-samples[(count-1)*7+k]));
            max_speed=std::max(max_speed,std::abs(v[7+k]));
            if(n)tracking_error=std::max(tracking_error,std::abs(v[k]-samples[std::min(n-1,count-1)*7+k]));
        }
        if(!force_mode && start && tracking_error>5) {if(!bad_tracking_since)bad_tracking_since=received;
            if(received-bad_tracking_since>250000000){error=6;return;}}
        else bad_tracking_since=0;
        int waypoint=j.field(0,"waypoint");int64_t xyz[3],rpy[3];
        bool has_pose=j.array(j.field(waypoint,"position"),3,xyz) && j.array(j.field(waypoint,"euler"),3,rpy);
        if(has_pose)
            for(int k=0;k<3;++k){v[14+k]=xyz[k]/1e6;v[17+k]=rpy[k]/1000.;}
        double measured[6]{};
        const bool pose_check_active=start && n && received>=start;
        const bool force_check_active=pose_check_active && (kind==4 || contact.verified);
        if(force_mode){
            int sensor=j.field(0,"six_force_sensor");int64_t raw[6],coordinate=-1;
            // Official JSON UDP units are 0.001 N and 0.001 Nm. Coordinate2
            // explicitly means the CURRENT TOOL frame; never use raw force.
            if(!has_pose || !j.integer(j.field(sensor,"coordinate"),coordinate) || coordinate!=2 ||
               !j.array(j.field(sensor,"zero_force"),6,raw))return;
            if(readback_transform)normalize_readback_pose(v+14,readback_transform);
            for(int k=0;k<6;++k)measured[k]=raw[k]/1000.;
            auto reject=[&](int code) {
                std::lock_guard<std::mutex> lock(mutex);
                std::copy_n(v,20,rejected_force.values);
                std::copy_n(measured,6,rejected_force.values+20);
                rejected_force.stamp=received;
                rejected_force.status=kind;
                rejected_force.commands=n;
                rejected_force.error=code;
                rejected_force.gate_released=contact_released && contact_released->load();
                error.store(code);
            };
            const bool force_exceeded=check_force_axes
                ? std::abs(measured[0])>force_axis_limits[0] || std::abs(measured[1])>force_axis_limits[1]
                    || std::abs(measured[2])>force_axis_limits[2]
                : std::hypot(measured[0],measured[1],measured[2])>max_force;
            if(force_exceeded || std::hypot(measured[3],measured[4],measured[5])>max_torque){reject(8);return;}
            // Feedback error11 is distinct from scheduler return11 (contact
            // timeout). Lower contact bounds belong to the host contact gate.
            const double z_max=force_z_limit?force_z_limit->load():0;
            if(z_max>0 && measured[2]*force_z_sign->load()>z_max){reject(11);return;}
            double actual_rotation[9];
            readback_rotation(v[17],v[18],v[19],actual_rotation);
            if(encoder && !encoder->matches(v,v+14,actual_rotation)){reject(pose_model_mismatch);return;}
            if(restriction_guard && !restriction_guard->clear(v)){reject(restriction_collision);return;}
            if(pose_check_active){
                const float *expected=reference_poses+std::min(n-1,count-1)*6;
                double expected_rotation[9];
                readback_rotation(expected[3],expected[4],expected[5],expected_rotation);
                double distance_squared=0.,normal_distance=0.;
                for(int k=0;k<3;++k) {
                    const double delta=v[14+k]-expected[k];
                    distance_squared+=delta*delta;
                    normal_distance+=delta*expected_rotation[3*k+2];
                }
                const double offset=limit_tool_z_offset.load()?std::abs(normal_distance):std::sqrt(distance_squared);
                if(offset>max_offset){reject(9);return;}
                if(rotation_angle(actual_rotation,expected_rotation)>max_tilt){reject(10);return;}
            }
            if(contact_policy && force_check_active){
                const int contact_error=contact.update(*contact_policy,measured[2],received,start,
                    n>=count,max_speed<=.5,reference_poses+6*(count-1),v+14);
                if(contact_error){reject(contact_error);return;}
            }
        }
        stable=(n>=count && (kind==0 || kind==1 || kind==4) &&
            (force_mode || target_error<=tolerance) && max_speed<=.5)?stable+1:0;
        settled.store(stable>=3 && (!contact_policy || (force_check_active && contact.endpoint_since &&
            received-contact.endpoint_since>=100000000)));
        {std::lock_guard<std::mutex> lock(mutex);memcpy(values,v,sizeof(v));
            if(force_mode){
                memcpy(wrench,measured,sizeof(wrench));
                const int64_t details[]={n,force_check_active?start:0,
                    contact.verified,contact.ever,contact.stable_since,contact.target_since,
                    contact.lost_since,contact.outside_target_since,contact.endpoint_since};
                std::copy_n(details,9,force_meta);
            }
            stamp=received;status=kind;++sequence;}
        // verified stays latched through brief contact losses. Never use
        // that latch alone as permission to advance an optical correction.
        if(visual_contact)visual_contact->store(kind==4 && force_check_active && contact_policy &&
            contact.verified && contact.stable_since &&
            received-contact.stable_since>=contact_policy->settle_ns ? received : 0);
        receipt.store(received);
        if(contact_policy && contact.verified)contact_released->store(true);
    }
};
}
