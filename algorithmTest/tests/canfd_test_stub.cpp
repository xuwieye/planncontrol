// Mock SDK symbol for testing native timing only. No robot SDK is linked.
#include <atomic>
#include <thread>
#include <chrono>
#include <string>
#include <cstring>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
struct CanfdMode {float (*joint)[7];float expand;bool follow;int trajectory_mode;int radio;};
struct ForceMode {int flag;float pose[10];float joint[7];int sensor;int mode;bool follow;
    int control_mode[6];float desired_force[6];float limit_vel[6];int trajectory_mode;int radio;};
static std::atomic<int> calls{0},fail_at{0},sleep_at{0};
static std::atomic<int> delay_us{0},udp_mode{0};
static std::atomic<int> force_max_joint_mdeg{0};
static std::atomic<float> expected_force_z{5.f};
static std::atomic<int> expected_force_motion_axis_mode{2};
static std::atomic<bool> expected_follow{true};
static std::atomic<bool> udp_end{false};static std::thread udp_thread;
extern "C" {
void test_reset(int fail,int stall) {calls=0;fail_at=fail;sleep_at=stall;delay_us=0;udp_mode=0;expected_follow=true;force_max_joint_mdeg=0;expected_force_z=5.f;expected_force_motion_axis_mode=2;}
void test_expected_force_motion_axis_mode(int mode){expected_force_motion_axis_mode=mode;}
void test_expected_force_z(float force){expected_force_z=force;}
void test_expected_follow(int follow){expected_follow=follow!=0;}
void test_delay(int microseconds){delay_us=microseconds;}
void test_udp_mode(int mode){udp_mode=mode;}
void test_udp_start(int port) {
    udp_end=false;udp_thread=std::thread([port]{
        int fd=socket(AF_INET,SOCK_DGRAM,0);sockaddr_in dest{};dest.sin_family=AF_INET;
        dest.sin_addr.s_addr=htonl(INADDR_LOOPBACK);dest.sin_port=htons(port);
        const char valid[]="{\"state\":\"realtime_arm_joint_state\",\"err\":[0],\"arm_current_status\":\"move_through_joint\",\"joint_status\":{\"joint_position\":[0,0,0,0,0,0,0],\"joint_speed\":[0,0,0,0,0,0,0],\"joint_en_flag\":[1,1,1,1,1,1,1],\"joint_err_code\":[0,0,0,0,0,0,0]}}";
        const char alarm[]="{\"state\":\"realtime_arm_joint_state\",\"err\":[100],\"arm_current_status\":\"move_through_joint\",\"joint_status\":{\"joint_position\":[0,0,0,0,0,0,0],\"joint_speed\":[0,0,0,0,0,0,0],\"joint_en_flag\":[1,1,1,1,1,1,1],\"joint_err_code\":[0,0,0,0,0,0,0]}}";
        auto due=std::chrono::steady_clock::now();
        while(!udp_end.load()){
            int mode=udp_mode.load();std::string row=mode==1?alarm:valid;
            auto change=[&](const char *from,const char *to){row.replace(row.find(from),strlen(from),to);};
            if(mode==3)change("joint_err_code\":[0,0,0,0,0,0,0]","joint_err_code\":[17,0,0,0,0,0,0]");
            if(mode==4)change("joint_en_flag\":[1,1,1,1,1,1,1]","joint_en_flag\":[0,1,1,1,1,1,1]");
            if(mode==5)change("move_through_joint","pause");
            if(mode==6)change("joint_speed","missing_speed");
            if(mode==7)row="{truncated_packet";
            if(mode==8)change("joint_position\":[0,0,0,0,0,0,0]","joint_position\":[10000,0,0,0,0,0,0]");
            if(mode==9)change("move_through_joint","stop");
            if(mode>=10){
                change("move_through_joint","move_through_force_pose");
                // Compensated q differs by10deg: force mode must not compare
                // q_actual==q_reference as its tracking/endpoint criterion.
                change("joint_position\":[0,0,0,0,0,0,0]","joint_position\":[10000,0,0,0,0,0,0]");
                row.pop_back();row+=",\"waypoint\":{\"position\":[0,0,0],\"euler\":[0,0,0]},\"six_force_sensor\":{\"coordinate\":2,\"zero_force\":[0,0,5000,0,0,0]}}";
                if(mode==11)change("5000","25000");
                if(mode==12)change("coordinate\":2","coordinate\":1");
                if(mode==13)change("position\":[0,0,0]","position\":[50000,0,0]");
                if(mode==14)change("euler\":[0,0,0]","euler\":[0,0,1000]");
                if(mode==15)change("zero_force","missing_force");
                if(mode==16)change("move_through_force_pose","move_through_joint");
                if(mode==17)change("5000,0,0,0","5000,3000,0,0");
                if(mode==18)change("5000","10000");
                if(mode==19)change("5000","10001");
                if(mode==20)change("5000","-10000");
                if(mode==21)change("5000","-10001");
                if(mode==22)change("zero_force\":[0,0,5000","zero_force\":[11000,0,5000");
                if(mode==23)change("zero_force\":[0,0,5000","zero_force\":[12000,0,10000");
                if(mode==24)change("5000","11000");
                if(mode==25)change("5000","-11000");
                if(mode==26)change("5000","2000");
                if(mode==27)change("zero_force\":[0,0,5000","zero_force\":[0,-8501,5000");
                if(mode==28)change("zero_force\":[0,0,5000","zero_force\":[15000,-15000,5000");
                if(mode==29)change("5000,0,0,0","5000,1500,-1500,0");
                if(mode==30)change("zero_force\":[0,0,5000","zero_force\":[7501,0,5000");
                if(mode==31)change("5000","-11501");
                if(mode==32){
                    change("joint_position\":[10000,0,0,0,0,0,0]","joint_position\":[30000,0,0,0,0,0,0]");
                    change("euler\":[0,0,0]","euler\":[0,0,349]");
                }
            }
            if(mode!=2)sendto(fd,row.data(),row.size(),0,reinterpret_cast<sockaddr*>(&dest),sizeof(dest));
            due+=std::chrono::milliseconds(5);std::this_thread::sleep_until(due);
        }close(fd);
    });
}
void test_udp_stop(){udp_end=true;if(udp_thread.joinable())udp_thread.join();}
int test_calls(){return calls.load();}
int test_force_max_joint_mdeg(){return force_max_joint_mdeg.load();}
int test_send(void *,CanfdMode mode) {
    int n=++calls;
    if(mode.follow!=expected_follow.load() || mode.trajectory_mode || mode.radio || mode.expand || !mode.joint)return 9;
    if(n==sleep_at)std::this_thread::sleep_for(std::chrono::milliseconds(16));
    if(delay_us>0)std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
    return n==fail_at?-1:0;
}
int test_force_send(void *,ForceMode mode){
    int n=++calls;
    int joint=int(mode.joint[0]*1000);if(joint>force_max_joint_mdeg.load())force_max_joint_mdeg=joint;
    if(mode.flag || mode.sensor!=1 || mode.mode!=1 || mode.follow!=expected_follow.load() || mode.trajectory_mode || mode.radio)return 9;
    if(mode.control_mode[0]!=expected_force_motion_axis_mode || mode.control_mode[2]!=4 ||
       mode.control_mode[5]!=expected_force_motion_axis_mode ||
       mode.desired_force[2]!=expected_force_z.load() || mode.limit_vel[2]!=.005f)return 11;
    if(n==sleep_at)std::this_thread::sleep_for(std::chrono::milliseconds(16));
    if(delay_us>0)std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
    return n==fail_at?-1:0;
}
}
