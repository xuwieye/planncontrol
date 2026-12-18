#pragma once
// Single-writer snapshots carry vision -> timer and timer -> diagnostics.
// The RT thread never spins on an interrupted writer or calls into Python.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace cb_visual {
enum Error { stale = 13, joint_limit = 14, collision = 15, bad_input = 16 };
constexpr int64_t image_age_ns = 150000000, contact_age_ns = 20000000, timeout_ns = 400000000;
constexpr double max_shift_m = .001, max_speed_m_s = .0008, max_joint_deg = .5;
using Vector = std::array<double, 3>;
inline double length(const Vector &v) {return std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);}

template<size_t N> struct Snapshot {
    static_assert(std::atomic<double>::is_always_lock_free && std::atomic<int64_t>::is_always_lock_free,
                  "The visual timer requires lock-free 64-bit atomics");
    std::atomic<int64_t> serial{0}, tag{-1};
    std::array<std::atomic<double>,N> value;
    Snapshot() {for(auto &x:value)x.store(0.);}
    void put(int64_t id, const double *v) {
        ++serial;
        tag.store(id);
        for(size_t i=0;i<N;++i)value[i].store(v?v[i]:0.);
        ++serial;
    }
    bool get(int64_t &id, double *v) const {
        const auto s=serial.load();
        if(s&1)return false;
        id=tag.load();
        for(size_t i=0;i<N;++i)v[i]=value[i].load();
        return s==serial.load();
    }
};

struct Servo {
    Snapshot<3> target;
    Snapshot<10> applied;
    std::atomic<bool> invalid{false};
    int64_t prefix=0, count=0, newest_stamp=0, first_body=0, last_valid=0, contact_since=0;
    bool started=false;
    std::vector<double> maps;
    double limits[7][5]{}; // lower, upper, velocity, acceleration, jerk
    Vector ramp{}, smooth{}, filtered{};
    double previous_weight=1., increment[3][7]{}, pending[10]{};

    bool configure(const double *coeff, int64_t rows, int64_t entry, const double *bounds,
                   const double *velocity, const double *acceleration, const double *jerk) {
        if(!coeff || !bounds || !velocity || !acceleration || !jerk || rows<2 ||
           entry<0 || rows>INT64_MAX/21 || entry>INT64_MAX/7-rows)return false;
        for(int k=0;k<7;++k){
            auto &m=limits[k];
            m[0]=bounds[2*k];m[1]=bounds[2*k+1];m[2]=velocity[k];m[3]=acceleration[k];m[4]=jerk[k];
            for(double v:m)if(!std::isfinite(v))return false;
            if(m[0]>=m[1] || m[2]<=0 || m[3]<=0 || m[4]<=0)return false;
        }
        for(int64_t i=0;i<rows*21;++i)if(!std::isfinite(coeff[i]))return false;
        maps.assign(coeff,coeff+rows*21);
        prefix=entry;count=entry+rows;
        return true;
    }

    // Called under the Python bridge's writer lock. Only the capture stamp
    // is a heartbeat. Replaying a frame cannot extend its validity.
    int update(int64_t stamp, const double *v, int64_t now) {
        if(stamp<=0 || stamp>now || (v && !(length({v[0],v[1],v[2]})<=max_shift_m+1e-12))){
            invalid.store(true);return bad_input;
        }
        if(!v)target.put(-1,nullptr);
        else if(stamp>newest_stamp)target.put(stamp,v);
        newest_stamp=std::max(newest_stamp,stamp);
        return 0;
    }

    int advance(int64_t i, int64_t now, int64_t contact, double dt) {
        if(!first_body)first_body=last_valid=now;
        Vector goal{};
        int64_t stamp=-1;
        if(contact<=0 || contact>now || now-contact>contact_age_ns)contact_since=0;
        else if(!contact_since)contact_since=now;
        // A pre-contact frame must never be reused after loss/reacquisition.
        const bool fresh=contact_since && target.get(stamp,goal.data()) && stamp>=contact_since &&
                         stamp<=now && now-stamp<=image_age_ns;
        if(now-last_valid>=timeout_ns)return stale;
        if(fresh){last_valid=std::max(last_valid,stamp);started=true;}
        // Bound the terminal quintic's worst slope (1.875) even for a short
        // wipe. The final reference and all endpoint holds are exactly nominal.
        const double fade=std::min(2.5,.5*double(count-prefix-1)*dt);
        const double cap=std::min(max_shift_m,fade*max_speed_m_s/1.875);
        const double u=std::min(1.,(count-1-i)*dt/fade);
        const double weight=u*u*u*(10.+u*(-15.+6.*u));
        if(fresh){
            const double size=length(goal);
            Vector delta{};
            for(int j=0;j<3;++j)delta[j]=goal[j]*(size>cap?cap/size:1.)-ramp[j];
            const double dist=length(delta), step=dt*max_speed_m_s;
            const double alpha=dt/(.08+dt);
            for(int j=0;j<3;++j){
                ramp[j]+=delta[j]*(dist>step?step/dist:1.);
                smooth[j]+=alpha*(ramp[j]-smooth[j]);
                delta[j]=alpha*(smooth[j]-filtered[j]);
            }
            // Reserve part of the speed budget for the changing fade weight.
            const double budget=std::max(0.,step-std::abs(weight-previous_weight)*length(filtered));
            const double change=length(delta);
            for(int j=0;j<3;++j)filtered[j]+=delta[j]*(change>budget?budget/change:1.);
        }else{
            // Clear filter momentum, freeze the estimate, still taper at exit.
            ramp=smooth=filtered;
        }
        previous_weight=weight;
        for(int j=0;j<3;++j)pending[j]=weight*filtered[j];
        return 0;
    }

    // Derivatives use nominal sample time as in the trajectory planner. Keep
    // nominal float32 quantization separate from the double correction budget.
    bool within_budget(int k, const float *q, int64_t index, double correction, double dt) const {
        const auto &m=limits[k];
        double ref[4],change[]{correction,increment[0][k],increment[1][k],increment[2][k]},roundoff[4];
        for(int h=0;h<4;++h){
            const float b=q[7*std::max<int64_t>(0,index-h)+k];
            ref[h]=b;
            roundoff[h]=.5*(double(std::nextafter(std::abs(b),std::numeric_limits<float>::infinity()))-std::abs(b));
        }
        double period=1.;
        for(int d=1;d<=3;++d){
            for(int h=0;h<4-d;++h){
                ref[h]-=ref[h+1];
                change[h]-=change[h+1];
                roundoff[h]+=roundoff[h+1];
            }
            period*=dt;
            const double limit=m[d+1]*period;
            if(std::abs(change[0])>limit || std::abs(ref[0]+change[0])>limit+roundoff[0])return false;
        }
        return true;
    }

    int prepare(const float *samples, int64_t index, bool released, int64_t now,
                int64_t contact, double dt, float *frame) {
        if(invalid.load())return bad_input;
        const bool body=released && index>=prefix && index<count;
        if(body){
            const int code=advance(index,now,contact,dt);
            if(code)return code;
        }else std::fill_n(pending,3,0.);
        for(int k=0;k<7;++k){
            double shift=0.;
            if(body){
                const double *row=maps.data()+21*(index-prefix)+3*k;
                for(int j=0;j<3;++j)shift+=row[j]*pending[j];
            }
            const auto &m=limits[k];
            const float base=samples[index*7+k];
            const double value=base+shift;
            if(!std::isfinite(shift) || std::abs(shift)>max_joint_deg || value<m[0] || value>m[1] ||
               !within_budget(k,samples,index,shift,dt))return joint_limit;
            frame[k]=static_cast<float>(value);
            if(frame[k]<m[0] || frame[k]>m[1])return joint_limit;
            pending[3+k]=double(frame[k])-base;
            increment[2][k]=increment[1][k];
            increment[1][k]=increment[0][k];
            increment[0][k]=shift;
        }
        return 0;
    }
    void commit(int64_t index) {applied.put(index,pending);}
};
}
