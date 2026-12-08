#pragma once

#include <array>

namespace cb_udp {
namespace restrictions {
struct Vec {
    double x=0., y=0., z=0.;
    double operator[](int i) const { return i==0?x:i==1?y:z; }
    Vec operator+(Vec b) const { return {x+b.x,y+b.y,z+b.z}; }
    Vec operator-(Vec b) const { return {x-b.x,y-b.y,z-b.z}; }
    Vec operator*(double s) const { return {x*s,y*s,z*s}; }
    double dot(Vec b) const { return x*b.x+y*b.y+z*b.z; }
    Vec cross(Vec b) const { return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x}; }
    double length() const { return std::hypot(x,y,z); }
};

struct Pose {
    Vec center{};
    std::array<Vec,3> axes{{{1.,0.,0.},{0.,1.,0.},{0.,0.,1.}}};
    Vec rotate(Vec p) const { return axes[0]*p.x+axes[1]*p.y+axes[2]*p.z; }
    Vec local_vector(Vec p) const { return {axes[0].dot(p),axes[1].dot(p),axes[2].dot(p)}; }
    Vec local(Vec p) const { return local_vector(p-center); }
    Pose compose(const Pose &b) const {
        return {center+rotate(b.center),{rotate(b.axes[0]),rotate(b.axes[1]),rotate(b.axes[2])}};
    }
};
struct Box { Pose pose; Vec half; };
struct Cylinder { Pose pose; double radius, half_height; };
struct Sphere { Vec center; double radius; };
struct Body { Box local; int slot; bool exempt; };
struct Capsule { double z0,z1,radius; };
struct Joint { Pose origin; Vec axis; };

inline double box_support(const Box &box, Vec axis) {
    auto v=box.pose.local_vector(axis);
    return std::abs(v.x)*box.half.x+std::abs(v.y)*box.half.y+std::abs(v.z)*box.half.z;
}

inline Vec outside_box(Vec p, Vec half) {
    return {std::max(std::abs(p.x)-half.x,0.),std::max(std::abs(p.y)-half.y,0.),
            std::max(std::abs(p.z)-half.z,0.)};
}

inline bool boxes_clear(const Box &a,const Box &b,double margin) {
    const Vec delta=b.pose.center-a.pose.center;
    auto separates=[&](Vec v) {
        const double n=v.length();
        if(n<1e-10)return false;
        const Vec axis=v*(1./n);
        return std::abs(axis.dot(delta))-box_support(a,axis)-box_support(b,axis)>margin;
    };
    for(Vec v:a.pose.axes)if(separates(v))return true;
    for(Vec v:b.pose.axes)if(separates(v))return true;
    for(Vec v:a.pose.axes)for(Vec w:b.pose.axes)if(separates(v.cross(w)))return true;
    return false;
}

inline double segment_box_distance(Vec first,Vec last,const Box &box) {
    first=box.pose.local(first);
    last=box.pose.local(last);
    const Vec dir=last-first;
    std::array<double,8> knots{0.,1.,1.,1.,1.,1.,1.,1.};
    size_t count=2;
    for(int i=0;i<3;++i)if(std::abs(dir[i])>1e-15) {
        for(double face:{-box.half[i],box.half[i]}) {
            const double t=(face-first[i])/dir[i];
            if(t>0. && t<1.)knots[count++]=t;
        }
    }
    std::sort(knots.begin(),knots.end());
    double best=INFINITY;
    for(size_t k=1;k<count;++k) {
        const double lo=knots[k-1],hi=knots[k];
        const Vec mid=first+dir*((lo+hi)/2.);
        double slope_sq=0., intercept_slope=0.;
        for(int i=0;i<3;++i)if(std::abs(mid[i])>box.half[i]) {
            slope_sq+=dir[i]*dir[i];
            intercept_slope+=(first[i]-std::copysign(box.half[i],mid[i]))*dir[i];
        }
        const double t=slope_sq>0.?std::clamp(-intercept_slope/slope_sq,lo,hi):lo;
        for(double u:{lo,hi,t})best=std::min(best,outside_box(first+dir*u,box.half).length());
    }
    return best;
}

inline double cylinder_support(Vec axis,const Cylinder &c) {
    return c.radius*std::hypot(axis.x,axis.y)+c.half_height*std::abs(axis.z);
}

inline Vec cylinder_outside(Vec p,const Cylinder &c) {
    const double radial=std::hypot(p.x,p.y);
    const double factor=radial>c.radius?1.-c.radius/radial:0.;
    return {p.x*factor,p.y*factor,p.z-std::clamp(p.z,-c.half_height,c.half_height)};
}

inline bool box_cylinder_clear(const Box &box,const Cylinder &c,double margin) {
    const Vec delta=box.pose.center-c.pose.center;
    if(delta.length()-box.half.length()-std::hypot(c.radius,c.half_height)>margin)return true;
    const Vec center=c.pose.local_vector(delta);
    const Box local{{center,{c.pose.local_vector(box.pose.axes[0]),c.pose.local_vector(box.pose.axes[1]),
        c.pose.local_vector(box.pose.axes[2])}},box.half};
    auto separates=[&](Vec v) {
        const double n=v.length();
        if(n<=1e-12)return false;
        const Vec axis=v*(1./n);
        return std::abs(axis.dot(center))-box_support(local,axis)-cylinder_support(axis,c)>margin;
    };
    static const auto test_axes=[] {
        std::array<Vec,9> axes{{{0.,0.,1.}}};
        for(int i=0;i<8;++i) {
            const double theta=i*std::acos(-1.)/8.;
            axes[i+1]={std::cos(theta),std::sin(theta),0.};
        }
        return axes;
    }();
    for(Vec v:local.pose.axes)if(separates(v))return true;
    for(Vec v:test_axes) {
        if(separates(v))return true;
        for(Vec w:local.pose.axes)if(separates(v.cross(w)))return true;
    }
    return separates(cylinder_outside(center,c));
}

inline double segment_cylinder_distance(Vec first,Vec last,const Cylinder &c,double margin) {
    const Vec dir=c.pose.local_vector(last-first);
    first=c.pose.local(first);
    const double length_sq=dir.dot(dir);
    const double t=length_sq?std::clamp(-first.dot(dir)/length_sq,0.,1.):0.;
    const double broad=(first+dir*t).length()-std::hypot(c.radius,c.half_height);
    if(broad>margin)return broad;
    auto normal_at=[&](double u) {return cylinder_outside(first+dir*u,c);};
    Vec normal=normal_at(0.);
    if(normal.dot(dir)<0.) {
        normal=normal_at(1.);
        if(normal.dot(dir)>0.) {
            double lo=0.,hi=1.;
            for(int i=0;i<32;++i) {
                const double mid=(lo+hi)/2.;
                if(normal_at(mid).dot(dir)<0.)lo=mid;else hi=mid;
            }
            normal=normal_at((lo+hi)/2.);
        }
    }
    const double n=normal.length();
    if(!n)return 0.;
    const Vec axis=normal*(1./n);
    return std::max(0.,std::min(first.dot(axis),(first+dir).dot(axis))-cylinder_support(axis,c));
}

struct Guard {
    std::array<Joint,7> joints;
    Pose flange;
    std::array<Body,9> bodies;
    std::array<Capsule,2> capsules;
    std::vector<Sphere> spheres;
    std::vector<Box> boxes;
    std::vector<Cylinder> cylinders;
    Box camera;
    bool has_camera=false;
    double margin=0.;

    bool clear(const double *degrees) const {
        std::array<Pose,9> poses;
        for(size_t i=0;i<joints.size();++i) {
            const auto &joint=joints[i];
            const double q=degrees[i]*(std::acos(-1.)/180.);
            const double s=std::sin(q),c=std::cos(q);
            Pose turn;
            for(auto &v:turn.axes)
                v=v*c+joint.axis.cross(v)*s+joint.axis*(joint.axis.dot(v)*(1.-c));
            poses[i+1]=poses[i].compose(joint.origin).compose(turn);
        }
        poses.back()=poses[7].compose(flange);
        const Pose &tool=poses.back();
        const Box camera_world{tool.compose(camera.pose),camera.half};
        auto box_clear=[&](const Box &b) {
            for(const auto &sphere:spheres)
                if(!(outside_box(b.pose.local(sphere.center),b.half).length()>sphere.radius+margin))return false;
            for(const auto &other:boxes)if(!boxes_clear(b,other,margin))return false;
            for(const auto &other:cylinders)if(!box_cylinder_clear(b,other,margin))return false;
            return true;
        };
        for(const auto &body:bodies) {
            const Box b{poses[body.slot].compose(body.local.pose),body.local.half};
            if(!box_clear(b))return false;
            if(has_camera && !body.exempt && !boxes_clear(camera_world,b,margin))return false;
        }
        if(has_camera && !box_clear(camera_world))return false;
        for(const auto &capsule:capsules) {
            const Vec first=tool.center+tool.axes[2]*capsule.z0;
            const Vec last=tool.center+tool.axes[2]*capsule.z1;
            const double clearance=margin+capsule.radius;
            for(const auto &sphere:spheres) {
                const Vec p=tool.local(sphere.center);
                const Vec delta{p.x,p.y,p.z-std::clamp(p.z,capsule.z0,capsule.z1)};
                if(!(delta.length()>sphere.radius+clearance))return false;
            }
            for(const auto &other:boxes)
                if(!(segment_box_distance(first,last,other)>clearance))return false;
            for(const auto &other:cylinders)
                if(!(segment_cylinder_distance(first,last,other,clearance)>clearance))return false;
            if(has_camera && !(segment_box_distance(first,last,camera_world)>clearance))return false;
        }
        return true;
    }
};
}
}
