// CPU triangle pass for the Steward RGB-D view. Pixel centers lie at half-integers.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <vector>
namespace py = pybind11;
struct Point {
    double x, y, z;
};
using Lens = std::array<double, 4>;

struct Buffer {
    int height, width;
    float* depth;
    int* ids;
    Lens k;

    Point project(Point p) const {
        return {p.x * k[0] / p.z + k[2] - .5, p.y * k[1] / p.z + k[3] - .5, 1. / p.z};
    }
    void draw(Point a, Point b, Point c, int id) const {
        double x0 = std::max(0., std::min({a.x,b.x,c.x}));
        double x1 = std::min(width-1., std::max({a.x,b.x,c.x}));
        double y0 = std::max(0., std::min({a.y,b.y,c.y}));
        double y1 = std::min(height-1., std::max({a.y,b.y,c.y}));
        if (x0>x1 || y0>y1) return;
        double dx=b.x-a.x, dy=b.y-a.y, ex=c.x-a.x, ey=c.y-a.y, det=dx*ey-dy*ex;
        if (std::abs(det)<1.e-12) return;
        dx/=det; dy/=det; ex/=det; ey/=det;
        for (int y=std::ceil(y0); y<=y1; ++y) {
            for (int x=std::ceil(x0); x<=x1; ++x) {
                double u=(x-a.x)*ey-(y-a.y)*ex, v=(y-a.y)*dx-(x-a.x)*dy;
                if (u < -1.e-9 || v < -1.e-9 || u+v > 1.000000001) continue;
                float z=1./(a.z+u*(b.z-a.z)+v*(c.z-a.z));
                size_t idx=size_t(y)*width+x;
                if (!depth[idx] || z<depth[idx]) {
                    depth[idx]=z;
                    ids[idx]=id;
                }
            }
        }
    }
    void clip(const Point* tri, int id) const {
        constexpr double near=.005;
        Point poly[4];
        int count=0;
        Point a=tri[2];
        for (int i=0; i<3; ++i) {
            Point b=tri[i];
            if ((a.z>=near)!=(b.z>=near)) {
                double s=(near-a.z)/(b.z-a.z);
                poly[count++]=project({a.x+s*(b.x-a.x), a.y+s*(b.y-a.y), near});
            }
            if (b.z>=near) poly[count++]=project(b);
            a=b;
        }
        if (count>=3) draw(poly[0],poly[1],poly[2],id);
        if (count==4) draw(poly[0],poly[2],poly[3],id);
    }
};

py::tuple raster(py::array_t<float> vertices, py::array_t<int> faces, py::array_t<double> transforms,
                 py::array_t<int> ranges, Lens lens, int h, int w) {
    auto v=vertices.unchecked<2>();
    auto f=faces.unchecked<2>();
    auto t=transforms.unchecked<3>();
    auto r=ranges.unchecked<2>();
    if (h<=0 || w<=0 || v.shape(1)!=3 || f.shape(1)!=3 || t.shape(1)!=4 || t.shape(2)!=4 ||
        r.shape(1)!=2 || t.shape(0)<r.shape(0)) throw py::value_error("Invalid raster arrays");
    py::array_t<float> depth({h,w});
    py::array_t<int> ids({h,w});
    Buffer out{h,w,depth.mutable_data(),ids.mutable_data(),lens};
    std::fill_n(out.depth,size_t(w)*h,0.f);
    std::fill_n(out.ids,size_t(w)*h,-1);
    int first=0, face=0;
    std::vector<Point> points;
    for (int m=0; m<r.shape(0); ++m) {
        int end=r(m,0), last=r(m,1);
        if (end<first || end>v.shape(0) || last<face || last>f.shape(0))
            throw py::value_error("Invalid mesh range");
        points.resize(end-first);
        for (int j=first; j<end; ++j) {
            auto coord=[&](int k){return t(m,k,0)*v(j,0)+t(m,k,1)*v(j,1)+t(m,k,2)*v(j,2)+t(m,k,3);};
            Point p{coord(0),coord(1),coord(2)};
            if (!std::isfinite(p.x+p.y+p.z)) throw py::value_error("Nonfinite vertex");
            points[j-first]=p;
        }
        for (; face<last; ++face) {
            Point tri[3];
            for (int j=0; j<3; ++j) {
                int ix=f(face,j);
                if (ix<first || ix>=end) throw py::value_error("Invalid face index");
                tri[j]=points[ix-first];
            }
            out.clip(tri,face);
        }
        first=end;
    }
    return py::make_tuple(depth,ids);
}
PYBIND11_MODULE(_dojo_raster,m) {
    m.def("raster",&raster);
}
