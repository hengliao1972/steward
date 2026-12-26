// Same operational-space control law as PandaOmronDrive. The Python implementation
// handles singular and poorly-conditioned systems, including pseudo-inverse cases.
#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>

template<int N> struct SPD {
    double a[N][N]{};
    bool factor() {
        double mx=0;
        for(int i=0;i<N;++i)mx=std::max(mx,a[i][i]);
        for(int i=0;i<N;++i)for(int j=0;j<=i;++j){
            double x=a[i][j];
            for(int k=0;k<j;++k)x-=a[i][k]*a[j][k];
            if(i==j){
                if(!(x>1e-8*mx))return false;
                a[i][j]=std::sqrt(x);
            }else a[i][j]=x/a[j][j];
        }
        return true;
    }
    void solve(double* v){
        for(int i=0;i<N;++i){for(int j=0;j<i;++j)v[i]-=a[i][j]*v[j];v[i]/=a[i][i];}
        for(int i=N-1;i>=0;--i){for(int j=i+1;j<N;++j)v[i]-=a[j][i]*v[j];v[i]/=a[i][i];}
    }
};
extern "C" int control(const mjModel* m,mjData* d,const int* ix,const double* par,double* tmp) {
    const int n=m->nv;
    double* mass=tmp;double* jac=mass+n*n;double* ori=jac+6*n;
    int tool=ix[0],origin=ix[1];
    const int* arm=ix+2;const int* qp=ix+9;const int* act=ix+16;
    const double* target=par; const double* rotation=par+3; const double* rest=par+12;
    mj_jacSite(m,d,jac,jac+3*n,tool);
    mj_jacSite(m,d,ori,ori+3*n,origin);
    mj_fullM(m,mass,d->qM);
    SPD<7> M; SPD<6> H; SPD<3> P,R;
    double nt[7]{},A[6][7],J[6][7],w[6]{},u[6]{};
    for(int i=0;i<7;++i)for(int j=0;j<7;++j){
        M.a[i][j]=mass[arm[i]*n+arm[j]];
        nt[i]+=M.a[i][j]*(10.*(rest[j]-d->qpos[qp[j]])-2.*std::sqrt(10.)*d->qvel[arm[j]]);
    }
    if(!M.factor())return 0;
    for(int i=0;i<6;++i){
        for(int j=0;j<7;++j)A[i][j]=J[i][j]=jac[i*n+arm[j]];
        M.solve(A[i]);
        for(int j=0;j<7;++j)u[i]+=A[i][j]*nt[j];
    }
    for(int i=0;i<6;++i)for(int j=0;j<6;++j){
        for(int k=0;k<7;++k)H.a[i][j]+=J[i][k]*A[j][k];
        if(i<3&&j<3)P.a[i][j]=H.a[i][j];
        if(i>=3&&j>=3)R.a[i-3][j-3]=H.a[i][j];
    }
    if(!P.factor()||!R.factor()||!H.factor())return 0;
    const double* O=d->site_xmat+origin*9;const double* T=d->site_xmat+tool*9;
    double B[9]{};
    for(int i=0;i<3;++i){
        w[i]=d->site_xpos[origin*3+i]-d->site_xpos[tool*3+i];
        for(int j=0;j<3;++j){
            w[i]+=O[3*i+j]*target[j];
            for(int k=0;k<3;++k)B[3*i+j]+=O[3*i+k]*rotation[3*k+j];
        }
    }
    for(int i=0;i<3;++i){
        int j=(i+1)%3,k=(i+2)%3;
        for(int col=0;col<3;++col)w[i+3]+=.5*(T[j*3+col]*B[k*3+col]-T[k*3+col]*B[j*3+col]);
    }
    for(int i=0;i<6;++i){
        double v=0;for(int j=0;j<n;++j)v+=(ori[i*n+j]-jac[i*n+j])*d->qvel[j];
        w[i]=150.*w[i]+2.*std::sqrt(150.)*v;
    }
    P.solve(w); R.solve(w+3); H.solve(u);
    for(int j=0;j<7;++j){
        double tau=nt[j]+d->qfrc_bias[arm[j]];
        for(int i=0;i<6;++i)tau+=J[i][j]*(w[i]-u[i]);
        d->ctrl[act[j]]=tau;
    }
    int t=ix[23];
    d->ctrl[ix[25]]=mass[t*n+t]*(2000.*(par[19]-d->qpos[ix[24]])-2.*std::sqrt(2000.)*d->qvel[t])+d->qfrc_bias[t];
    for(int i=0;i<5;++i){
        int k=ix[26+i];const double* range=m->actuator_ctrlrange+2*k;
        d->ctrl[k]=range[0]+(1.+std::clamp(par[20+i],-1.,1.))*(range[1]-range[0])*.5;
    }
    for(int i=0;i<m->nu;++i)d->ctrl[i]=std::clamp(d->ctrl[i],m->actuator_ctrlrange[2*i],m->actuator_ctrlrange[2*i+1]);
    return 1;
}

// Conservative broad phase for the many sleeping kitchen fixtures. Restore
// the original masks before returning control to Steward and its observers.
extern "C" void bounded_step1(mjModel* m, mjData* d, const double* r, int* saved, double* box) {
    mj_kinematics(m,d);
    const int n=m->nbody;
    int* active=saved+2*n;
    int count=0;
    for(int i=0;i<n;++i){
        if(r[6*i+3]<0)continue;
        int t=m->body_treeid[i];
        if(t>=0 && d->tree_asleep[t]<0)active[count++]=i;
        const double* local=r+6*i;
        for(int a=0;a<3;a++){
            auto R=d->xmat+9*i+3*a;
            box[6*i+a]=d->xpos[3*i+a]+mju_dot3(R,local);
            box[6*i+3+a]=std::abs(R[0])*local[3]+std::abs(R[1])*local[4]+std::abs(R[2])*local[5];
        }
    }
    for(int i=0;i<n;++i){
        saved[2*i]=m->body_contype[i];
        saved[2*i+1]=m->body_conaffinity[i];
        if(r[6*i+3]<0)continue;
        const int t=m->body_treeid[i];
        if(t>=0 && d->tree_asleep[t]<0)continue;
        const double* p=box+6*i;
        bool near=false;
        for(int k=0;k<count;++k){
            const int j=active[k];
            const double* q=box+6*j;
            if(std::abs(p[0]-q[0])<=p[3]+q[3] && std::abs(p[1]-q[1])<=p[4]+q[4] &&
               std::abs(p[2]-q[2])<=p[5]+q[5]){near=true;break;}
        }
        if(!near)m->body_contype[i]=m->body_conaffinity[i]=0;
    }
    mj_step1(m,d);
    for(int i=0;i<n;++i){
        m->body_contype[i]=saved[2*i];
        m->body_conaffinity[i]=saved[2*i+1];
    }
}
