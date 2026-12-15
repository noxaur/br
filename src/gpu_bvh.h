#pragma once
#include "device_types.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

// CUDA and Metal consume the same four-vector node format and original triangle indices.
namespace {
struct Aabb {
    float lo[3]={3e38f,3e38f,3e38f}, hi[3]={-3e38f,-3e38f,-3e38f};
    void grow(const Aabb &b) { for (int k=0;k<3;k++) { lo[k]=std::min(lo[k],b.lo[k]); hi[k]=std::max(hi[k],b.hi[k]); } }
    float area() const {
        float d[3];
        for (int k=0;k<3;k++) d[k]=std::max(0.f,hi[k]-lo[k]);
        return d[0]*d[1]+d[1]*d[2]+d[2]*d[0];
    }
};

struct Bvh {
    std::vector<Aabb> box;
    std::vector<float> cen;
    std::vector<int> idx;
    std::vector<V> node, tri;
    int maxLeaf=4;
    int depth=0;
    double ms=0;

    static V corner(const float *v,int ref) { V r{v[0],v[1],v[2],0}; memcpy(&r.w,&ref,4); return r; }
    Aabb bounds(int b,int e) const { Aabb r; for (int i=b;i<e;i++) r.grow(box[idx[i]]); return r; }

    // Returns the child ref for triangles idx[b,e). SAH to depth 32, then median splits: depth <= 32+27 < 64.
    int build(int b,int e,int level) {
        depth=std::max(depth,level);
        int n=e-b;
        if (n<=maxLeaf) return ~(b<<4|n);
        float clo[3]={3e38f,3e38f,3e38f}, chi[3]={-3e38f,-3e38f,-3e38f};
        for (int i=b;i<e;i++) for (int k=0;k<3;k++) {
            clo[k]=std::min(clo[k],cen[3*idx[i]+k]);
            chi[k]=std::max(chi[k],cen[3*idx[i]+k]);
        }
        const int NB=16;
        int axis=-1, split=-1;
        float best=3e38f;
        for (int k=0;level<32 && k<3;k++) {
            float ext=chi[k]-clo[k];
            if (!(ext>0) || !std::isfinite(ext) || !std::isfinite(NB/ext)) continue;
            Aabb bins[NB]; int cnt[NB]={};
            float scale=NB/ext;
            for (int i=b;i<e;i++) {
                int j=std::min(NB-1,int((cen[3*idx[i]+k]-clo[k])*scale));
                bins[j].grow(box[idx[i]]); cnt[j]++;
            }
            float rightArea[NB]; int rightCount[NB]; Aabb acc; int c=0;
            for (int j=NB-1;j>0;j--) { acc.grow(bins[j]); c+=cnt[j]; rightArea[j]=acc.area(); rightCount[j]=c; }
            acc=Aabb(); c=0;
            for (int j=0;j<NB-1;j++) {
                acc.grow(bins[j]); c+=cnt[j];
                if (!c || !rightCount[j+1]) continue;
                float cost=acc.area()*c+rightArea[j+1]*rightCount[j+1];
                if (cost<best) { best=cost; axis=k; split=j; }
            }
        }
        int m;
        if (axis>=0) {
            float scale=NB/(chi[axis]-clo[axis]);
            m=int(std::partition(idx.begin()+b,idx.begin()+e,[&](int t) {
                return std::min(NB-1,int((cen[3*t+axis]-clo[axis])*scale))<=split; })-idx.begin());
        } else {
            int k=0;
            for (int a=1;a<3;a++) if (chi[a]-clo[a]>chi[k]-clo[k]) k=a;
            m=b+n/2;
            std::nth_element(idx.begin()+b,idx.begin()+m,idx.begin()+e,[&](int x,int y) { return cen[3*x+k]<cen[3*y+k]; });
        }
        if (m==b || m==e) m=b+n/2;
        int id=int(node.size()/4);
        node.resize(node.size()+4);
        int l=build(b,m,level+1), r=build(m,e,level+1);
        Aabb bl=bounds(b,m), br=bounds(m,e);
        node[4*id]=corner(bl.lo,l); node[4*id+1]=corner(bl.hi,r);
        node[4*id+2]=corner(br.lo,0); node[4*id+3]=corner(br.hi,0);
        return id;
    }

    explicit Bvh(const V *t,int ntri,int cap) : box(ntri), cen(3*size_t(ntri)), idx(ntri), maxLeaf(cap) {
        for (int i=0;i<ntri;i++) {
            const V &a=t[4*i], &e=t[4*i+1], &f=t[4*i+2];
            float p[3][3]={{a.x,a.y,a.z},{a.x+e.x,a.y+e.y,a.z+e.z},{a.x+f.x,a.y+f.y,a.z+f.z}};
            Aabb &bx=box[i];
            float mag=0, ext=0;
            for (auto &q:p) for (int k=0;k<3;k++) {
                bx.lo[k]=std::min(bx.lo[k],q[k]); bx.hi[k]=std::max(bx.hi[k],q[k]);
                mag=std::max(mag,std::fabs(q[k]));
            }
            for (int k=0;k<3;k++) ext=std::max(ext,bx.hi[k]-bx.lo[k]);
            // Padding covers float rounding of the vertex sums above and of the device slab test.
            float pad=1e-5f*(mag+ext)+1e-30f;
            for (int k=0;k<3;k++) { bx.lo[k]-=pad; bx.hi[k]+=pad; cen[3*i+k]=.5f*(bx.lo[k]+bx.hi[k]); }
            for (int k=0;k<3;k++) if (!std::isfinite(cen[3*i+k])) cen[3*i+k]=0;
            idx[i]=i;
        }
        node.resize(4);  // root slot
        int root=build(0,ntri,0);
        if (root<0) {  // one leaf: root = {leaf, empty box}
            Aabb all=bounds(0,ntri), none;
            node[0]=corner(all.lo,root); node[1]=corner(all.hi,~0);  // ~0: empty leaf, never the root
            node[2]=corner(none.lo,0); node[3]=corner(none.hi,0);
        } else std::copy(node.begin()+4*root,node.begin()+4*root+4,node.begin());
        tri.resize(3*size_t(ntri));
        for (int k=0;k<ntri;k++) {
            int i=idx[k];
            tri[3*k]=t[4*i]; memcpy(&tri[3*k].w,&i,4);
            tri[3*k+1]=t[4*i+1]; tri[3*k+2]=t[4*i+2];
        }
    }
};
}
