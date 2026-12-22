// Shared primary-ray projection. Raster x,y range from -1 to 1, bottom up.
// u,v are an independent aperture sample in the unit square.
BR_SHADER(
struct CameraRay {
    BR_VEC origin, direction, response;
    float dp, dd, clip, far;
};
// kernel/util/lookup_table.h lookup_table_read on the 1024-entry pixel filter table (four per frame).
BR_FN float filterEntry(BR_FRAME table, int i) {
    float x=table[i>>2].x, y=table[i>>2].y, z=table[i>>2].z, w=table[i>>2].w;
    int k=i&3;
    return k==0 ? x : k==1 ? y : k==2 ? z : w;
}
BR_FN float filterLookup(BR_FRAME table, float u) {
    float f=(u<0.f ? 0.f : u>1.f ? 1.f : u)*1023.f;
    int i=int(f)<1023 ? int(f) : 1023, n=i+1<1023 ? i+1 : 1023;
    float t=f-float(i);
    return t==0.f ? filterEntry(table,i) : (1.f-t)*filterEntry(table,i)+t*filterEntry(table,n);
}
BR_FN CameraRay primaryRay(BR_FRAME data, BR_FRAME lens, float x, float y,
                           float width, float height, float u, float v, bool cyclesBoxMode) {
    BR_VEC eye=BR_GET(data[0]), center=BR_GET(data[1]), right=BR_GET(data[2]), up=BR_GET(data[3]);
    BR_VEC axis=BR_GET(lens[2]), ray=center+right*x+up*y;
    float projection=lens[0].x, radius=lens[0].y, focus=lens[0].z;
    CameraRay result;
    result.origin=eye;
    result.response=BR_GET(lens[8])+BR_GET(lens[9])*(.5f*(x+1.f))+BR_GET(lens[10])*(.5f*(y+1.f));
    // Wide reconstruction filters can sample beyond the film.
    if(result.response.x<0) result.response.x=0;
    if(result.response.y<0) result.response.y=0;
    if(result.response.z<0) result.response.z=0;
    result.dp=0;
    result.clip=0;
    // Clip End (lens[5].y, 0 for none) as a distance from the lens: camera depth, or distance for panoramas.
    result.far=lens[5].y>0 ? lens[5].y : 3.0e38f;
    if(projection>=2) {
        x+=dot(center-axis,right)/dot(right,right);
        y+=dot(center-axis,up)/dot(up,up);
        BR_VEC a=BR_NORM(right), b=BR_NORM(up);
        if(projection==9) {
            float p=(1+x)*2.f*lens[1].x, q=(1+y)*1.5f*lens[1].x;
            float i=floor(p), j=floor(q), s=p-i-.5f, t=q-j-.5f;
            if(i==0 && j==1) ray=a*(-.5f)+b*t+axis*s;
            else if(i==1 && j==1) ray=a*s+b*t+axis*.5f;
            else if(i==2 && j==1) ray=a*.5f+b*t-axis*s;
            else if(i==3 && j==1) ray=a*(-s)+b*t-axis*.5f;
            else if(i==1 && j==2) ray=a*s+b*.5f-axis*t;
            else if(i==1 && j==0) ray=a*s-b*.5f+axis*t;
            else {result.dd=-1;result.direction=axis;return result;}
        } else if(projection>=6) {
            x*=lens[1].y*.5f;
            y*=lens[1].z*.5f;
            float r=sqrt(x*x+y*y), k=lens[1].w, angle;
            if(projection==8) {
                angle=-(k+r*(lens[6].x+r*(lens[6].y+r*(lens[6].z+r*lens[6].w))));
            } else {
                if(r>2*k) {result.dd=-1;result.direction=axis;return result;}
                angle=2.f*asin(r/(2*k));
            }
            if(!(fabs(angle)<=lens[1].x*.5f)) {result.dd=-1;result.direction=axis;return result;}
            ray=axis*cos(angle)+(r==0 ? b : (a*x+b*y)*(1.f/r))*sin(angle);
        } else if(projection==3 || projection==4) {
            if(projection==3) {
                float r=sqrt(x*x+y*y), theta=r*lens[1].x*.5f;
                if(r>1) {result.dd=-1;result.direction=axis;return result;}
                ray=r==0 ? axis : axis*cos(theta)+(a*x+b*y)*(sin(theta)/r);
            } else ray=axis+a*tan(.7853981634f*x)+b*tan(.7853981634f*y);
        } else {
        float dx=lens[1].y-lens[1].x, dy=lens[1].w-lens[1].z;
        float yaw=lens[1].x+dx*(.5f*(1+x)), pitch=lens[1].z+dy*(.5f*(1+y));
        BR_VEC horizontal=axis*cos(yaw)+a*sin(yaw);
        if(projection==2) {
            ray=horizontal*cos(pitch)+b*sin(pitch);
            result.dd=.5f*(dx*cos(pitch)/width+dy/height);
        } else ray=horizontal+b*pitch;
        }
        right=a; up=b;
    }
    if(projection==1) {
        result.origin=eye+(ray-axis);
        ray=axis;
        result.dp=sqrt(dot(right,right))/width+sqrt(dot(up,up))/height;
    }
    if(radius>0) {
        float blades=lens[3].x, rotation=lens[3].y, ratio=lens[3].z;
        float turn=6.28318530718f;
        float a=turn*u;
        float dx=cos(a), dy=sin(a);
        if(blades>=3) {
            float sector=floor(u*blades), t=u*blades-sector;
            a=rotation+.5f*turn*(2*sector-1)/blades;  // Cycles corners at rotation +- pi/n
            float b=a+turn/blades;
            dx=(1-t)*cos(a)+t*cos(b);
            dy=(1-t)*sin(a)+t*sin(b);
        } else if(cyclesBoxMode) {
            BR_VEC xy=cyclesDisk(u,v);
            dx=xy.x; dy=xy.y; v=1;
        }
        BR_VEC apertureU=BR_NORM(right), apertureV=BR_NORM(up);
        if(projection>=2) {
            ray=BR_NORM(ray);
            BR_VEC tangent=axis-ray*dot(axis,ray);
            if(dot(tangent,tangent)>1e-12f) apertureU=BR_NORM(tangent);
            apertureV=BR_NORM(cross(ray,apertureU));
        }
        BR_VEC disk=(apertureU*(dx/ratio)+apertureV*dy)*(radius*sqrt(v));
        result.origin=result.origin+disk;
        ray=ray-disk*(1.f/focus);
    }
    if(lens[7].x!=0) {
        float offset=lens[7].x, distance=lens[7].y, start=lens[7].z, end=lens[7].w;
        BR_VEC displacement=BR_NORM(right)*offset;
        if(start>=0) {
            ray=BR_NORM(ray);
            BR_VEC vertical={0.f,0.f,1.f};
            float yabs=fabs(ray.z);
            float latitude=asin(yabs>1 ? 1.f : yabs);
            float factor=latitude<=start ? 1.f : latitude>=end ? 0.f :
                cos(1.57079632679f*(latitude-start)/(end-start));
            BR_VEC side=cross(ray,vertical);
            displacement=dot(side,side)>0 ? BR_NORM(side)*(offset*factor) : side;
        }
        result.origin=result.origin+displacement;
        if(distance>0) ray=ray-displacement*(1.f/distance);
    }
    result.direction=BR_NORM(ray);
    BR_VEC ex=BR_NORM(ray+right*(2.f/width))-result.direction;
    BR_VEC ey=BR_NORM(ray+up*(2.f/height))-result.direction;
    if(projection!=2) result.dd=projection==1 ? 0.f : .5f*(sqrt(dot(ex,ex))+sqrt(dot(ey,ey)));
    // Cycles starts camera rays on the near plane, or on a sphere for panoramas.
    if(lens[3].w>0) {
        result.clip=projection>=2 ? lens[3].w : lens[3].w/(dot(result.direction,axis)>1e-6f ? dot(result.direction,axis) : 1e-6f);
        result.origin=result.origin+result.direction*result.clip;
    }
    if(lens[5].y>0 && projection==0)
        result.far=lens[5].y/(dot(result.direction,axis)>1e-6f ? dot(result.direction,axis) : 1e-6f);
    return result;
}
)
