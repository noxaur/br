// Shared primary-ray projection. Raster x,y range from -1 to 1, bottom up.
// u,v are an independent aperture sample in the unit square.
BR_SHADER(
struct CameraRay {
    BR_VEC origin, direction;
    float dp, dd, clip;
};
BR_FN CameraRay primaryRay(BR_FRAME data, BR_FRAME lens, float x, float y,
                           float width, float height, float u, float v, bool cyclesBoxMode) {
    BR_VEC eye=BR_GET(data[0]), center=BR_GET(data[1]), right=BR_GET(data[2]), up=BR_GET(data[3]);
    BR_VEC axis=BR_GET(lens[2]), ray=center+right*x+up*y;
    float projection=lens[0].x, radius=lens[0].y, focus=lens[0].z;
    CameraRay result;
    result.origin=eye;
    result.dp=0;
    result.clip=0;
    if(projection>=2) {
        x+=dot(center-axis,right)/dot(right,right);
        y+=dot(center-axis,up)/dot(up,up);
        BR_VEC a=BR_NORM(right), b=BR_NORM(up);
        if(projection==3 || projection==4) {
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
            a=rotation+turn*sector/blades;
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
    result.direction=BR_NORM(ray);
    BR_VEC ex=BR_NORM(ray+right*(2.f/width))-result.direction;
    BR_VEC ey=BR_NORM(ray+up*(2.f/height))-result.direction;
    if(projection!=2) result.dd=projection==1 ? 0.f : .5f*(sqrt(dot(ex,ex))+sqrt(dot(ey,ey)));
    // Cycles starts camera rays on the near plane, or on a sphere for panoramas.
    if(lens[3].w>0) {
        result.clip=projection>=2 ? lens[3].w : lens[3].w/(dot(result.direction,axis)>1e-6f ? dot(result.direction,axis) : 1e-6f);
        result.origin=result.origin+result.direction*result.clip;
    }
    return result;
}
)
