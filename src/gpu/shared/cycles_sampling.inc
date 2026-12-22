// SPDX-License-Identifier: MIT AND Apache-2.0
// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
// Cycles 5.3 permutation parameters and hash conventions, adapted for br.
// See THIRD_PARTY_NOTICES.md and the recurrence in cpu/cycles_sampling.rs.
#ifdef __CUDACC__
#define BR_REVERSE __brev
#else
#define BR_REVERSE strataRev
#endif
BR_SHADER(
BR_FN unsigned cyclesPermute(unsigned x,unsigned salt,bool quad) {
    x ^= x*0x3d20adeau;
    if(quad) x ^= (x<<1)&(x>>1)&0x55555555u;
    x = (x+salt)*((salt>>16)|1u);
    if(quad) x ^= (x<<1)&(x>>1)&0x55555555u;
    x ^= x*0x05526c56u;
    return x^(x*0x53a22864u);
}
BR_FN unsigned cyclesIndex(unsigned x,unsigned y,unsigned seed,unsigned total,unsigned sampleNumber) {
    unsigned code=0;
    for(int k=0;k<16;++k) code=(code<<2)|(((y>>k)&1u)<<1)|((x>>k)&1u);
    unsigned pixel=cyclesPermute(code,shaderHash(seed,0,0,0,1),true);
    return BR_REVERSE(pixel)*total+sampleNumber;
}
BR_FN float cyclesLane(unsigned x,unsigned salt) {
    unsigned word=BR_REVERSE(cyclesPermute(x,salt,false));
    return float(word)*(1.f/4294967808.f);
}
BR_FN BR_VEC cyclesDraw(unsigned index,unsigned set) {
    unsigned h=(set^(set>>16))*0x21f0aaadu;
    h=(h^(h>>15))*0xd35a2d97u;
    unsigned family=h^(h>>15)^0xe6fe3bebu;
    // Roulette and wavelength sampling use the scalar family, distinct from both camera and BSDF draws.
    if(set==28 || (set!=0 && set%16==0)) {
        unsigned lane=BR_REVERSE(cyclesPermute(BR_REVERSE(index),family^0xbff95bfeu,false));
        return BR_VEC{cyclesLane(lane,family^0x635c77bdu),0,0};
    }
    unsigned bits=BR_REVERSE(cyclesPermute(BR_REVERSE(index),family^(set ? 0xcaa726acu : 0xf8ade99au),false));
    unsigned x=bits,y=0,z=0,v=1,w=1,next=3;
    while(bits) {
        if(bits&1u) { y^=v; z^=w; }
        v^=v<<1;
        unsigned old=w;
        w=next;
        next^=old^(old<<2);
        bits>>=1;
    }
    return BR_VEC{cyclesLane(x,family^(set ? 0x9e78e391u : 0xe0aaaf76u)),
                  cyclesLane(y,family^(set ? 0x67c33241u : 0x94964d4eu)),
                  cyclesLane(z,family^0x78c395c5u)};
}
BR_FN float cyclesBox(float u) {
    float t=u*1023.f;
    return lower(t,1022.f)*(1024.f/(1023.f*1023.f))*lower(1.f,1023.f-t);
}
)
#undef BR_REVERSE
