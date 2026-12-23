// SIMD kernels for two fixed NHWC networks. No imports, heap or external I/O.
// Buffer offsets and layer arguments come from our hash-checked model only.
#include <wasm_simd128.h>
typedef float F;
typedef v128_t V;
#define load wasm_v128_load
#define put wasm_v128_store
#define add wasm_f32x4_add
#define mul wasm_f32x4_mul
#define export(name) __attribute__((export_name(#name))) void name

// Pointwise convolution dominates MobileFaceNet. Reuse each vector of 8
// weights across 4 pixels. The 1-, 7- and 10-output heads use scalar code.
export(point)(const F *restrict x,F *restrict y,const F *restrict w,
              const F *restrict b,int n,int ci,int co) {
  int i=0;
  if(co%8==0) for(;i+4<=n;i+=4) {
    for(int j=0;j<co;j+=8) {
      V a=load(b+j),c=load(b+j+4),d=a,e=c,f=a,g=c,h=a,l=c;
      const F *u=x+i*ci;
      const F *v=w+j;
      for(int k=0;k<ci;k++,v+=co){
        V p=load(v),q=load(v+4);
        V r=wasm_v128_load32_splat(u+k);
        a=add(a,mul(p,r)); c=add(c,mul(q,r));
        r=wasm_v128_load32_splat(u+ci+k);
        d=add(d,mul(p,r)); e=add(e,mul(q,r));
        r=wasm_v128_load32_splat(u+2*ci+k);
        f=add(f,mul(p,r)); g=add(g,mul(q,r));
        r=wasm_v128_load32_splat(u+3*ci+k);
        h=add(h,mul(p,r)); l=add(l,mul(q,r));
      }
      F *z=y+i*co+j;
      put(z,a);put(z+4,c);z+=co;put(z,d);put(z+4,e);z+=co;
      put(z,f);put(z+4,g);z+=co;put(z,h);put(z+4,l);
    }
  }
  for(;i<n;i++){
    for(int j=0;j<co;j++) y[i*co+j]=b[j];
    for(int k=0;k<ci;k++){
      F val=x[i*ci+k];
      for(int j=0;j<co;j++) y[i*co+j]+=w[k*co+j]*val;
    }
  }
}

// Only the first 3x3 layer is a full spatial convolution.
export(spatial)(const F *restrict x,F *restrict y,const F *restrict w,
    const F *restrict b,int side,int ci,int co,int kernel,int stride,int pad,int depthwise) {
  const int out=(side+2*pad-kernel)/stride+1;
  for(int row=0;row<out;row++) for(int col=0;col<out;col++){
    F *z=y+(row*out+col)*co;
    for(int j=0;j<co;j++) z[j]=b[j];
    for(int r=0;r<kernel;r++){
      int yy=row*stride+r-pad;
      if(yy<0||yy>=side) continue;
      for(int s=0;s<kernel;s++){
        int xx=col*stride+s-pad;
        if(xx<0||xx>=side)continue;
        const F *u=x+(yy*side+xx)*ci;
        if(depthwise) {
          const F *v=w+(r*kernel+s)*co;
          for(int j=0;j<co;j++) z[j]+=u[j]*v[j];
        } else {
          const F *v=w+(r*kernel+s)*ci*co;
          for(int k=0;k<ci;k++) for(int j=0;j<co;j++) z[j]+=u[k]*v[k*co+j];
        }
      }
    }
  }
}
export(sum)(const F *restrict x,F *restrict y,const F *restrict residual,int n) {
  for(int i=0;i<n;i++) y[i]=x[i]+residual[i];
}
export(rectify)(const F *restrict x,F *restrict y,const F *restrict slope,int n,int c) {
  for(int i=0;i<n;i+=c) for(int j=0;j<c;j++){
    F a=x[i+j];y[i+j]=a<0?a*slope[j]:a;
  }
}
export(pool)(const F *restrict x,F *restrict y,int side,int c) {
  for(int r=0;r<side;r+=2)for(int s=0;s<side;s+=2) {
    const F *p=x+(r*side+s)*c;
    for(int i=0;i<c;i++) {
      F a=p[i]>p[i+c]?p[i]:p[i+c];
      F b=p[i+side*c]>p[i+side*c+c]?p[i+side*c]:p[i+side*c+c];
      *y++ = a>b?a:b;
    }
  }
}
export(up)(const F *restrict x,F *restrict y,int side,int c) {
  for(int r=0;r<2*side;r++)for(int s=0;s<2*side;s++){
    const F *p=x+(r/2*side+s/2)*c;
    for(int i=0;i<c;i++) *y++=p[i];
  }
}
