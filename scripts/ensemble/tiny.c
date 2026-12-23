// Fixed topology for FaceExpressionNet 0.22.2. No imports or dynamic allocation.
// Model attribution and upstream MIT license are in demo/credits.txt.
#include <wasm_simd128.h>

typedef float F;
typedef v128_t V;
#define load wasm_v128_load
#define store wasm_v128_store
#define add wasm_f32x4_add
#define mul wasm_f32x4_mul
#define relu(x) wasm_f32x4_pmax(wasm_f32x4_splat(0), x)
#define expose(name) __attribute__((export_name(#name)))

enum { SIDE = 112, MAX = 56 * 56 * 32 };
static F params[323687], work[6][MAX];
expose(weights) F *weights(void) { return params; }
expose(scratch) F *scratch(void) { return work[0]; }

// Apply the first 3x3 stride-2 filter to a planar RGB input, converting
// to channels-last. SAME_UPPER pads only the last row and last column.
static void first(const F *restrict input, F *restrict y, const F *w) {
    const F mean[] = {122.782f, 117.001f, 104.298f};
    for (int r = 0; r < 56; ++r) for (int s = 0; s < 56; ++s) {
        V v[8];
        for (int i = 0; i < 8; i++) v[i] = load(w + 864 + 4*i);
        for (int dy = 0; dy < 3 && r*2+dy < SIDE; ++dy)
        for (int dx = 0; dx < 3 && s*2+dx < SIDE; ++dx)
        for (int c = 0; c < 3; ++c) {
            F rgb = input[(c*SIDE + r*2+dy)*SIDE + s*2+dx];
            V p = wasm_f32x4_splat((rgb - mean[c]) / 255.f);
            const F *kernel = w + ((dy*3 + dx)*3 + c)*32;
            for (int i = 0; i < 8; i++) v[i] = add(v[i], mul(p, load(kernel+4*i)));
        }
        for (int i = 0; i < 8; i++) store(y+4*i, relu(v[i]));
        y += 32;
    }
}

// No biases or activation between the depthwise and pointwise filters.
static void depth(const F *restrict x, F *restrict y, const F *restrict w,
                  int side, int channels, int stride) {
    const int pad = 2-stride;
    for (int r = -pad; r < side-pad; r += stride)
    for (int s = -pad; s < side-pad; s += stride) {
        for (int j = 0; j < channels; j += 16) {
            V a = wasm_f32x4_splat(0), b = a, c = a, d = a;
            for (int dy = 0; dy < 3; dy++) {
                if ((unsigned)(r+dy) >= (unsigned)side) continue;
                for (int dx = 0; dx < 3; dx++) {
                    if ((unsigned)(s+dx) >= (unsigned)side) continue;
                    const F *u = x + ((r+dy)*side + (s+dx))*channels + j;
                    const F *v = w + (3*dy + dx)*channels + j;
                    a = add(a, mul(load(u), load(v)));
                    b = add(b, mul(load(u+4), load(v+4)));
                    c = add(c, mul(load(u+8), load(v+8)));
                    d = add(d, mul(load(u+12), load(v+12)));
                }
            }
            store(y+j, a); store(y+j+4, b); store(y+j+8, c); store(y+j+12, d);
        }
        y += channels;
    }
}

// 8x8 register tile. Scratch planes have room for the incomplete last
// tile at 14x14 and 7x7. The padded pixels never enter the next layer.
static void point(const F *restrict x, F *restrict y, const F *restrict w,
                  int n, int ci, int co) {
    const F *bias = w + ci*co;
    for (int i = 0; i < n; i += 8) for (int j = 0; j < co; j += 8) {
        V a[8], b[8];
        for (int r = 0; r < 8; r++) { a[r] = load(bias+j); b[r] = load(bias+j+4); }
        for (int k = 0; k < ci; k++) {
            const F *v = w + k*co+j;
            V p = load(v), q = load(v+4);
            for (int r = 0; r < 8; r++) {
                V s = wasm_v128_load32_splat(x+(i+r)*ci+k);
                a[r] = add(a[r], mul(p,s));
                b[r] = add(b[r], mul(q,s));
            }
        }
        for (int r = 0; r < 8; r++) {
            F *z = y+(i+r)*co+j;
            store(z, a[r]); store(z+4, b[r]);
        }
    }
}

expose(run) void run(void) {
    // x holds the input, then the output of each block, then seven logits.
    F *x=work[0], *act=work[1], *tmp=work[2], *a=work[3], *b=work[4], *c=work[5];
    const F *w=params;
    first(x, a, w);
    w += 864 + 32;
    for (int block=0; block<4; block++) {
        int side=56>>block, co=32<<block, n=side*side;
        for (int layer=!block; layer<4; layer++) {
            int stride=layer ? 1 : 2, ci=co/stride;
            depth(layer == 0 ? x : layer == 1 ? a : act, tmp, w, side*stride, ci, stride);
            w += 9*ci;
            F *dest = layer==0 ? a : layer==1 ? b : layer==2 ? c : x;
            point(tmp, dest, w, n, ci, co);
            w += ci*co + co;
            // Right-associated residual sums, preserving the raw b and c.
            for (int i=0; i<n*co; i+=4) {
                V v=load(dest+i);
                if (layer>2) v=add(load(c+i),v);
                if (layer>1) v=add(load(b+i),v);
                if (layer>0) v=add(load(a+i),v);
                store(layer==0 || layer==3 ? dest+i : act+i, relu(v));
            }
        }
    }
    for (int j=0; j<256; j++) {
        F sum=0;
        for (int i=0; i<49; i++) sum += x[i*256+j];
        tmp[j]=sum/49.f;
    }
    for (int j=0; j<7; j++) {
        F z=w[256*7+j];
        for (int i=0; i<256; i++) z+=tmp[i]*w[i*7+j];
        x[j]=z;
    }
}
