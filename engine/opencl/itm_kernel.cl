/* OpenCL C port of SPLAT! ITM (Longley-Rice) point-to-point model.
 *
 * This is the ITM path of splat/itwom3.0.cpp (point_to_point_ITM and the
 * functions it transitively calls: qlrps, qlra, qlrpfl, hzns, z1sq1, d1thx,
 * qtile, lrprop, alos, adiff, ascat, avar, curve, aknfe, fht, h0f, ahd,
 * qerfi, qerf, abq_alos). The ITWOM "2" variants (alos2, adiff2, lrprop2,
 * saalos, ...) are NOT used by point_to_point_ITM and are intentionally
 * omitted.
 *
 * Precision is selected at build time:
 *   -DUSE_DOUBLE  -> real_t = double   (requires cl_khr_fp64)
 *   (undefined)   -> real_t = float
 *
 * Porting notes (see docs/ultra-dsm.md):
 *   * C++ function-scope `static` locals are forbidden in OpenCL C and are
 *     hoisted into an `itm_state` struct held privately by each work-item.
 *   * complex<double> is represented as real2_t (.x = re, .y = im) with
 *     hand-written cdiv/csqrtc/cabq/cabsv helpers, to avoid relying on
 *     complex built-ins whose availability/behaviour varies across drivers.
 *   * bool -> int (OpenCL C 1.2 has no bool).
 *   * No -cl-fast-relaxed-math: kept IEEE-strict for cross-vendor parity.
 *
 * OpenCL C 1.2 is the assumed baseline.
 */

/* Disable FMA contraction: the CPU reference (splat/itwom3.0.cpp compiled
 * with g++/clang++ -O2) does NOT contract a*b+c into fma(a,b,c), so to
 * match it bit-for-bit the GPU kernel must not either.  Without this
 * pragma some compilers contract FP64 expressions when the kernel is
 * large enough to allow cross-function inlining, producing subtly
 * different roundings. */
#pragma OPENCL FP_CONTRACT off

#ifdef USE_DOUBLE
#  define real_t double
#  define real2_t double2
#else
#  define real_t float
#  define real2_t float2
#endif

#define THIRD ((real_t)0.3333333333333333)

/* ----------------------------------------------------------------------- */
/* complex helpers (real2_t = (re, im))                                    */
/* ----------------------------------------------------------------------- */

static real_t cabq(real2_t r) { return r.x*r.x + r.y*r.y; }         /* |r|^2 (abq_alos) */
static real_t cabsv(real2_t r) { return sqrt(r.x*r.x + r.y*r.y); }  /* |r|  (abs)        */
static real2_t cdiv(real2_t a, real2_t b)
{
    real_t d = b.x*b.x + b.y*b.y;
    return (real2_t)((a.x*b.x + a.y*b.y) / d, (a.y*b.x - a.x*b.y) / d);
}
static real2_t csqrtc(real2_t z)
{
    real_t r = sqrt(z.x*z.x + z.y*z.y);
    real_t re = sqrt(fmax((real_t)0.0, (r + z.x) * (real_t)0.5));
    real_t im = sqrt(fmax((real_t)0.0, (r - z.x) * (real_t)0.5));
    if (z.y < (real_t)0.0) im = -im;
    return (real2_t)(re, im);
}

/* ----------------------------------------------------------------------- */
/* min/max (faithful if/else, no fmin/fmax NaN semantics)                  */
/* ----------------------------------------------------------------------- */

static int imin(int i, int j) { return i < j ? i : j; }
static int imax(int i, int j) { return i > j ? i : j; }
static real_t rmin(real_t a, real_t b) { return a < b ? a : b; }
static real_t rmax(real_t a, real_t b) { return a > b ? a : b; }

/* FORTRAN_DIM(x,y) = x-y if x>y else 0  (== fdim) */
#define FDIM(x,y) ((x) > (y) ? ((x) - (y)) : (real_t)0.0)

/* ----------------------------------------------------------------------- */
/* structs (mirror splat/itwom3.0.cpp, double -> real_t)                   */
/* ----------------------------------------------------------------------- */

typedef struct {
    real_t aref;
    real_t dist;
    real_t hg[2];
    real_t rch[2];
    real_t wn;
    real_t dh;
    real_t dhd;
    real_t ens;
    real_t encc;
    real_t cch;
    real_t cd;
    real_t gme;
    real_t zgndreal;
    real_t zgndimag;
    real_t he[2];
    real_t dl[2];
    real_t the[2];
    real_t tiw;
    real_t ght;
    real_t ghr;
    real_t rph;
    real_t hht;
    real_t hhr;
    real_t tgh;
    real_t tsgh;
    real_t thera;
    real_t thenr;
    int rpl;
    int kwx;
    int mdp;
    int ptx;
    int los;
} prop_type;

typedef struct {
    real_t sgc;
    int lvar;
    int mdvar;
    int klim;
} propv_type;

typedef struct {
    real_t dlsa;
    real_t dx;
    real_t ael;
    real_t ak1;
    real_t ak2;
    real_t aed;
    real_t emd;
    real_t aes;
    real_t ems;
    real_t dls[2];
    real_t dla;
    real_t tha;
} propa_type;

typedef struct {
    /* adiff */
    real_t wd1, xd1, afo, qk, aht, xht;
    /* alos */
    real_t wls;
    /* ascat */
    real_t ad, rr, etq, h0s;
    /* lrprop */
    int wlos, wscat;
    real_t dmin, xae;
} itm_state;

/* ----------------------------------------------------------------------- */
/* pure math helpers                                                       */
/* ----------------------------------------------------------------------- */

static real_t aknfe(real_t v2)
{
    if (v2 < (real_t)5.76)
        return (real_t)6.02 + (real_t)9.11 * sqrt(v2) - (real_t)1.27 * v2;
    return (real_t)12.953 + (real_t)10.0 * log10(v2);
}

static real_t fht(real_t x, real_t pk)
{
    real_t w, fhtv;
    if (x < (real_t)200.0) {
        w = -log(pk);
        if (pk < (real_t)1.0e-5 || x*w*w*w > (real_t)5495.0) {
            fhtv = (real_t)-117.0;
            if (x > (real_t)1.0)
                fhtv = (real_t)40.0 * log10(x) + fhtv;
        } else {
            fhtv = (real_t)2.5e-5 * x * x / pk - (real_t)8.686 * w - (real_t)15.0;
        }
    } else {
        fhtv = (real_t)0.05751 * x - (real_t)10.0 * log10(x);
        if (x < (real_t)2000.0) {
            w = (real_t)0.0134 * x * exp((real_t)-0.005 * x);
            fhtv = ((real_t)1.0 - w) * fhtv + w * ((real_t)40.0 * log10(x) - (real_t)117.0);
        }
    }
    return fhtv;
}

static real_t h0f(real_t r, real_t et)
{
    real_t a[5] = {(real_t)25.0, (real_t)80.0, (real_t)177.0, (real_t)395.0, (real_t)705.0};
    real_t b[5] = {(real_t)24.0, (real_t)45.0, (real_t)68.0, (real_t)80.0, (real_t)105.0};
    real_t q, x, h0fv, temp;
    int it = (int)et;
    if (it <= 0) { it = 1; q = (real_t)0.0; }
    else if (it >= 5) { it = 5; q = (real_t)0.0; }
    else q = et - it;
    temp = (real_t)1.0 / r;
    x = temp * temp;
    h0fv = (real_t)4.343 * log((a[it-1]*x + b[it-1]) * x + (real_t)1.0);
    if (q != (real_t)0.0)
        h0fv = ((real_t)1.0 - q) * h0fv + q * (real_t)4.343 * log((a[it]*x + b[it]) * x + (real_t)1.0);
    return h0fv;
}

static real_t ahd(real_t td)
{
    int i;
    real_t a[3] = {(real_t)133.4, (real_t)104.6, (real_t)71.8};
    real_t b[3] = {(real_t)0.332e-3, (real_t)0.212e-3, (real_t)0.157e-3};
    real_t c[3] = {(real_t)-4.343, (real_t)-1.086, (real_t)2.171};
    if (td <= (real_t)10e3) i = 0;
    else if (td <= (real_t)70e3) i = 1;
    else i = 2;
    return a[i] + b[i]*td + c[i]*log(td);
}

static real_t curve(real_t c1, real_t c2, real_t x1, real_t x2, real_t x3, real_t de)
{
    real_t temp1 = (de - x2) / x3;
    real_t temp2 = de / x1;
    temp1 *= temp1;
    temp2 *= temp2;
    return (c1 + c2 / ((real_t)1.0 + temp1)) * temp2 / ((real_t)1.0 + temp2);
}

static real_t qerfi(real_t q)
{
    real_t x, t, v;
    real_t c0=(real_t)2.515516698, c1=(real_t)0.802853, c2=(real_t)0.010328;
    real_t d1=(real_t)1.432788, d2=(real_t)0.189269, d3=(real_t)0.001308;
    x = (real_t)0.5 - q;
    t = rmax((real_t)0.5 - fabs(x), (real_t)0.000001);
    t = sqrt((real_t)-2.0 * log(t));
    v = t - ((c2*t + c1)*t + c0) / (((d3*t + d2)*t + d1)*t + (real_t)1.0);
    if (x < (real_t)0.0) v = -v;
    return v;
}

static real_t qerf(real_t z)
{
    real_t b1=(real_t)0.319381530, b2=(real_t)-0.356563782, b3=(real_t)1.781477937;
    real_t b4=(real_t)-1.821255987, b5=(real_t)1.330274429;
    real_t rp=(real_t)4.317008, rrt2pi=(real_t)0.398942280;
    real_t t, x, qerfv;
    x = z;
    t = fabs(x);
    if (t >= (real_t)10.0) {
        qerfv = (real_t)0.0;
    } else {
        t = rp / (t + rp);
        qerfv = exp((real_t)-0.5 * x * x) * rrt2pi * ((((b5*t + b4)*t + b3)*t + b2)*t + b1) * t;
    }
    if (x < (real_t)0.0) qerfv = (real_t)1.0 - qerfv;
    return qerfv;
}

/* ----------------------------------------------------------------------- */
/* qlrps                                                                   */
/* ----------------------------------------------------------------------- */

static void qlrps(real_t fmhz, real_t zsys, real_t en0, int ipol,
                  real_t eps, real_t sgm, private prop_type* prop)
{
    real_t gma = (real_t)157e-9;
    prop->wn = fmhz / (real_t)47.7;
    prop->ens = en0;
    if (zsys != (real_t)0.0)
        prop->ens *= exp(-zsys / (real_t)9460.0);
    prop->gme = gma * ((real_t)1.0 - (real_t)0.04665 * exp(prop->ens / (real_t)179.3));
    real2_t zq = (real2_t)(eps, (real_t)376.62 * sgm / prop->wn);
    real2_t zgm1 = (real2_t)(zq.x - (real_t)1.0, zq.y);
    real2_t prop_zgnd = csqrtc(zgm1);
    if (ipol != 0)
        prop_zgnd = cdiv(prop_zgnd, zq);
    prop->zgndreal = prop_zgnd.x;
    prop->zgndimag = prop_zgnd.y;
}

/* ----------------------------------------------------------------------- */
/* alos / adiff / ascat (state in itm_state)                               */
/* ----------------------------------------------------------------------- */

static real_t alos(real_t d, private prop_type* prop, private propa_type* propa,
                   private itm_state* st)
{
    real2_t prop_zgnd = (real2_t)(prop->zgndreal, prop->zgndimag);
    real2_t r;
    real_t s, sps, q, alosv;
    if (d == (real_t)0.0) {
        st->wls = (real_t)0.021 / ((real_t)0.021 + prop->wn * prop->dh / rmax((real_t)10e3, propa->dlsa));
        alosv = (real_t)0.0;
    } else {
        q = ((real_t)1.0 - (real_t)0.8 * exp(-d / (real_t)50e3)) * prop->dh;
        s = (real_t)0.78 * q * exp(-pow(q / (real_t)16.0, (real_t)0.25));
        q = prop->he[0] + prop->he[1];
        sps = q / sqrt(d*d + q*q);
        real2_t num = (real2_t)(sps - prop_zgnd.x, -prop_zgnd.y);
        real2_t den = (real2_t)(sps + prop_zgnd.x,  prop_zgnd.y);
        r = cdiv(num, den) * exp(-rmin((real_t)10.0, prop->wn * s * sps));
        q = cabq(r);
        if (q < (real_t)0.25 || q < sps)
            r = r * sqrt(sps / q);
        alosv = propa->emd * d + propa->aed;
        q = prop->wn * prop->he[0] * prop->he[1] * (real_t)2.0 / d;
        if (q > (real_t)1.57)
            q = (real_t)3.14 - (real_t)2.4649 / q;
        alosv = ((real_t)-4.343 * log(cabq((real2_t)(cos(q), -sin(q)) + r)) - alosv) * st->wls + alosv;
    }
    return alosv;
}

static real_t adiff(real_t d, private prop_type* prop, private propa_type* propa,
                    private itm_state* st)
{
    real2_t prop_zgnd = (real2_t)(prop->zgndreal, prop->zgndimag);
    real_t a, q, pk, ds, th, wa, ar, wd, adiffv;
    if (d == (real_t)0.0) {
        q = prop->hg[0] * prop->hg[1];
        st->qk = prop->he[0] * prop->he[1] - q;
        if (prop->mdp < 0)
            q += (real_t)10.0;
        st->wd1 = sqrt((real_t)1.0 + st->qk / q);
        st->xd1 = propa->dla + propa->tha / prop->gme;
        q = ((real_t)1.0 - (real_t)0.8 * exp(-propa->dlsa / (real_t)50e3)) * prop->dh;
        q *= (real_t)0.78 * exp(-pow(q / (real_t)16.0, (real_t)0.25));
        st->afo = rmin((real_t)15.0, (real_t)2.171 * log((real_t)1.0 + (real_t)4.77e-4 * prop->hg[0] * prop->hg[1] * prop->wn * q));
        st->qk = (real_t)1.0 / cabsv(prop_zgnd);
        st->aht = (real_t)20.0;
        st->xht = (real_t)0.0;
        for (int j = 0; j < 2; ++j) {
            a = (real_t)0.5 * (prop->dl[j] * prop->dl[j]) / prop->he[j];
            wa = pow(a * prop->wn, THIRD);
            pk = st->qk / wa;
            q = ((real_t)1.607 - pk) * (real_t)151.0 * wa * prop->dl[j] / a;
            st->xht += q;
            st->aht += fht(q, pk);
        }
        adiffv = (real_t)0.0;
    } else {
        th = propa->tha + d * prop->gme;
        ds = d - propa->dla;
        q = (real_t)0.0795775 * prop->wn * ds * th * th;
        adiffv = aknfe(q * prop->dl[0] / (ds + prop->dl[0])) + aknfe(q * prop->dl[1] / (ds + prop->dl[1]));
        a = ds / th;
        wa = pow(a * prop->wn, THIRD);
        pk = st->qk / wa;
        q = ((real_t)1.607 - pk) * (real_t)151.0 * wa * th + st->xht;
        ar = (real_t)0.05751 * q - (real_t)4.343 * log(q) - st->aht;
        q = (st->wd1 + st->xd1 / d) * rmin(((real_t)1.0 - (real_t)0.8 * exp(-d / (real_t)50e3)) * prop->dh * prop->wn, (real_t)6283.2);
        wd = (real_t)25.1 / ((real_t)25.1 + sqrt(q));
        adiffv = ar * wd + ((real_t)1.0 - wd) * adiffv + st->afo;
    }
    return adiffv;
}

static real_t ascat(real_t d, private prop_type* prop, private propa_type* propa,
                    private itm_state* st)
{
    real_t h0, r1, r2, z0, ss, et, ett, th, q, ascatv, temp;
    if (d == (real_t)0.0) {
        st->ad = prop->dl[0] - prop->dl[1];
        st->rr = prop->he[1] / prop->rch[0];
        if (st->ad < (real_t)0.0) {
            st->ad = -st->ad;
            st->rr = (real_t)1.0 / st->rr;
        }
        st->etq = ((real_t)5.67e-6 * prop->ens - (real_t)2.32e-3) * prop->ens + (real_t)0.031;
        st->h0s = (real_t)-15.0;
        ascatv = (real_t)0.0;
    } else {
        if (st->h0s > (real_t)15.0) {
            h0 = st->h0s;
        } else {
            th = prop->the[0] + prop->the[1] + d * prop->gme;
            r2 = (real_t)2.0 * prop->wn * th;
            r1 = r2 * prop->he[0];
            r2 *= prop->he[1];
            if (r1 < (real_t)0.2 && r2 < (real_t)0.2)
                return (real_t)1001.0;
            ss = (d - st->ad) / (d + st->ad);
            q = st->rr / ss;
            ss = rmax((real_t)0.1, ss);
            q = rmin(rmax((real_t)0.1, q), (real_t)10.0);
            z0 = (d - st->ad) * (d + st->ad) * th * (real_t)0.25 / d;
            temp = rmin((real_t)1.7, z0 / (real_t)8.0e3);
            temp = temp*temp*temp*temp*temp*temp;
            et = (st->etq * exp(-temp) + (real_t)1.0) * z0 / (real_t)1.7556e3;
            ett = rmax(et, (real_t)1.0);
            h0 = (h0f(r1, ett) + h0f(r2, ett)) * (real_t)0.5;
            h0 += rmin(h0, ((real_t)1.38 - log(ett)) * log(ss) * log(q) * (real_t)0.49);
            h0 = FDIM(h0, (real_t)0.0);
            if (et < (real_t)1.0) {
                temp = ((real_t)1.0 + (real_t)1.4142/r1) * ((real_t)1.0 + (real_t)1.4142/r2);
                h0 = et*h0 + ((real_t)1.0 - et) * (real_t)4.343 * log((temp*temp) * (r1+r2) / (r1+r2+(real_t)2.8284));
            }
            if (h0 > (real_t)15.0 && st->h0s >= (real_t)0.0)
                h0 = st->h0s;
        }
        st->h0s = h0;
        th = propa->tha + d * prop->gme;
        ascatv = ahd(th*d) + (real_t)4.343 * log((real_t)47.7 * prop->wn * (th*th*th*th))
                 - (real_t)0.1 * (prop->ens - (real_t)301.0) * exp(-th*d / (real_t)40e3) + h0;
    }
    return ascatv;
}

/* ----------------------------------------------------------------------- */
/* lrprop                                                                  */
/* ----------------------------------------------------------------------- */

static void lrprop(real_t d, private prop_type* prop, private propa_type* propa,
                   private itm_state* st)
{
    real_t a0, a1, a2, a3, a4, a5, a6;
    real_t d0, d1, d2, d3, d4, d5, d6;
    int wq;
    real_t q;
    int j;

    if (prop->mdp != 0) {
        for (j = 0; j < 2; j++)
            propa->dls[j] = sqrt((real_t)2.0 * prop->he[j] / prop->gme);
        propa->dlsa = propa->dls[0] + propa->dls[1];
        propa->dla = prop->dl[0] + prop->dl[1];
        propa->tha = rmax(prop->the[0] + prop->the[1], -propa->dla * prop->gme);
        st->wlos = 0;
        st->wscat = 0;
        if (prop->wn < (real_t)0.838 || prop->wn > (real_t)210.0)
            prop->kwx = imax(prop->kwx, 1);
        for (j = 0; j < 2; j++)
            if (prop->hg[j] < (real_t)1.0 || prop->hg[j] > (real_t)1000.0)
                prop->kwx = imax(prop->kwx, 1);
        for (j = 0; j < 2; j++)
            if (fabs(prop->the[j]) > (real_t)200e-3 || prop->dl[j] < (real_t)0.1 * propa->dls[j] || prop->dl[j] > (real_t)3.0 * propa->dls[j])
                prop->kwx = imax(prop->kwx, 3);
        {
            real2_t prop_zgnd = (real2_t)(prop->zgndreal, prop->zgndimag);
            if (prop->ens < (real_t)250.0 || prop->ens > (real_t)400.0 || prop->gme < (real_t)75e-9 || prop->gme > (real_t)250e-9
                || prop_zgnd.x <= fabs(prop_zgnd.y) /* real() <= abs(imag()) */
                || prop->wn < (real_t)0.419 || prop->wn > (real_t)420.0)
                prop->kwx = 4;
        }
        for (j = 0; j < 2; j++)
            if (prop->hg[j] < (real_t)0.5 || prop->hg[j] > (real_t)3000.0)
                prop->kwx = 4;
        st->dmin = fabs(prop->he[0] - prop->he[1]) / (real_t)200e-3;
        q = adiff((real_t)0.0, prop, propa, st);
        st->xae = pow(prop->wn * (prop->gme * prop->gme), -THIRD);
        d3 = rmax(propa->dlsa, (real_t)1.3787 * st->xae + propa->dla);
        d4 = d3 + (real_t)2.7574 * st->xae;
        a3 = adiff(d3, prop, propa, st);
        a4 = adiff(d4, prop, propa, st);
        propa->emd = (a4 - a3) / (d4 - d3);
        propa->aed = a3 - propa->emd * d3;
    }

    if (prop->mdp >= 0) {
        prop->mdp = 0;
        prop->dist = d;
    }

    if (prop->dist > (real_t)0.0) {
        if (prop->dist > (real_t)1000e3)
            prop->kwx = imax(prop->kwx, 1);
        if (prop->dist < st->dmin)
            prop->kwx = imax(prop->kwx, 3);
        if (prop->dist < (real_t)1e3 || prop->dist > (real_t)2000e3)
            prop->kwx = 4;
    }

    if (prop->dist < propa->dlsa) {
        if (!st->wlos) {
            q = alos((real_t)0.0, prop, propa, st);
            d2 = propa->dlsa;
            a2 = propa->aed + d2 * propa->emd;
            d0 = (real_t)1.908 * prop->wn * prop->he[0] * prop->he[1];
            if (propa->aed >= (real_t)0.0) {
                d0 = rmin(d0, (real_t)0.5 * propa->dla);
                d1 = d0 + (real_t)0.25 * (propa->dla - d0);
            } else {
                d1 = rmax(-propa->aed / propa->emd, (real_t)0.25 * propa->dla);
            }
            a1 = alos(d1, prop, propa, st);
            wq = 0;
            if (d0 < d1) {
                a0 = alos(d0, prop, propa, st);
                q = log(d2 / d0);
                propa->ak2 = rmax((real_t)0.0, ((d2-d0)*(a1-a0) - (d1-d0)*(a2-a0)) / ((d2-d0)*log(d1/d0) - (d1-d0)*q));
                wq = (propa->aed >= (real_t)0.0) || (propa->ak2 > (real_t)0.0);
                if (wq) {
                    propa->ak1 = (a2 - a0 - propa->ak2 * q) / (d2 - d0);
                    if (propa->ak1 < (real_t)0.0) {
                        propa->ak1 = (real_t)0.0;
                        propa->ak2 = FDIM(a2, a0) / q;
                        if (propa->ak2 == (real_t)0.0)
                            propa->ak1 = propa->emd;
                    }
                } else {
                    propa->ak2 = (real_t)0.0;
                    propa->ak1 = (a2 - a1) / (d2 - d1);
                    if (propa->ak1 <= (real_t)0.0)
                        propa->ak1 = propa->emd;
                }
            } else {
                propa->ak1 = (a2 - a1) / (d2 - d1);
                propa->ak2 = (real_t)0.0;
                if (propa->ak1 <= (real_t)0.0)
                    propa->ak1 = propa->emd;
            }
            propa->ael = a2 - propa->ak1 * d2 - propa->ak2 * log(d2);
            st->wlos = 1;
        }
        if (prop->dist > (real_t)0.0)
            prop->aref = propa->ael + propa->ak1 * prop->dist + propa->ak2 * log(prop->dist);
    }

    if (prop->dist <= (real_t)0.0 || prop->dist >= propa->dlsa) {
        if (!st->wscat) {
            q = ascat((real_t)0.0, prop, propa, st);
            d5 = propa->dla + (real_t)200e3;
            d6 = d5 + (real_t)200e3;
            a6 = ascat(d6, prop, propa, st);
            a5 = ascat(d5, prop, propa, st);
            if (a5 < (real_t)1000.0) {
                propa->ems = (a6 - a5) / (real_t)200e3;
                propa->dx = rmax(propa->dlsa, rmax(propa->dla + (real_t)0.3 * st->xae * log((real_t)47.7 * prop->wn),
                                  (a5 - propa->aed - propa->ems * d5) / (propa->emd - propa->ems)));
                propa->aes = (propa->emd - propa->ems) * propa->dx + propa->aed;
            } else {
                propa->ems = propa->emd;
                propa->aes = propa->aed;
                propa->dx = (real_t)10e6;
            }
            st->wscat = 1;
        }
        if (prop->dist > propa->dx)
            prop->aref = propa->aes + propa->ems * prop->dist;
        else
            prop->aref = propa->aed + propa->emd * prop->dist;
    }

    prop->aref = rmax(prop->aref, (real_t)0.0);
}

/* ----------------------------------------------------------------------- */
/* z1sq1 / spread over the private, resampled d1thx profile                 */
/* ----------------------------------------------------------------------- */

/* From here to avar everything is float in both builds: heights are whole
 * metres and the statistics are empirical curves, so FP64 changes no result
 * (checked cell by cell) and costs a third of the time. */
#define D1THX_LEN 256   /* n = 10*ka-5, ka in [4,25] -> n in [35,245]; +2 */

static void z1sq1(private float* z, float x1, float x2,
                  private float* z0, private float* zn)
{
    float xn, xa, xb, x, a, b;
    int n, ja, jb;
    xn = z[0];
    xa = (int)FDIM(x1 / z[1], 0.0f);
    xb = xn - (int)FDIM(xn, x2 / z[1]);
    if (xb <= xa) {
        xa = FDIM(xa, 1.0f);
        xb = xn - FDIM(xn, xb + 1.0f);
    }
    ja = (int)xa;
    jb = (int)xb;
    n = jb - ja;
    xa = xb - xa;
    x = -0.5f * xa;
    xb += x;
    a = 0.5f * (z[ja+2] + z[jb+2]);
    b = 0.5f * (z[ja+2] - z[jb+2]) * x;
    for (int i = 2; i <= n; ++i) {
        ++ja;
        x += 1.0f;
        a += z[ja+2];
        b += z[ja+2] * x;
    }
    a /= xa;
    b = b * 12.0f / ((xa*xa + 2.0f) * xa);
    *z0 = a - b * xb;
    *zn = a + b * (xn - xb);
}

/* k-th (from 0) highest of the values listed in bin `b`, which few share */
static float pick(private const float* a, private const uchar* bin, int n, int b, int k)
{
    float below = INFINITY;
    for (;;) {
        float best = -INFINITY;
        int same = 0;
        for (int i = 0; i < n; i++) {
            if (bin[i] != b || a[i] >= below) continue;
            if (a[i] > best) { best = a[i]; same = 1; }
            else if (a[i] == best) same++;
        }
        if (k < same || !same) return best;
        k -= same;
        below = best;
    }
}

/* Difference between the hi-th highest and the lo-th lowest (both from 0) of
 * the n values of a, once the line za + zb * j is taken from them. */
static float spread(private float* a, int n, float za, float zb, int hi, int lo)
{
    uchar bin[D1THX_LEN], count[64];
    float top = -INFINITY, low = INFINITY;
    int j, b0, b1;
    for (j = 0; j < n; j++) {
        float v = a[j] - (za + zb * (float)j);
        a[j] = v;
        top = fmax(top, v);
        low = fmin(low, v);
    }
    if (!(top > low)) return 0.0f;
    for (j = 0; j < 64; j++) count[j] = 0;
    float scale = 63.0f / (top - low);
    for (j = 0; j < n; j++) {
        int b = (int)((a[j] - low) * scale);
        bin[j] = (uchar)b;
        count[b]++;
    }
    for (b1 = 63; hi >= count[b1]; b1--) hi -= count[b1];
    for (b0 = 0; lo >= count[b0]; b0++) lo -= count[b0];
    return pick(a, bin, n, b1, hi) - pick(a, bin, n, b0, count[b0] - 1 - lo);
}

/* ----------------------------------------------------------------------- */
/* avar (single call per point_to_point_ITM; statics -> locals)            */
/* ----------------------------------------------------------------------- */

static float avar(float zzt, float zzl, float zzc,
                   private prop_type* prop, private propv_type* propv)
{
    /* formerly `static` -> locals (only called once per ITM call, lvar=5) */
    int kdv = 0;
    int ws = 0, w1 = 0;
    float dexa=0.0f, de=0.0f, vmd=0.0f, vs0=0.0f;
    float sgl=0.0f, sgtm=0.0f, sgtp=0.0f, sgtd=0.0f, tgtd=0.0f;
    float gm=0.0f, gp=0.0f;
    float cv1=0.0f, cv2=0.0f, yv1=0.0f, yv2=0.0f, yv3=0.0f;
    float csm1=0.0f, csm2=0.0f, ysm1=0.0f, ysm2=0.0f, ysm3=0.0f;
    float csp1=0.0f, csp2=0.0f, ysp1=0.0f, ysp2=0.0f, ysp3=0.0f;
    float csd1=0.0f, zd=0.0f;
    float cfm1=0.0f, cfm2=0.0f, cfm3=0.0f;
    float cfp1=0.0f, cfp2=0.0f, cfp3=0.0f;

    float bv1[7]={-9.67f,-0.62f,1.26f,-9.21f,-0.62f,-0.39f,3.15f};
    float bv2[7]={12.7f,9.19f,15.5f,9.05f,9.19f,2.86f,857.9f};
    float xv1[7]={144.9e3f,228.9e3f,262.6e3f,84.1e3f,228.9e3f,141.7e3f,2222.e3f};
    float xv2[7]={190.3e3f,205.2e3f,185.2e3f,101.1e3f,205.2e3f,315.9e3f,164.8e3f};
    float xv3[7]={133.8e3f,143.6e3f,99.8e3f,98.6e3f,143.6e3f,167.4e3f,116.3e3f};
    float bsm1[7]={2.13f,2.66f,6.11f,1.98f,2.68f,6.86f,8.51f};
    float bsm2[7]={159.5f,7.67f,6.65f,13.11f,7.16f,10.38f,169.8f};
    float xsm1[7]={762.2e3f,100.4e3f,138.2e3f,139.1e3f,93.7e3f,187.8e3f,609.8e3f};
    float xsm2[7]={123.6e3f,172.5e3f,242.2e3f,132.7e3f,186.8e3f,169.6e3f,119.9e3f};
    float xsm3[7]={94.5e3f,136.4e3f,178.6e3f,193.5e3f,133.5e3f,108.9e3f,106.6e3f};
    float bsp1[7]={2.11f,6.87f,10.08f,3.68f,4.75f,8.58f,8.43f};
    float bsp2[7]={102.3f,15.53f,9.60f,159.3f,8.12f,13.97f,8.19f};
    float xsp1[7]={636.9e3f,138.7e3f,165.3e3f,464.4e3f,93.2e3f,216.0e3f,136.2e3f};
    float xsp2[7]={134.8e3f,143.7e3f,225.7e3f,93.1e3f,135.9e3f,152.0e3f,188.5e3f};
    float xsp3[7]={95.6e3f,98.6e3f,129.7e3f,94.2e3f,113.4e3f,122.7e3f,122.9e3f};
    float bsd1[7]={1.224f,0.801f,1.380f,1.000f,1.224f,1.518f,1.518f};
    float bzd1[7]={1.282f,2.161f,1.282f,20.f,1.282f,1.282f,1.282f};
    float bfm1[7]={1.0f,1.0f,1.0f,1.0f,0.92f,1.0f,1.0f};
    float bfm2[7]={0.0f,0.0f,0.0f,0.0f,0.25f,0.0f,0.0f};
    float bfm3[7]={0.0f,0.0f,0.0f,0.0f,1.77f,0.0f,0.0f};
    float bfp1[7]={1.0f,0.93f,1.0f,0.93f,0.93f,1.0f,1.0f};
    float bfp2[7]={0.0f,0.31f,0.0f,0.19f,0.31f,0.0f,0.0f};
    float bfp3[7]={0.0f,2.00f,0.0f,1.79f,2.00f,0.0f,0.0f};

    float rt=7.8f, rl=24.0f, avarv, q, vs, zt, zl, zc;
    float sgt, yr, temp1, temp2;
    int temp_klim = propv->klim - 1;

    if (propv->lvar > 0) {
        switch (propv->lvar) {
            default:
            if (propv->klim <= 0 || propv->klim > 7) {
                propv->klim = 5;
                temp_klim = 4;
                prop->kwx = imax(prop->kwx, 2);
            }
            cv1=bv1[temp_klim]; cv2=bv2[temp_klim];
            yv1=xv1[temp_klim]; yv2=xv2[temp_klim]; yv3=xv3[temp_klim];
            csm1=bsm1[temp_klim]; csm2=bsm2[temp_klim];
            ysm1=xsm1[temp_klim]; ysm2=xsm2[temp_klim]; ysm3=xsm3[temp_klim];
            csp1=bsp1[temp_klim]; csp2=bsp2[temp_klim];
            ysp1=xsp1[temp_klim]; ysp2=xsp2[temp_klim]; ysp3=xsp3[temp_klim];
            csd1=bsd1[temp_klim]; zd=bzd1[temp_klim];
            cfm1=bfm1[temp_klim]; cfm2=bfm2[temp_klim]; cfm3=bfm3[temp_klim];
            cfp1=bfp1[temp_klim]; cfp2=bfp2[temp_klim]; cfp3=bfp3[temp_klim];
            case 4:
            kdv = propv->mdvar;
            ws = (kdv >= 20);
            if (ws) kdv -= 20;
            w1 = (kdv >= 10);
            if (w1) kdv -= 10;
            if (kdv < 0 || kdv > 3) { kdv = 0; prop->kwx = imax(prop->kwx, 2); }
            case 3:
            q = log(0.133f * prop->wn);
            gm = cfm1 + cfm2 / ((cfm3*q*cfm3*q) + 1.0f);
            gp = cfp1 + cfp2 / ((cfp3*q*cfp3*q) + 1.0f);
            case 2:
            dexa = sqrt((float)18e6 * prop->he[0]) + sqrt((float)18e6 * prop->he[1]) + pow((575.7e12f / prop->wn), THIRD);
            case 1:
            if (prop->dist < dexa)
                de = (float)130e3 * prop->dist / dexa;
            else
                de = (float)130e3 + prop->dist - dexa;
        }
        vmd = curve(cv1, cv2, yv1, yv2, yv3, de);
        sgtm = curve(csm1, csm2, ysm1, ysm2, ysm3, de) * gm;
        sgtp = curve(csp1, csp2, ysp1, ysp2, ysp3, de) * gp;
        sgtd = sgtp * csd1;
        tgtd = (sgtp - sgtd) * zd;
        if (w1) {
            sgl = 0.0f;
        } else {
            q = (1.0f - 0.8f * exp(-prop->dist / (float)50e3)) * prop->dh * prop->wn;
            sgl = 10.0f * q / (q + 13.0f);
        }
        if (ws) {
            vs0 = 0.0f;
        } else {
            temp1 = (5.0f + 3.0f * exp(-de / (float)100e3));
            vs0 = temp1 * temp1;
        }
        propv->lvar = 0;
    }

    zt = zzt; zl = zzl; zc = zzc;
    switch (kdv) {
        case 0: zt = zc; zl = zc; break;
        case 1: zl = zc; break;
        case 2: zl = zt; break;
    }
    if (fabs(zt) > 3.1f || fabs(zl) > 3.1f || fabs(zc) > 3.1f)
        prop->kwx = imax(prop->kwx, 1);
    if (zt < 0.0f)
        sgt = sgtm;
    else if (zt <= zd)
        sgt = sgtp;
    else
        sgt = sgtd + tgtd / zt;
    temp1 = sgt * zt;
    temp2 = sgl * zl;
    vs = vs0 + (temp1*temp1) / (rt + zc*zc) + (temp2*temp2) / (rl + zc*zc);
    if (kdv == 0) {
        yr = 0.0f;
        propv->sgc = sqrt(sgt*sgt + sgl*sgl + vs);
    } else if (kdv == 1) {
        yr = sgt * zt;
        propv->sgc = sqrt(sgl*sgl + vs);
    } else if (kdv == 2) {
        yr = sqrt(sgt*sgt + sgl*sgl) * zt;
        propv->sgc = sqrt(vs);
    } else {
        yr = sgt * zt + sgl * zl;
        propv->sgc = sqrt(vs);
    }
    avarv = prop->aref - vmd - yr - propv->sgc * zc;
    if (avarv < 0.0f)
        avarv = avarv * (29.0f - avarv) / (29.0f - 10.0f * avarv);
    return avarv;
}

/* ======================================================================= */
/* Streaming mixed-precision path (default)                                */
/*                                                                         */
/* The profile is never materialised.  Every pass walks the TX->cell line  */
/* with a 32.32 fixed-point DDA straight over the int16 surface, so there  */
/* is no per-work-item profile buffer and VRAM no longer limits batching.  */
/*                                                                         */
/*   - profile sums (z1sq1) are exact integers                             */
/*   - the horizon search compares in FP32 and only records WHICH sample   */
/*     is the horizon; the angles are then evaluated in real_t             */
/*   - all remaining per-cell ITM maths stays in real_t (FP64 if present)  */
/*                                                                         */
/* FP64 runs at 1/32-1/64 rate on consumer GPUs, so moving the O(profile)  */
/* loops out of it is what makes this fast; the O(1) maths keeps FP64.     */
/* ======================================================================= */

typedef struct {
    __global const short* surf;
    int w, h;
    int np;             /* segments; samples are 0..np */
    real_t xi;          /* metres per segment */
    long c0, r0;        /* 32.32 start position, +0.5 cell for rounding */
    long dc, dr;        /* 32.32 step per sample */
} ray_t;

static int ray_z(private const ray_t* r, int i)
{
    int c = (int)((r->c0 + r->dc * (long)i) >> 32);
    int y = (int)((r->r0 + r->dr * (long)i) >> 32);
    return (int)r->surf[(size_t)y * (size_t)r->w + (size_t)c];
}

/* step = delta/np rounded to nearest in 32.32 */
static long ray_step(int delta, int np)
{
    long a = (long)abs(delta);
    long q = ((a << 32) + (long)(np >> 1)) / (long)np;
    return delta < 0 ? -q : q;
}

static void ray_init(private ray_t* r, __global const short* surf, int w, int h,
                     int tx_col, int tx_row, int rx_col, int rx_row, real_t resolution)
{
    int dx = rx_col - tx_col, dy = rx_row - tx_row;
    real_t dc = sqrt((real_t)dx * (real_t)dx + (real_t)dy * (real_t)dy);
    r->surf = surf; r->w = w; r->h = h;
    r->np = imax(1, (int)ceil(dc));
    r->xi = rmax(resolution, dc * resolution) / (real_t)r->np;
    r->c0 = ((long)tx_col << 32) + 0x80000000L;
    r->r0 = ((long)tx_row << 32) + 0x80000000L;
    r->dc = ray_step(dx, r->np);
    r->dr = ray_step(dy, r->np);
}

/* mean of samples a..b inclusive, from about 512 of them at most: it only
 * serves to estimate the air density, where a metre more or less is nothing */
static real_t ray_mean(private const ray_t* r, int a, int b)
{
    int step = imax(1, (b - a + 1) >> 9), n = 0, s = 0;
    long c = r->c0 + r->dc * (long)a, y = r->r0 + r->dr * (long)a;
    long dc = r->dc * (long)step, dr = r->dr * (long)step;
    for (int i = a; i <= b; i += step) {
        s += (int)r->surf[(size_t)(int)(y >> 32) * (size_t)r->w + (size_t)(int)(c >> 32)];
        n++;
        c += dc; y += dr;
    }
    return (real_t)s / (real_t)n;
}

/* Highest ground around each block of 1 << NEAR_SHIFT (or FAR_SHIFT) cells,
 * counting a margin of one block on every side (build_near, build_far). One
 * read then bounds all the samples within a block's length of a point, so the
 * search below skips stretches that lie wholly under the line to the horizon
 * found so far, which are nearly all of them. */
#define NEAR_SHIFT 3
#define FAR_SHIFT 6

typedef struct {
    __global const short* near;
    __global const short* far;
    int near_w, far_w;
} peaks_t;

/* Whether the samples within `reach` metres of sample mid, which is s metres
 * from the end of the ray, all stay below the line. The line curves upwards, so
 * its tangent at mid bounds it; 2 cm cover the rounding of floats. */
static int all_below(private const ray_t* r, __global const short* top, int top_w, int shift,
                     int mid, float reach, float s, float z0, float qc, float t)
{
    int c = (int)((r->c0 + r->dc * (long)mid) >> 32) >> shift;
    int y = (int)((r->r0 + r->dr * (long)mid) >> 32) >> shift;
    float z = (float)top[(size_t)y * (size_t)top_w + (size_t)c];
    return z - z0 < (qc * s + t) * s - fabs(t + 2.0f * qc * s) * reach - 0.02f;
}

/* Sample that forms the horizon seen from one end of a stretch of the ray (np
 * segments from sample base), as a distance in samples from that end; 0 if the
 * other end is in sight. Only distances k0..stop-1 are looked at. Of equals it
 * returns the one nearest to the TX. */
static int ray_horizon(private const ray_t* r, private const peaks_t* p, int base, int np,
                       int k0, int stop, int from_rx, float z0, float qc, float t)
{
    int k = k0, found = 0;
    float xi = (float)r->xi;
    long dc = from_rx ? -r->dc : r->dc, dr = from_rx ? -r->dr : r->dr;
    while (k < stop) {
        int n = stop - k;
        if (n >= 2 << FAR_SHIFT && ((k - k0) & ((2 << FAR_SHIFT) - 1)) == 0) {
            int m = k + (1 << FAR_SHIFT);
            if (all_below(r, p->far, p->far_w, FAR_SHIFT, base + (from_rx ? np - m : m),
                          (float)(1 << FAR_SHIFT) * xi, (float)m * xi, z0, qc, t)) {
                k += 2 << FAR_SHIFT;
                continue;
            }
        }
        if (n >= 2 << NEAR_SHIFT) {
            int m = k + (1 << NEAR_SHIFT);
            n = 2 << NEAR_SHIFT;
            if (all_below(r, p->near, p->near_w, NEAR_SHIFT, base + (from_rx ? np - m : m),
                          (float)(1 << NEAR_SHIFT) * xi, (float)m * xi, z0, qc, t)) {
                k += n;
                continue;
            }
        }
        int i = base + (from_rx ? np - k : k);
        long c = r->c0 + r->dc * (long)i, y = r->r0 + r->dr * (long)i;
        for (int end = k + n; k < end; k++) {
            float z = (float)r->surf[(size_t)(int)(y >> 32) * (size_t)r->w + (size_t)(int)(c >> 32)];
            float s = (float)k * xi;
            float e = (z - z0) - (qc * s + t) * s;
            if (e > 0.0f || (from_rx && e == 0.0f)) { t += e / s; found = k; }
            c += dc; y += dr;
        }
    }
    return found;
}

/* Also leaves the samples of both horizons in edge[], 0 if there are none. */
static void ray_hzns(private const ray_t* r, private const peaks_t* p, private prop_type* prop,
                     private int* edge)
{
    int np = r->np;
    real_t xi = r->xi;
    real_t za = (real_t)ray_z(r, 0) + prop->hg[0];
    real_t zb = (real_t)ray_z(r, np) + prop->hg[1];
    real_t qc = (real_t)0.5 * prop->gme;
    real_t q = qc * prop->dist;
    prop->the[1] = (zb - za) / prop->dist;
    prop->the[0] = prop->the[1] - q;
    prop->the[1] = -prop->the[1] - q;
    prop->dl[0] = prop->dist;
    prop->dl[1] = prop->dist;
    edge[0] = edge[1] = 0;
    if (np < 2) return;

    int i0 = ray_horizon(r, p, 0, np, 1, np, 0, (float)za, (float)qc, (float)prop->the[0]);
    if (!i0) return;
    real_t s = (real_t)i0 * xi;
    prop->the[0] = ((real_t)ray_z(r, i0) - za) / s - qc * s;
    prop->dl[0] = s;
    /* Outwards from the RX: the steepest obstacle is usually close. */
    int i1 = ray_horizon(r, p, 0, np, 1, np, 1, (float)zb, (float)qc, (float)prop->the[1]);
    if (i1) {
        s = (real_t)i1 * xi;
        prop->the[1] = ((real_t)ray_z(r, np - i1) - zb) / s - qc * s;
        prop->dl[1] = s;
        edge[0] = i0;
        edge[1] = np - i1;
    }
}

/* ---- ridges between the two horizons (rough terrain option) ----
 *
 * ITM only knows the first and the last ridge of a path. The ones in between
 * are found with a string stretched over the terrain, as in the cascaded
 * method of ITU-R P.526 (section 4.4): string points within 250 m belong to
 * the same ridge. Each ridge is a knife edge, and ITM gets half the difference
 * between all of them and just the two it uses, so a path without ridges in
 * between keeps its level exactly.
 *
 * Half, because ITM already bends the whole angle at both of its ridges. It is
 * what fits a wave solution (parabolic equation) over 479 real profiles of the
 * Sierra de Madrid: on paths with ridges in between, ITM alone is 11 dB short,
 * with all of the difference 11 dB over, and with half of it unbiased. In the
 * Picos de Europa, not used for the fit, the error also drops (20 to 16 dB). */
#define RIDGE_WEIGHT 0.5f
#define MAX_RIDGES 16
#define RIDGE_GAP_M 250.0f

/* Elevation angle from one point to another d metres away. */
static float rise(float z0, float z1, float d, float qc) { return (z1 - z0) / d - qc * d; }

/* Loss over n points, the first and last of which are the antennas. */
static float edges_loss(private const float* x, private const float* z, int n, float qc, float wavelength)
{
    float loss = 0.0f, cn = 0.0f;   /* cn: 10 log10(Pa / Pb), P.526 eq. 46 to 48 */
    for (int i = 1; i < n - 1; i++) {
        float a = x[i] - x[i-1], b = x[i+1] - x[i];
        float bend = -rise(z[i], z[i-1], a, qc) - rise(z[i], z[i+1], b, qc);
        float v = bend * sqrt(2.0f * a * b / (wavelength * (a + b)));
        if (v > -0.78f)
            loss += 6.9f + 20.0f * log10(sqrt((v - 0.1f) * (v - 0.1f) + 1.0f) + v - 0.1f);
        cn += log10(b / (a + b));
    }
    cn += log10((x[n-1] - x[0]) / (x[n-1] - x[n-2]));
    return loss - 10.0f * cn;
}

/* dB that the ridges between samples first and last add. */
static float ridge_loss(private const ray_t* r, private const peaks_t* p, private const prop_type* prop,
                        int first, int last)
{
    float x[MAX_RIDGES + 2], z[MAX_RIDGES + 2];
    float xi = (float)r->xi, qc = 0.5f * (float)prop->gme, wavelength = 6.2831853f / (float)prop->wn;
    int gap = (int)ceil(RIDGE_GAP_M / xi), cur = first, n = 1;
    float zl = (float)ray_z(r, last);
    x[0] = 0.0f;
    z[0] = (float)ray_z(r, 0) + (float)prop->hg[0];
    x[n] = (float)first * xi;
    z[n++] = (float)ray_z(r, first);
    while (n < MAX_RIDGES && last - cur > 2 * gap) {
        float z0 = z[n-1];
        int f = ray_horizon(r, p, cur, last - cur, gap, last - cur - gap + 1, 0, z0, qc,
                            rise(z0, zl, (float)(last - cur) * xi, qc));
        if (!f) break;
        cur += f;
        x[n] = (float)cur * xi;
        z[n++] = (float)ray_z(r, cur);
    }
    if (n == 2) return 0.0f;
    x[n] = (float)last * xi;
    z[n++] = zl;
    x[n] = (float)r->np * xi;
    z[n++] = (float)ray_z(r, r->np) + (float)prop->hg[1];
    float all = edges_loss(x, z, n, qc, wavelength);
    x[2] = x[n-2]; z[2] = z[n-2];
    x[3] = x[n-1]; z[3] = z[n-1];
    return RIDGE_WEIGHT * (all - edges_loss(x, z, 4, qc, wavelength));
}

static void ray_z1sq1(private const ray_t* r, real_t x1, real_t x2,
                      private real_t* z0, private real_t* zn)
{
    real_t xn = (real_t)r->np;
    real_t xa = (int)FDIM(x1 / r->xi, (real_t)0.0);
    real_t xb = xn - (int)FDIM(xn, x2 / r->xi);
    if (xb <= xa) {
        xa = FDIM(xa, (real_t)1.0);
        xb = xn - FDIM(xn, xb + (real_t)1.0);
    }
    int ja = (int)xa, jb = (int)xb;
    int n = jb - ja;
    int zja = ray_z(r, ja), zjb = ray_z(r, jb);
    int s0 = 0;
    long s1 = 0;        /* sum of z * 2x, 2x = 2m - n is an integer */
    long c = r->c0 + r->dc * (long)(ja + 1), y = r->r0 + r->dr * (long)(ja + 1);
    for (int m = 1; m < n; m++) {
        int z = (int)r->surf[(size_t)(int)(y >> 32) * (size_t)r->w + (size_t)(int)(c >> 32)];
        s0 += z;
        s1 += (long)(z * (2 * m - n));
        c += r->dc; y += r->dr;
    }
    xa = (real_t)n;
    xb -= (real_t)0.5 * xa;
    real_t a = (real_t)0.5 * (real_t)(zja + zjb) + (real_t)s0;
    real_t b = (real_t)-0.25 * (real_t)(zja - zjb) * xa + (real_t)0.5 * (real_t)s1;
    a /= xa;
    b = b * (real_t)12.0 / ((xa * xa + (real_t)2.0) * xa);
    *z0 = a - b * xb;
    *zn = a + b * (xn - xb);
}

static real_t ray_d1thx(private const ray_t* r, real_t x1, real_t x2)
{
    float s[D1THX_LEN];
    int np = r->np, ka, kb, n, k, j;
    float sn, za, zb;
    real_t xa = x1 / r->xi, xb = x2 / r->xi;
    if (xb - xa < (real_t)2.0) return (real_t)0.0;
    ka = imin(imax(4, (int)((real_t)0.1 * (xb - xa + (real_t)8.0))), 25);
    n = 10 * ka - 5;
    kb = n - ka + 1;
    sn = n - 1;
    s[0] = sn;
    s[1] = 1.0f;
    xb = (xb - xa) / sn;
    k = (int)(xa + (real_t)1.0);
    xa -= (real_t)k;
    for (j = 0; j < n; j++) {
        if (xa > (real_t)0.0 && k < np) {     /* closed form of the while loop */
            int adv = imin((int)ceil(xa), np - k);
            xa -= (real_t)adv;
            k += adv;
        }
        int z1 = ray_z(r, k), z0 = ray_z(r, k - 1);
        s[j+2] = (float)z1 + (float)(z1 - z0) * (float)xa;
        xa += xb;
    }
    z1sq1(s, 0.0f, sn, &za, &zb);
    zb = (zb - za) / sn;
    return (real_t)spread(s + 2, n, za, zb, ka - 1, n - kb) / ((real_t)1.0 - (real_t)0.8 * exp(-(x2 - x1) / (real_t)50.0e3));
}

static void ray_qlrpfl(private const ray_t* r, private const peaks_t* peaks, private prop_type* prop,
                       private propa_type* propa, private itm_state* st, int rough)
{
    int j, edge[2];
    real_t xl[2], q, za, zb, temp;
    prop->dist = (real_t)r->np * r->xi;
    ray_hzns(r, peaks, prop, edge);
    for (j = 0; j < 2; j++)
        xl[j] = rmin((real_t)15.0 * prop->hg[j], (real_t)0.1 * prop->dl[j]);
    xl[1] = prop->dist - xl[1];
    prop->dh = ray_d1thx(r, xl[0], xl[1]);
    int los = prop->dl[0] + prop->dl[1] > (real_t)1.5 * prop->dist;
    if (los) {
        ray_z1sq1(r, xl[0], xl[1], &za, &zb);
    } else {
        ray_z1sq1(r, xl[0], (real_t)0.9 * prop->dl[0], &za, &q);
        ray_z1sq1(r, prop->dist - (real_t)0.9 * prop->dl[1], xl[1], &q, &zb);
    }
    prop->he[0] = prop->hg[0] + FDIM((real_t)ray_z(r, 0), za);
    prop->he[1] = prop->hg[1] + FDIM((real_t)ray_z(r, r->np), zb);
    if (los) {
        for (j = 0; j < 2; j++)
            prop->dl[j] = sqrt((real_t)2.0 * prop->he[j] / prop->gme) * exp((real_t)-0.07 * sqrt(prop->dh / rmax(prop->he[j], (real_t)5.0)));
        q = prop->dl[0] + prop->dl[1];
        if (q <= prop->dist) {
            temp = prop->dist / q;
            q = temp * temp;
            for (j = 0; j < 2; j++) {
                prop->he[j] *= q;
                prop->dl[j] = sqrt((real_t)2.0 * prop->he[j] / prop->gme) * exp((real_t)-0.07 * sqrt(prop->dh / rmax(prop->he[j], (real_t)5.0)));
            }
        }
        for (j = 0; j < 2; j++) {
            q = sqrt((real_t)2.0 * prop->he[j] / prop->gme);
            prop->the[j] = ((real_t)0.65 * prop->dh * (q / prop->dl[j] - (real_t)1.0) - (real_t)2.0 * prop->he[j]) / q;
        }
    }
    prop->mdp = -1;
    lrprop((real_t)0.0, prop, propa, st);
    if (rough && edge[1] > edge[0]) {
        real_t extra = (real_t)ridge_loss(r, peaks, prop, edge[0], edge[1]);
        if (extra != (real_t)0.0) {
            /* what the air scatters does not care about ridges */
            q = ascat((real_t)0.0, prop, propa, st);
            q = ascat(prop->dist, prop, propa, st);
            prop->aref = rmax((real_t)0.0, rmin(prop->aref + extra, rmax(prop->aref, q)));
        }
    }
}

/* The tables of peaks_t, one work-item per block. */
__kernel void build_near(__global const short* surf, int w, int h, __global short* out, int out_w)
{
    int bx = (int)get_global_id(0), by = (int)get_global_id(1), b = 1 << NEAR_SHIFT;
    int x0 = imax(0, bx * b - b), x1 = imin(w, bx * b + 2 * b);
    int y0 = imax(0, by * b - b), y1 = imin(h, by * b + 2 * b);
    short top = -32768;
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++)
            top = max(top, surf[(size_t)y * (size_t)w + (size_t)x]);
    out[(size_t)by * (size_t)out_w + (size_t)bx] = top;
}

__kernel void build_far(__global const short* near, int w, int h, __global short* out, int out_w)
{
    int bx = (int)get_global_id(0), by = (int)get_global_id(1), b = 1 << (FAR_SHIFT - NEAR_SHIFT);
    int x0 = imax(0, bx * b - b), x1 = imin(w, bx * b + 2 * b);
    int y0 = imax(0, by * b - b), y1 = imin(h, by * b + 2 * b);
    short top = -32768;
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++)
            top = max(top, near[(size_t)y * (size_t)w + (size_t)x]);
    out[(size_t)by * (size_t)out_w + (size_t)bx] = top;
}

/* One work-item per cell of rows [row_start, row_start + get_global_size(1)).
 * link_const = 10*log10(1000 * tx_power_w) + tx_gain + 2.14 + rx_gain, so
 * dbm = link_const - loss (algebraically identical to the CPU runner).
 * out_* are tile-relative; err_counts has 6 bins like ultra_main.cpp. */
__kernel void itm_stream_kernel(
    __global const short* surface, int surf_w, int surf_h,
    __global const short* near, __global const short* far, int near_w, int far_w,
    int tx_col, int tx_row, real_t resolution,
    real_t tht_m, real_t rht_m,
    real_t eps_dielect, real_t sgm_conductivity, real_t eno_ns_surfref,
    real_t frq_mhz, int radio_climate, int pol, real_t zc, real_t zr,
    real_t link_const, real_t rx_sensitivity_dbm,
    int tile_x0, int tile_y0, int tile_w, int row_start, int step, long radius2, int rough,
    __global short* out_signal, __global uchar* out_mask,
    __global volatile int* err_counts)
{
    int lc = (int)get_global_id(0);
    int gr = (int)get_global_id(1);
    if (lc >= tile_w) return;
    int lr = row_start + gr;
    size_t cell = (size_t)lr * (size_t)tile_w + (size_t)lc;
    int col = tile_x0 + lc * step, row = tile_y0 + lr * step;
    long ddx = col - tx_col, ddy = row - tx_row;
    if (radius2 >= 0 && ddx * ddx + ddy * ddy > radius2) {
        out_signal[cell] = -32768;
        out_mask[cell] = 0;
        return;
    }

    peaks_t peaks = {near, far, near_w, far_w};
    ray_t ray;
    ray_init(&ray, surface, surf_w, surf_h, tx_col, tx_row,
             col, row, resolution);

    prop_type prop = {0};
    propv_type propv = {0};
    propa_type propa = {0};
    itm_state st = {0};
    prop.hg[0] = tht_m;
    prop.hg[1] = rht_m;
    prop.mdp = -1;
    propv.klim = radio_climate;
    propv.lvar = 5;
    propv.mdvar = 12;

    /* mean elevation of the central 80 % (elev[] indices ja-1..jb-1) */
    int ja = (int)((real_t)3.0 + (real_t)0.1 * (real_t)ray.np);
    int jb = ray.np - ja + 6;
    real_t zsys = ray_mean(&ray, ja - 3, imin(jb - 3, ray.np));

    qlrps(frq_mhz, zsys, eno_ns_surfref, pol, eps_dielect, sgm_conductivity, &prop);
    ray_qlrpfl(&ray, &peaks, &prop, &propa, &st, rough);
    real_t loss = avar(zr, (real_t)0.0, zc, &prop, &propv)
        + (real_t)32.45 + (real_t)20.0 * log10(frq_mhz)
        + (real_t)20.0 * log10(prop.dist / (real_t)1000.0);

    real_t dbm = link_const - loss;
    out_signal[cell] = (short)clamp((int)round(dbm * (real_t)10.0), -32767, 32767);
    out_mask[cell] = (uchar)(dbm >= rx_sensitivity_dbm ? 1 : 0);
    atomic_inc(&err_counts[(prop.kwx >= 0 && prop.kwx < 5) ? prop.kwx : 5]);
}
